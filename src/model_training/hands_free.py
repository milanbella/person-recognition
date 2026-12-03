"""Opt-in, server-side sampling of live person crops for human review."""
import base64
from collections import Counter, defaultdict
import json
import logging
from pathlib import Path
import tempfile
import threading
import time

import cv2
import numpy as np

from model_training.capture import _perceptual_hash


def sample_reason(candidates, code):
    if any(p["label"] == code for p in candidates):
        return "expected detected"
    return "expected missing" if candidates else "no detections"


def eligible(rows, ts, reason):
    if len(rows) >= 20 or (rows and ts - rows[-1][0] < 5000):
        return False
    if reason == "expected detected":
        hits = [t for t, _, r in rows if r == reason]
        return len(hits) < 4 and (not hits or ts - hits[-1] >= 30000)
    return True


class HandsFreeCollector:
    def __init__(self, service):
        self.service = service
        self.lock = service._mutation_lock
        self.session_id = None
        self.cancel = None
        self.history = defaultdict(list)
        self.error = None

    def status(self, sid):
        with self.lock:
            ours = self.session_id == sid
            return {"running": ours and self.cancel is not None,
                    "error": self.error if ours else None,
                    "cameras": {i: dict(Counter(r for _, _, r in rows))
                                for i, rows in self.history.items() if rows} if ours else {}}

    def pause(self):
        with self.lock:
            if self.cancel is not None:
                self.cancel.set()
                self.cancel = None

    def start(self, sid):
        with self.lock:
            s = self.service.store.get_session(sid)
            if (s["status"] != "active" or s["scenario"] != "assisted_crop"
                    or s["cameraIndex"] is not None or not s["productCode"]):
                raise ValueError("Start an any-camera model-assisted product session first.")
            if self.session_id == sid and self.cancel is not None:
                return
            self.pause()
            history = defaultdict(list)
            for i, ts, phash, path in self.service.store.assisted_history(sid):
                reason = json.loads(Path(path).read_text(encoding="utf-8")).get("collectionReason")
                if reason:
                    history[i].append((ts, int(phash, 16), reason))
            self.history, self.session_id, self.error = history, sid, None
            self.cancel = threading.Event()
            threading.Thread(target=self._worker, args=(s, self.cancel, time.time_ns()//1_000_000),
                             name="hands-free-training", daemon=True).start()

    def _worker(self, session, cancel, started):
        try:
            self._run(session, cancel, started)
        except Exception as exc:
            logging.getLogger(__name__).exception("Hands-free worker stopped")
            with self.lock:
                if self.cancel is cancel:
                    self.error = str(exc)
                    self.pause()

    def _run(self, session, cancel, started):
        while not cancel.is_set():
            errors = []
            try:
                cameras = self.service.live_client.product_observations()
                for camera in cameras:
                    if cancel.is_set():
                        return
                    if camera.get("scope") != "person" or camera["freshness"] != "current":
                        continue
                    index = int(camera["cameraIndex"])
                    with self.lock:
                        if cancel.is_set():
                            return
                        rows = self.history[index]
                        if not eligible(rows, camera["observedAtUnixMilliseconds"],
                                        sample_reason(camera["candidates"], session["productCode"])):
                            continue
                    try:
                        crop = self.service.live_client.latest_training_crop(index)
                        if crop and crop["cameraIndex"] == index and crop["deviceId"] == camera["deviceId"]:
                            self._consider(session, cancel, started, crop)
                    except Exception as exc:
                        errors.append(f"Camera {index+1}: {exc}")
            except Exception as exc:
                errors.append(str(exc))
            with self.lock:
                if cancel.is_set():
                    return
                if not self._active(session):
                    self.pause()
                    return
                message = "; ".join(errors) or None
                if message and message != self.error:
                    logging.getLogger(__name__).warning("Hands-free collection: %s", message)
                self.error = message
            cancel.wait(2)

    def _active(self, session):
        active = self.service.store.active_session()
        return active and active["sessionId"] == session["sessionId"]

    def _consider(self, session, cancel, started, crop):
        ts = crop["observedAtUnixMilliseconds"]
        if crop["scope"] != "person" or ts < started or not 0 <= time.time()*1000-ts <= crop["maxAgeMilliseconds"]:
            return
        reason = sample_reason(crop["proposals"], session["productCode"])
        with self.lock:
            if cancel.is_set() or not self._active(session):
                return
            rows = self.history[crop["cameraIndex"]]
            if not eligible(rows, ts, reason):
                return
            key = "frozen:" + ":".join(str(crop[k]) for k in
                ("deviceId", "rgbSequenceNumber", "observedAtUnixMilliseconds", "trackId"))
            if self.service.store.frame_for_request(key):
                return
            png = base64.b64decode(crop["png"], validate=True)
            image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Invalid live crop")
            phash = int(_perceptual_hash(image), 16)
            if any((phash ^ previous).bit_count() <= 5 for _, previous, _ in rows):
                return
            evidence = {k:v for k,v in crop.items() if k not in ("png", "customerId")}
            evidence.update(collectionReason=reason, capturedAtUnixMilliseconds=ts)
            with tempfile.TemporaryDirectory(dir=self.service.state_root) as tmp:
                original, metadata = Path(tmp)/"crop.png", Path(tmp)/"crop.json"
                original.write_bytes(png)
                metadata.write_text(json.dumps(evidence), encoding="utf-8")
                self.service.registrar.register(session, dict(evidence, imagePath=original,
                    metadataPath=metadata), capture_request_id=key)
            rows.append((ts, phash, reason))
