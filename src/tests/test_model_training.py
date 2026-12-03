import json
import base64
import sqlite3
from contextlib import closing
import tempfile
import unittest
import threading
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi import HTTPException, Response

from model_training.api import ModelTrainingService
from model_training.hands_free import eligible, sample_reason
from model_training.capture import CaptureRegistrar
from model_training.exporter import YoloDatasetExporter, _session_assignments
from model_training.store import ModelTrainingStore


class _LiveClient:
    def __init__(self, capture: dict[str, object] | None = None) -> None:
        self.capture_payload = capture

    def cameras(self):
        return [{"id": 0, "deviceId": "camera-a", "status": "active"}]

    def capture(self, camera_index: int):
        assert camera_index == 0
        assert self.capture_payload is not None
        return dict(self.capture_payload)


class _CatalogClient:
    def products(self):
        return [{"id": 7, "code": "oil-1l", "name": "Cooking oil 1L", "barCode": "123"}]


def _route_endpoint(service: ModelTrainingService, path: str, method: str):
    for route in service.router().routes:
        if getattr(route, "path", None) == path and method in getattr(route, "methods", set()):
            return route.endpoint
    raise AssertionError(f"Route not found: {method} {path}")


class ModelTrainingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.store = ModelTrainingStore(self.root / "model_training.sqlite")
        self.store.replace_products(1, _CatalogClient().products())
        self.session = self.store.create_session(
            shop_id=1,
            product_code="oil-1l",
            scenario="hand",
            camera_index=0,
            device_id="camera-a",
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def source_capture(self) -> dict[str, object]:
        spool = self.root / "spool"
        spool.mkdir(exist_ok=True)
        image_path = spool / "capture.jpg"
        metadata_path = spool / "capture.json"
        image = np.zeros((2160, 3840, 3), dtype=np.uint8)
        image[300:1600, 1000:2200] = (40, 120, 220)
        self.assertTrue(cv2.imwrite(str(image_path), image))
        metadata_path.write_text(json.dumps({"cameraIndex": 0}), encoding="utf-8")
        return {
            "cameraIndex": 0,
            "cameraNumber": 1,
            "deviceId": "camera-a",
            "rgbSequenceNumber": 42,
            "capturedAtUnixMilliseconds": 123456,
            "width": 3840,
            "height": 2160,
            "imagePath": str(image_path),
            "metadataPath": str(metadata_path),
        }

    def test_capture_is_owned_and_proxy_is_mobile_sized(self) -> None:
        source = self.source_capture()
        frame = CaptureRegistrar(self.root / "state", self.store).register(
            self.session, source, capture_request_id="request-1"
        )
        owned = self.store.frame_image_path(frame["frameId"], "original")
        proxy = cv2.imread(str(self.store.frame_image_path(frame["frameId"], "review")))
        self.assertEqual(proxy.shape[:2], (720, 1280))

        Path(str(source["imagePath"])).unlink()
        Path(str(source["metadataPath"])).unlink()
        self.assertTrue(owned.is_file())
        self.assertEqual(frame["width"], 3840)
        self.assertEqual(len(frame["perceptualHash"]), 16)

    def test_frozen_crop_is_lossless_pending_deduplicated_and_exportable(self):
        image = np.arange(20*30*3, dtype=np.uint8).reshape(20, 30, 3)
        png = cv2.imencode(".png", image)[1].tobytes()
        class Live(_LiveClient):
            def frozen_crop(self, snapshot_id):
                index = 0 if snapshot_id.startswith("a") else 1
                return dict(cameraIndex=index, deviceId=("camera-a", "camera-b")[index], rgbSequenceNumber=42,
                            observedAtUnixMilliseconds=1234, trackId=8, proposals=[],
                            model="test.onnx", threshold=.1, png=base64.b64encode(png).decode())
        service = ModelTrainingService(state_root=self.root/"lab", api_token="test", shop_id=1,
                    live_client=Live(), catalog_client=_CatalogClient(), assets_root=self.root)
        service.store.replace_products(1, _CatalogClient().products())
        start = _route_endpoint(service, "/model-training/api/sessions", "POST")
        with self.assertRaises(HTTPException):
            start({"productCode":"oil-1l", "scenario":"other"}, "Bearer test")
        session = start({"productCode":"oil-1l", "scenario":"assisted_crop"}, "Bearer test")
        self.assertIsNone(session["cameraIndex"])
        capture = _route_endpoint(service, "/model-training/api/sessions/{session_id}/captures", "POST")
        def collect():
            return capture(session["sessionId"], "Bearer test", {"snapshotId": "a"*32})
        frame = collect()
        second = capture(session["sessionId"], "Bearer test", {"snapshotId": "b"*32})
        self.assertEqual((frame["cameraNumber"], second["cameraNumber"], second["deviceId"]), (1, 2, "camera-b"))
        fid = frame["frameId"]
        self.assertEqual(collect()["frameId"], fid)
        self.assertEqual(frame["annotationStatus"], "needs_review")
        self.assertEqual(service.store.frame_image_path(fid, "original").read_bytes(), png)
        self.assertFalse(service.store.export_rows())
        service.store.save_annotations(fid, [{"x1":.1,"y1":.2,"x2":.6,"y2":.8}])
        service.store.finalize_frame(fid, "accepted")
        result = YoloDatasetExporter(service.state_root, service.store).export()
        self.assertEqual((Path(result["path"])/"images"/"train"/(fid+".png")).read_bytes(), png)

    def test_hands_free_sampling_limits(self):
        self.assertEqual(sample_reason([{"label":"other"}, {"label":"oil"}], "oil"), "expected detected")
        self.assertEqual(sample_reason([{"label":"other"}], "oil"), "expected missing")
        self.assertEqual(sample_reason([], "oil"), "no detections")
        hit = [(1000, 0, "expected detected")]
        self.assertFalse(eligible(hit, 5999, "expected missing"))
        self.assertTrue(eligible(hit, 6000, "no detections"))
        self.assertFalse(eligible(hit, 30000, "expected detected"))
        self.assertTrue(eligible(hit, 31000, "expected detected"))
        self.assertFalse(eligible(hit*4, 99999, "expected detected"))
        self.assertFalse(eligible(hit*20, 99999, "expected missing"))

    def test_hands_free_no_visit_stays_pending_and_resume_restores_history(self):
        service = ModelTrainingService(state_root=self.root/"lab", api_token="test", shop_id=1,
                    live_client=_LiveClient(), catalog_client=_CatalogClient(), assets_root=self.root)
        service.store.replace_products(1, _CatalogClient().products())
        s = service.store.create_session(shop_id=1, product_code="oil-1l", scenario="assisted_crop", camera_index=None)
        c = service.collector
        with patch.object(threading.Thread, "start"):
            c.start(s["sessionId"])
            ts = int(time.time()*1000)
            img = np.arange(32*32*3,dtype=np.uint8).reshape(32,32,3)
            png = cv2.imencode(".png",img)[1].tobytes()
            crop = dict(scope="person", cameraIndex=2, deviceId="cam-c", trackId=8, visitId=None,
                        observedAtUnixMilliseconds=ts-7000, maxAgeMilliseconds=10000, rgbSequenceNumber=12,
                        proposals=[], png=base64.b64encode(png).decode())
            c._consider(s,c.cancel,ts-8000,crop)
            c._consider(s,c.cancel,ts-8000,dict(crop,observedAtUnixMilliseconds=ts,rgbSequenceNumber=13))
            frame = service.store.frame_for_request(f"frozen:cam-c:12:{ts-7000}:8")
            self.assertEqual((frame["annotationStatus"],frame["cameraNumber"],frame["proposals"]),("needs_review",3,[]))
            self.assertEqual(service.store.frame_image_path(frame["frameId"],"original").read_bytes(),png)
            c.pause()
            c.start(s["sessionId"])
            self.assertEqual(c.status(s["sessionId"])["cameras"],{2:{"no detections":1}})
            c.pause()
            self.assertFalse(c.status(s["sessionId"])["running"])

    def test_hands_free_worker_collects_without_browser_poll_or_visit(self):
        png = cv2.imencode(".png",np.zeros((30,30,3),np.uint8))[1].tobytes()
        wrong = [{"label":"other","score":.8,"boundingBoxInCrop":{"x1":2,"y1":4,"x2":12,"y2":18}}]
        class Live(_LiveClient):
            def product_observations(self):
                return [dict(cameraIndex=1, deviceId="b", scope="person", freshness="current",
                             candidates=wrong, observedAtUnixMilliseconds=int(time.time()*1000))]
            def latest_training_crop(self,index):
                return dict(cameraIndex=index,deviceId="b",scope="person",proposals=wrong,trackId=4,
                            rgbSequenceNumber=15,maxAgeMilliseconds=5000,visitId=None,
                            observedAtUnixMilliseconds=int(time.time()*1000),png=base64.b64encode(png).decode())
        service = ModelTrainingService(state_root=self.root/"lab", api_token="test", shop_id=1,
                    live_client=Live(), catalog_client=_CatalogClient(), assets_root=self.root)
        service.store.replace_products(1, _CatalogClient().products())
        sid = service.store.create_session(shop_id=1, product_code="oil-1l", scenario="assisted_crop",
                                           camera_index=None)["sessionId"]
        control = _route_endpoint(service, "/model-training/api/sessions/{session_id}/hands-free/{action}", "POST")
        with self.assertRaises(HTTPException):
            control(sid,"start",None)
        control(sid,"start","Bearer test")
        self.addCleanup(service.collector.pause)
        deadline = time.monotonic()+5
        while not service.collector.status(sid)["cameras"] and time.monotonic()<deadline:
            time.sleep(.02)
        self.assertEqual(service.collector.status(sid)["cameras"],{1:{"expected missing":1}})
        _route_endpoint(service,"/model-training/api/sessions/{session_id}/stop","POST")(sid,"Bearer test")
        self.assertFalse(service.collector.status(sid)["running"])

    def test_explicit_intents_export_without_reassigning_old_collections(self) -> None:
        registrar = CaptureRegistrar(self.root / "state", self.store)
        frames = []
        for index, intent in enumerate(("development", "training", "training", "validation", "gold_test")):
            session = self.store.create_session(shop_id=1, product_code="oil-1l", dataset_intent=intent)
            if intent == "development":
                # Simulate the persisted value from an installation before explicit splits.
                with self.store._connection() as connection:
                    connection.execute("UPDATE mt_capture_sessions SET dataset_intent='development' WHERE session_id=?", (session["sessionId"],))
            frame = registrar.register(session, self.source_capture(), capture_request_id=f"intent-{index}")
            self.store.save_annotations(frame["frameId"], [{"x1": .1, "y1": .1, "x2": .5, "y2": .5}])
            self.store.finalize_frame(frame["frameId"], "accepted")
            frames.append(frame)
        exporter = YoloDatasetExporter(self.root / "state", self.store)
        dataset = exporter.export()
        self.assertEqual(dataset["counts"], {"train": 3, "val": 1, "test": 1})
        self.assertIsNone(dataset["splitWarning"])
        self.assertEqual(dataset["splitPolicy"], "explicit_session_intent_v1")
        for frame, split in zip(frames, ("train", "train", "train", "val", "test")):
            self.assertTrue((Path(dataset["path"]) / "labels" / split / f"{frame['frameId']}.txt").exists())
        reopened = ModelTrainingStore(self.root / "model_training.sqlite")
        self.assertEqual(reopened.get_frame(frames[0]["frameId"])["datasetIntent"], "training")
        self.assertEqual(reopened.get_frame(frames[3]["frameId"])["datasetIntent"], "validation")
        manifest_path = Path(dataset["path"]) / "manifest.json"
        original_manifest = manifest_path.read_bytes()
        second = exporter.export()
        self.assertEqual(second["counts"], dataset["counts"])
        self.assertEqual(manifest_path.read_bytes(), original_manifest)

    def test_session_api_accepts_validation_and_rejects_invalid_intent(self) -> None:
        service = ModelTrainingService(
            state_root=self.root / "intent-api", api_token="secret", shop_id=1,
            live_client=_LiveClient(), catalog_client=_CatalogClient(),
            assets_root=Path(__file__).resolve().parent.parent / "model_training_ui")
        service.store.replace_products(1, _CatalogClient().products())
        create = _route_endpoint(service, "/model-training/api/sessions", "POST")
        payload = {"cameraIndex": 0, "productCode": "oil-1l"}
        self.assertEqual(create(payload, "Bearer secret")["datasetIntent"], "training")
        validation = create({**payload, "datasetIntent": "validation"}, "Bearer secret")
        self.assertEqual(validation["datasetIntent"], "validation")
        self.assertEqual(service.store.active_session()["datasetIntent"], "validation")
        with self.assertRaises(HTTPException) as invalid:
            create({**payload, "datasetIntent": "random"}, "Bearer secret")
        self.assertEqual(invalid.exception.status_code, 422)
        self.assertEqual(service.store.active_session()["sessionId"], validation["sessionId"])
        self.assertEqual(create({**payload, "datasetIntent": "development"}, "Bearer secret")["datasetIntent"], "training")

    def test_explicit_split_coverage_and_legacy_training_only(self) -> None:
        def row(session, intent, code, positive=True):
            return {"sessionId": session, "datasetIntent": intent, "productCode": code,
                    "annotations": [{"productCode": code}] if positive else []}

        legacy = [row(str(i), "development", "oil-1l") for i in range(12)]
        assignments, warning = _session_assignments(legacy)
        self.assertEqual(set(assignments.values()), {"train"})
        self.assertIn("train-only", warning)
        rows = [row("oil-train", "training", "oil-1l"), row("oil-val", "validation", "oil-1l"),
                row("cola-train", "training", "cola"), row("cola-val", "validation", "cola")]
        assignments, warning = _session_assignments(rows)
        self.assertEqual(assignments, {"oil-train": "train", "oil-val": "val", "cola-train": "train", "cola-val": "val"})
        self.assertIsNone(warning)
        self.assertEqual(_session_assignments(list(reversed(rows))), (assignments, warning))
        rows[-1] = row("cola-val", "validation", "cola", positive=False)
        assignments, warning = _session_assignments(rows)
        self.assertIn("Missing labeled validation examples for: cola", warning)
        self.assertEqual(assignments["cola-val"], "val")
        _, warning = _session_assignments([row("only-val", "validation", "oil-1l")])
        self.assertIn("Missing labeled training examples", warning)
        with self.assertRaises(ValueError):
            _session_assignments([row("bad", "unknown", "oil-1l")])
        with self.assertRaises(ValueError):
            _session_assignments([row("same", "training", "oil-1l"), row("same", "validation", "oil-1l")])

    def test_training_validation_ui_controls(self) -> None:
        ui = Path(__file__).resolve().parent.parent / "model_training_ui"
        page = (ui / "index.html").read_text(encoding="utf-8")
        script = (ui / "model-training.js").read_text(encoding="utf-8")
        self.assertIn('id="dataset-intent"', page)
        self.assertIn('value="training">Training', page)
        self.assertIn('value="validation">Validation', page)
        self.assertIn('datasetIntent: el["dataset-intent"].value', script)
        self.assertIn('el["dataset-intent"].disabled = !app.connected || Boolean(active)', script)
        self.assertIn('intentLabel(frame.datasetIntent)', script)
        self.assertIn('intentLabel(session.datasetIntent)', script)

    def test_delete_selected_session_preserves_other_sessions_and_exports(self) -> None:
        service = ModelTrainingService(
            state_root=self.root / "delete-api", api_token="secret", shop_id=1,
            live_client=_LiveClient(), catalog_client=_CatalogClient(),
            assets_root=Path(__file__).resolve().parent.parent / "model_training_ui")
        service.store.replace_products(1, _CatalogClient().products())
        selected = service.store.create_session(shop_id=1, product_code="oil-1l")
        frame = service.registrar.register(selected, self.source_capture(), capture_request_id="delete-export")
        service.store.save_annotations(frame["frameId"], [{"x1": .1, "y1": .1, "x2": .5, "y2": .5}])
        service.store.finalize_frame(frame["frameId"], "accepted")
        dataset = service.exporter.export()
        original = service.store.frame_image_path(frame["frameId"], "original")
        exported = Path(dataset["path"]) / "images/train" / f"{frame['frameId']}.jpg"
        saved_bytes = exported.read_bytes()
        active = service.store.create_session(shop_id=1, product_code="oil-1l")
        delete = _route_endpoint(service, "/model-training/api/sessions/{session_id}", "DELETE")
        confirmation = {"confirmation": "DELETE SELECTED SESSION"}
        with self.assertRaises(HTTPException) as unauthorized:
            delete(selected["sessionId"], confirmation, None)
        self.assertEqual(unauthorized.exception.status_code, 401)
        with self.assertRaises(HTTPException) as unconfirmed:
            delete(selected["sessionId"], {}, "Bearer secret")
        self.assertEqual(unconfirmed.exception.status_code, 422)
        result = delete(selected["sessionId"], confirmation, "Bearer secret")
        self.assertEqual(result["frameCount"], 1)
        self.assertFalse(original.exists())
        self.assertEqual(exported.read_bytes(), saved_bytes)
        self.assertEqual(service.store.active_session()["sessionId"], active["sessionId"])
        with self.assertRaises(HTTPException) as missing:
            delete(selected["sessionId"], confirmation, "Bearer secret")
        self.assertEqual(missing.exception.status_code, 404)
        self.assertEqual(delete(active["sessionId"], confirmation, "Bearer secret")["frameCount"], 0)
        self.assertIsNone(service.store.active_session())

    def test_collection_walk_supports_multiple_cameras_and_review_products(self) -> None:
        self.store.replace_products(1, _CatalogClient().products() + [
            {"id": 8, "code": "cola", "name": "Cola"},
        ])
        session = self.store.create_session(shop_id=1)
        registrar = CaptureRegistrar(self.root / "state", self.store)
        frames = []
        for index, code in enumerate(("oil-1l", "cola")):
            source = self.source_capture()
            source.update(cameraIndex=index, deviceId=f"camera-{index}")
            frame = registrar.register(session, source, capture_request_id=f"walk-{index}")
            self.assertIsNone(frame["productCode"])
            self.store.save_annotations(frame["frameId"], [
                {"x1": .1, "y1": .1, "x2": .6, "y2": .6},
            ], product_code=code, scenario="hand")
            reviewed = self.store.finalize_frame(frame["frameId"], "accepted")
            self.assertEqual(reviewed["productCode"], code)
            self.assertEqual(reviewed["scenario"], "hand")
            self.assertEqual(reviewed["cameraIndex"], index)
            frames.append(frame)
        dataset = YoloDatasetExporter(self.root / "state", self.store).export()
        self.assertEqual(set(dataset["modelLabels"]), {"oil-1l", "cola"})
        for frame in frames:
            self.assertTrue((Path(dataset["path"]) / "labels/train" / f"{frame['frameId']}.txt").exists())
        with self.assertRaises(ValueError):
            self.store.save_annotations(frames[0]["frameId"], [], product_code="unknown")

    def test_legacy_session_migration_preserves_annotations(self) -> None:
        frame = CaptureRegistrar(self.root / "state", self.store).register(
            self.session, self.source_capture(), capture_request_id="migration")
        self.store.save_annotations(frame["frameId"], [{"x1": .1, "y1": .1, "x2": .5, "y2": .5}])
        with closing(sqlite3.connect(self.root / "model_training.sqlite")) as connection:
            dump = "\n".join(connection.iterdump())
        dump = dump.replace("\n                    product_code TEXT,", "\n                    product_code TEXT NOT NULL,")
        dump = dump.replace("product_name_snapshot TEXT,", "product_name_snapshot TEXT NOT NULL,")
        path = self.root / "legacy.sqlite"
        with closing(sqlite3.connect(path)) as connection:
            connection.executescript(dump)
        for _ in range(2):
            migrated = ModelTrainingStore(path)
            preserved = migrated.get_frame(frame["frameId"])
            self.assertEqual(preserved["productCode"], "oil-1l")
            self.assertEqual(len(preserved["annotations"]), 1)
        self.assertIsNone(migrated.create_session(shop_id=1)["productCode"])

    def test_capture_api_selects_camera_per_frame(self) -> None:
        live = _LiveClient()
        service = ModelTrainingService(
            state_root=self.root / "api-state", api_token="secret", shop_id=1,
            live_client=live, catalog_client=_CatalogClient(),
            assets_root=Path(__file__).resolve().parent.parent / "model_training_ui")
        session = service.store.create_session(shop_id=1)
        source = self.source_capture()
        source.update(cameraIndex=1, deviceId="camera-b")
        capture = _route_endpoint(service, "/model-training/api/sessions/{session_id}/captures", "POST")
        with patch.object(live, "cameras", return_value=[{"id": 1, "deviceId": "camera-b"}]), patch.object(live, "capture", return_value=source) as request:
            frame = capture(session["sessionId"], "Bearer secret", {"cameraIndex": 1})
            request.assert_called_once_with(1)
            self.assertEqual(frame["cameraIndex"], 1)
            self.assertEqual(frame["sessionId"], session["sessionId"])
            source["deviceId"] = "wrong-camera"
            with self.assertRaises(HTTPException) as mismatch:
                capture(session["sessionId"], "Bearer secret", {"cameraIndex": 1})
            self.assertEqual(mismatch.exception.status_code, 502)

    def test_new_sessions_require_product_and_camera_and_keep_them_fixed(self) -> None:
        live = _LiveClient()
        service = ModelTrainingService(
            state_root=self.root / "fixed-api", api_token="secret", shop_id=1,
            live_client=live, catalog_client=_CatalogClient(),
            assets_root=Path(__file__).resolve().parent.parent / "model_training_ui")
        service.store.replace_products(1, _CatalogClient().products())
        create = _route_endpoint(service, "/model-training/api/sessions", "POST")
        for payload in ({}, {"cameraIndex": 0}, {"productCode": "oil-1l"}):
            with self.assertRaises(HTTPException) as missing:
                create(payload, "Bearer secret")
            self.assertEqual(missing.exception.status_code, 422)
        session = create({"cameraIndex": 0, "productCode": "oil-1l"}, "Bearer secret")
        capture = _route_endpoint(service, "/model-training/api/sessions/{session_id}/captures", "POST")
        with patch.object(live, "capture") as request:
            with self.assertRaises(HTTPException) as wrong_camera:
                capture(session["sessionId"], "Bearer secret", {"cameraIndex": 1})
            self.assertEqual(wrong_camera.exception.status_code, 409)
            request.assert_not_called()
        live.capture_payload = self.source_capture()
        frame = capture(session["sessionId"], "Bearer secret")
        self.assertEqual(frame["productCode"], "oil-1l")
        self.assertEqual(frame["cameraIndex"], 0)
        with self.assertRaisesRegex(ValueError, "Product is fixed"):
            service.store.save_annotations(frame["frameId"], [], product_code="cola")
        with self.assertRaisesRegex(ValueError, "Product is fixed"):
            service.store.save_annotations(frame["frameId"], [
                {"productCode": "cola", "x1": .1, "y1": .1, "x2": .5, "y2": .5}])

    def test_annotations_export_to_normalized_yolo_label(self) -> None:
        frame = CaptureRegistrar(self.root / "state", self.store).register(
            self.session, self.source_capture(), capture_request_id="request-2"
        )
        self.store.save_annotations(
            frame["frameId"],
            [{"x1": 0.25, "y1": 0.2, "x2": 0.75, "y2": 0.8}],
        )
        self.store.finalize_frame(frame["frameId"], "accepted")

        dataset = YoloDatasetExporter(self.root / "state", self.store).export()
        label = Path(dataset["path"]) / "labels" / "train" / f"{frame['frameId']}.txt"
        self.assertEqual(label.read_text(encoding="ascii"), "0 0.50000000 0.50000000 0.50000000 0.60000000\n")
        data_yaml = (Path(dataset["path"]) / "data.yaml").read_text(encoding="utf-8")
        self.assertIn('  0: "006_oil-1l"', data_yaml)
        self.assertNotIn("test: images/test", data_yaml)
        class_map = json.loads(
            (Path(dataset["path"]) / "class-map.json").read_text(encoding="utf-8")
        )
        self.assertEqual(class_map["classIds"], {"oil-1l": 0})
        self.assertEqual(class_map["modelLabels"], {"oil-1l": "006_oil-1l"})
        self.assertEqual(dataset["modelLabels"], {"oil-1l": "006_oil-1l"})
        self.assertIn("train-only", dataset["splitWarning"])

    def test_not_visible_is_exported_as_empty_label(self) -> None:
        frame = CaptureRegistrar(self.root / "state", self.store).register(
            self.session, self.source_capture(), capture_request_id="request-3"
        )
        self.store.finalize_frame(frame["frameId"], "not_visible")
        dataset = YoloDatasetExporter(self.root / "state", self.store).export()
        label = Path(dataset["path"]) / "labels" / "train" / f"{frame['frameId']}.txt"
        self.assertEqual(label.read_text(encoding="ascii"), "")

    def test_catalog_excludes_all_duplicate_codes_and_recovers_on_refresh(self) -> None:
        service = ModelTrainingService(
            state_root=self.root / "duplicate-api-state", api_token="secret", shop_id=1,
            live_client=_LiveClient(), catalog_client=_CatalogClient(),
            assets_root=Path(__file__).resolve().parent.parent / "model_training_ui",
        )
        routes = {route.path: route.endpoint for route in service.router().routes}
        unique = {"id": 42, "code": "unique", "name": "Unique product"}
        oil = _CatalogClient().products()[0]
        service.store.replace_products(1, [oil, unique])
        catalog = [oil, unique, {**oil, "id": 43, "code": " oil-1l ", "name": "Conflicting oil"}]
        with patch.object(service.catalog_client, "products", return_value=catalog):
            with self.assertLogs("model_training.api", level="WARNING") as logs:
                result = routes["/model-training/api/products"](Response())
            self.assertIn("ModelTrainingService.load_current_products", logs.output[0])
            self.assertEqual(result["count"], 1)
            self.assertEqual([p["code"] for p in result["products"]], ["unique"])
            self.assertEqual(result["duplicateProductCodes"], ["oil-1l"])
            self.assertEqual(result["excludedProductCount"], 2)
            self.assertIn("oil-1l", result["warning"])
            with self.assertRaisesRegex(ValueError, "Unknown active product"):
                service.store.create_session(shop_id=1, product_code="oil-1l")
            # Historical identities are retained, but are not selectable.
            self.assertEqual(len(service.store.list_products(active_only=False)), 2)
        with patch.object(service.catalog_client, "products", return_value=[oil, oil]):
            result = routes["/model-training/api/products/refresh"]("Bearer secret")
            self.assertEqual(result["products"], [])
            self.assertEqual(result["excludedProductCount"], 2)
            self.assertIsNotNone(result["warning"])
        with patch.object(service.catalog_client, "products", return_value=[oil, unique]):
            result = routes["/model-training/api/products/refresh"]("Bearer secret")
            self.assertEqual(result["count"], 2)
            self.assertIsNone(result["warning"])
            self.assertEqual(result["duplicateProductCodes"], [])
            self.assertEqual(result["excludedProductCount"], 0)

    def test_api_requires_auth_and_refreshes_products(self) -> None:
        service = ModelTrainingService(
            state_root=self.root / "api-state",
            api_token="secret",
            shop_id=1,
            live_client=_LiveClient(),
            catalog_client=_CatalogClient(),
            assets_root=Path(__file__).resolve().parent.parent / "model_training_ui",
        )
        app_routes = list(service.app().routes)
        for route in list(app_routes):
            original_router = getattr(route, "original_router", None)
            if original_router is not None:
                app_routes.extend(original_router.routes)
        routes = {
            getattr(route, "path", ""): route.endpoint
            for route in app_routes
            if hasattr(route, "endpoint")
        }
        with self.assertRaises(HTTPException) as unauthorized:
            routes["/model-training/api/products/refresh"](None)
        self.assertEqual(unauthorized.exception.status_code, 401)
        refreshed = routes["/model-training/api/products/refresh"]("Bearer secret")
        self.assertEqual(refreshed["products"][0]["code"], "oil-1l")
        with patch.object(service.catalog_client, "products", return_value=[]) as fetch:
            response = Response()
            self.assertEqual(routes["/model-training/api/products"](response)["products"], [])
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            routes["/model-training/api/products"](Response())
            self.assertEqual(fetch.call_count, 2)
        service.store.replace_products(1, _CatalogClient().products())
        with patch.object(service.catalog_client, "products", side_effect=RuntimeError("401 Unauthorized")):
            with self.assertRaises(HTTPException) as unavailable:
                routes["/model-training/api/products"](Response())
            self.assertEqual(unavailable.exception.status_code, 502)
            self.assertEqual(len(service.store.list_products()), 1)
        cameras = routes["/model-training/api/cameras"]()
        self.assertEqual(cameras["cameras"][0]["cameraNumber"], 1)

        ui_root = Path(__file__).resolve().parent.parent / "model_training_ui"
        page = (ui_root / "index.html").read_text(encoding="utf-8")
        script = (ui_root / "model-training.js").read_text(encoding="utf-8")
        self.assertIn('id="product-search"', page)
        self.assertIn('id="catalog-warning"', page)
        self.assertIn('el["catalog-warning"].textContent = products.warning || ""', script)
        self.assertIn("function renderProducts()", script)
        self.assertIn('item.barCode', script)
        self.assertIn("function restoreCameraSelection()", script)
        self.assertIn('localStorage.setItem("modelTrainingCameraIndex"', script)
        self.assertIn("refreshQueueState", script)
        self.assertIn("window.setInterval(refreshQueueState, 2000)", script)
        self.assertNotIn("function sessionMatchesSelection()", script)
        self.assertIn('id="stop-session"', page)
        self.assertIn("await createSessionFromSelection();", script)
        self.assertIn('id="working-session"', page)
        self.assertIn('id="exported-session"', page)
        self.assertIn("function refreshSessionLists", script)
        self.assertIn("exportedOnly=true", script)
        self.assertGreater(page.index('class="panel preview-panel"'), page.index('class="panel setup-panel"'))
        preview_start = page.index('class="panel preview-panel"')
        review_start = page.index('class="panel review-panel"')
        self.assertIn('id="capture"', page[preview_start:review_start])

        stylesheet = (ui_root / "model-training.css").read_text(encoding="utf-8")
        self.assertIn("max-width: 100%", stylesheet)
        self.assertNotIn("object-fit: contain; touch-action", stylesheet)

    def test_review_queue_state_tracks_pending_frame_ids(self) -> None:
        frame = CaptureRegistrar(self.root / "state", self.store).register(
            self.session, self.source_capture(), capture_request_id="queue-state"
        )
        pending = self.store.frame_queue_state(status="needs_review")
        self.assertEqual(pending, {"count": 1, "frameIds": [frame["frameId"]]})

        self.store.save_annotations(
            frame["frameId"],
            [{"x1": 0.25, "y1": 0.25, "x2": 0.75, "y2": 0.75}],
        )
        self.store.finalize_frame(frame["frameId"], "accepted")
        self.assertEqual(
            self.store.frame_queue_state(status="needs_review"),
            {"count": 0, "frameIds": []},
        )

    def test_sessions_track_pending_unexported_and_exported_frames(self) -> None:
        registrar = CaptureRegistrar(self.root / "state", self.store)
        exported_frame = registrar.register(
            self.session, self.source_capture(), capture_request_id="membership-exported"
        )
        self.store.save_annotations(
            exported_frame["frameId"],
            [{"x1": 0.2, "y1": 0.2, "x2": 0.8, "y2": 0.8}],
        )
        self.store.finalize_frame(exported_frame["frameId"], "accepted")
        YoloDatasetExporter(self.root / "state", self.store).export()

        pending_frame = registrar.register(
            self.session, self.source_capture(), capture_request_id="membership-pending"
        )
        summary = self.store.get_session(self.session["sessionId"])
        self.assertEqual(summary["frameCount"], 2)
        self.assertEqual(summary["pendingCount"], 1)
        self.assertEqual(summary["exportedCount"], 1)
        self.assertEqual(summary["unexportedCount"], 0)
        self.assertEqual(summary["datasetVersions"], ["dataset-v0001"])
        self.assertEqual(
            [item["sessionId"] for item in self.store.list_sessions(group="working")],
            [self.session["sessionId"]],
        )
        self.assertEqual(
            [item["sessionId"] for item in self.store.list_sessions(group="exported")],
            [self.session["sessionId"]],
        )
        self.assertEqual(
            [item["frameId"] for item in self.store.list_frames(
                session_id=self.session["sessionId"], exported_only=True
            )],
            [exported_frame["frameId"]],
        )
        self.assertEqual(
            self.store.frame_queue_state(
                status="needs_review", session_id=self.session["sessionId"]
            ),
            {"count": 1, "frameIds": [pending_frame["frameId"]]},
        )

        self.store.save_annotations(
            pending_frame["frameId"],
            [{"x1": 0.3, "y1": 0.3, "x2": 0.7, "y2": 0.7}],
        )
        self.store.finalize_frame(pending_frame["frameId"], "accepted")
        summary = self.store.get_session(self.session["sessionId"])
        self.assertEqual(summary["pendingCount"], 0)
        self.assertEqual(summary["unexportedCount"], 1)

    def test_existing_dataset_manifest_backfills_membership(self) -> None:
        frame = CaptureRegistrar(self.root / "state", self.store).register(
            self.session, self.source_capture(), capture_request_id="legacy-membership"
        )
        self.store.save_annotations(
            frame["frameId"],
            [{"x1": 0.2, "y1": 0.2, "x2": 0.8, "y2": 0.8}],
        )
        self.store.finalize_frame(frame["frameId"], "accepted")
        YoloDatasetExporter(self.root / "state", self.store).export()
        with self.store._connection() as connection:
            connection.execute("DELETE FROM mt_dataset_frames")

        reopened = ModelTrainingStore(self.root / "model_training.sqlite")
        summary = reopened.get_session(self.session["sessionId"])
        self.assertEqual(summary["exportedCount"], 1)
        self.assertEqual(summary["datasetVersions"], ["dataset-v0001"])

    def test_clear_current_session_removes_only_owned_session_files(self) -> None:
        state_root = self.root / "api-state"
        service = ModelTrainingService(
            state_root=state_root,
            api_token="secret",
            shop_id=1,
            live_client=_LiveClient(),
            catalog_client=_CatalogClient(),
            assets_root=Path(__file__).resolve().parent.parent / "model_training_ui",
        )
        service.store.replace_products(1, _CatalogClient().products())
        session = service.store.create_session(
            shop_id=1,
            product_code="oil-1l",
            scenario="hand",
            camera_index=0,
            device_id="camera-a",
        )
        source = self.source_capture()
        frame = service.registrar.register(session, source, capture_request_id="clear-current")
        owned_paths = [
            service.store.frame_image_path(frame["frameId"], variant)
            for variant in ("original", "review", "thumbnail")
        ]
        clear = _route_endpoint(service, "/model-training/api/sessions/active", "DELETE")

        with self.assertRaises(HTTPException) as invalid_confirmation:
            clear({"confirmation": "yes"}, "Bearer secret")
        self.assertEqual(invalid_confirmation.exception.status_code, 422)
        result = clear({"confirmation": "CLEAR CURRENT SESSION"}, "Bearer secret")

        self.assertEqual(result["frameCount"], 1)
        self.assertIsNone(service.store.active_session())
        self.assertEqual(service.store.list_frames(), [])
        self.assertTrue(Path(str(source["imagePath"])).is_file())
        self.assertTrue(all(not path.exists() for path in owned_paths))

    def test_clear_all_training_data_removes_datasets_and_resets_version(self) -> None:
        state_root = self.root / "api-state"
        service = ModelTrainingService(
            state_root=state_root,
            api_token="secret",
            shop_id=1,
            live_client=_LiveClient(),
            catalog_client=_CatalogClient(),
            assets_root=Path(__file__).resolve().parent.parent / "model_training_ui",
        )
        service.store.replace_products(1, _CatalogClient().products())

        def add_accepted_frame(request_id: str) -> None:
            session = service.store.create_session(
                shop_id=1,
                product_code="oil-1l",
                scenario="hand",
                camera_index=0,
                device_id="camera-a",
            )
            frame = service.registrar.register(session, self.source_capture(), capture_request_id=request_id)
            service.store.save_annotations(
                frame["frameId"],
                [{"x1": 0.2, "y1": 0.2, "x2": 0.8, "y2": 0.8}],
            )
            service.store.finalize_frame(frame["frameId"], "accepted")

        add_accepted_frame("before-clear")
        self.assertEqual(service.exporter.export()["datasetVersion"], "dataset-v0001")
        clear = _route_endpoint(service, "/model-training/api/training-data", "DELETE")

        with self.assertRaises(HTTPException) as unauthorized:
            clear({"confirmation": "CLEAR ALL TRAINING DATA"}, None)
        self.assertEqual(unauthorized.exception.status_code, 401)
        result = clear({"confirmation": "CLEAR ALL TRAINING DATA"}, "Bearer secret")

        self.assertEqual(result["sessions"], 1)
        self.assertEqual(result["frames"], 1)
        self.assertEqual(result["datasets"], 1)
        self.assertEqual(len(service.store.list_products()), 1)
        self.assertEqual(list((state_root / "datasets").iterdir()), [])
        self.assertTrue(service.registrar.captures_root.is_dir())

        add_accepted_frame("after-clear")
        self.assertEqual(service.exporter.export()["datasetVersion"], "dataset-v0001")



if __name__ == "__main__":
    unittest.main()
