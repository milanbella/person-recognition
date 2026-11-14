import argparse
from pipeline.camera_logging import camera_log_fields, configure_camera_logging
import json
import math
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import depthai as dai
import numpy as np

from pipeline.body_evidence import (
    BodyEvidence,
    BodyEvidenceExtractor,
    add_body_evidence_args,
    build_body_evidence_extractor,
    scale_body_evidence_heights,
)
from pipeline.camera import (
    configure_live_device,
    device_identifier,
    format_usb_connection,
    list_available_devices,
    print_available_devices,
)
from pipeline.config import (
    DEFAULT_DETECTION_INPUT_HEIGHT,
    DEFAULT_DETECTION_INPUT_WIDTH,
    DEFAULT_DETECTION_NMS_THRESHOLD,
    DEFAULT_DETECTION_SCORE_THRESHOLD,
    DEFAULT_PERSON_DETECTOR_BACKEND,
    DEFAULT_PERSON_DETECTOR_MODEL,
    DEFAULT_PERSON_TRACKER_BACKEND,
    DEFAULT_MAX_RGB_DEPTH_DELTA_MS,
    DEFAULT_TRACKING_IOU_THRESHOLD,
    DEFAULT_TRACKING_MAX_MISSED,
)
from pipeline.depth import (
    CameraIntrinsics,
    DepthSample,
    DepthEntranceState,
    colorize_depth,
    draw_depth_samples,
    intrinsics_from_matrix,
    plane_enter_direction_from_args,
    plane_from_args,
    process_depth_entrance_logic,
    process_depth_plane_logic,
    resolve_plane_json_path,
    add_plane_track_split_recovery_args,
    scale_depth_samples,
)
from pipeline.detection import DETECTOR_BACKEND_CHOICES, PersonDetector, build_person_detector
from pipeline.face_identity import (
    FaceRecognizer,
    RecognizedFace,
    add_face_identity_args,
    build_face_recognizer,
    draw_recognized_faces,
    face_recognition_eligible_tracks,
    scale_recognized_faces,
)
from pipeline.mjpeg_stream_server import MjpegStreamServer
from pipeline.observer_api import (
    ObserverCameraSnapshot,
    build_observer_camera_snapshot,
    observer_snapshot_payload,
)
from pipeline.performance import LivePerformanceLogger
from pipeline.pose import (
    DEFAULT_POSE_KEYPOINT_THRESHOLD,
    DEFAULT_POSE_MODEL,
    DEFAULT_POSE_SCORE_THRESHOLD,
    PoseEstimationWorker,
    PoseObservation,
    PoseRequest,
    YoloOnnxPoseEstimator,
    crop_person_for_pose,
    draw_pose_observation,
)
from pipeline.plane_crossing_evidence import (
    PlaneEvidenceFrame,
    render_plane_crossing_contact_sheet,
    select_plane_evidence_frames,
)
from pipeline.product_detection import (
    DEFAULT_PRODUCT_MODEL,
    DEFAULT_PRODUCT_SCORE_THRESHOLD,
    ProductCropRequest,
    ProductRecognitionResult,
    ProductRecognitionWorker,
    YoloOnnxProductDetector,
    expanded_person_crop,
    translate_product_detection,
)
from pipeline.product_interaction import ProductInteractionCoordinator
from pipeline.product_training_capture import ProductTrainingCaptureService
from pipeline.rgbd_recording import DEFAULT_PLANE_CALIBRATIONS_DIR
from pipeline.shelf_anchors import (
    ShelfAnchorManager,
)
from pipeline.shelf_api import (
    ShelfCameraSnapshot,
    build_shelf_camera_snapshot,
)
from pipeline.shelf_config import (
    DEFAULT_SHELF_CALIBRATIONS_DIR,
    DEFAULT_SHELF_CONFIG_PATH,
    ShelfWatchingConfig,
    load_shelf_config,
    validate_shelf_config_for_live_cameras,
)
from pipeline.shelf_person_depth import sample_shelf_person_depth
from pipeline.shelf_proximity import (
    ShelfCameraObservation,
    person_to_shelf_distance_mm,
)
from pipeline.shelf_position_push import ShelfPositionPushService
from pipeline.shelf_regions import (
    SHELF_REGION_SCHEMA_VERSION,
    ShelfRegion,
    depth_calibration_identity,
    load_camera_shelf_regions,
    shelf_regions_path,
)
from pipeline.shop_state_store import DEFAULT_SHOP_STATE_DB, ShopStateStore
from pipeline.tracking import PersonTracker, Track, build_person_tracker, draw_tracks, scale_tracks
from pipeline.visit_identity import VisitAssignment, add_visit_identity_args, draw_visit_labels
from pipeline.visit_registry import (
    CAMERA_ROLE_ENTRANCE,
    FrameEvidence,
    TrackVisitEvidence,
    VisitRegistry,
    VisitRegistryDecision,
    add_visit_registry_args,
    build_track_visit_evidence,
    is_entrance_enabled,
    is_observer_enabled,
)
from replay_synced_rgbd_streams import (
    ReplayArtifactWriter,
    VisitPlaneState,
    _visit_plane_inside,
    _visit_plane_outside,
    fit_to_window,
    log_plane_trace,
    tile_frames,
)


DEFAULT_LIVE_CAMERA_FPS = 30
DEFAULT_LIVE_FRAME_WIDTH = 1920
DEFAULT_LIVE_FRAME_HEIGHT = 1080
DEFAULT_LIVE_PROCESSING_WIDTH = 1280
DEFAULT_LIVE_PROCESSING_HEIGHT = 720
CAMERA_CONNECT_ATTEMPTS = 5
CAMERA_CONNECT_RETRY_DELAY_SECONDS = 2.0
CAMERA_START_DELAY_SECONDS = 1.0
PRODUCT_TRAINING_CAPTURE_WIDTH = 3840
PRODUCT_TRAINING_CAPTURE_HEIGHT = 2160
DEFAULT_PRODUCT_TRAINING_CAPTURES_DIR = Path(
    "/var/lib/person-recognition/product-training-captures"
)


@dataclass
class LiveDepthPacket:
    sequence_num: int
    host_synced_seconds: float
    device_monotonic_seconds: float
    frame_mm: np.ndarray


@dataclass(frozen=True)
class ProcessedLiveFrame:
    overlay: np.ndarray
    observer_snapshot: ObserverCameraSnapshot | None
    shelf_snapshot: ShelfCameraSnapshot | None


@dataclass(frozen=True)
class LiveRgbTrackSnapshot:
    sequence_num: int
    host_synced_seconds: float
    processing_frame: np.ndarray
    processing_tracks: tuple[Track, ...]
    display_tracks: tuple[Track, ...]
    recognized_faces: tuple[RecognizedFace, ...]
    body_evidence_by_track: dict[int, BodyEvidence]


@dataclass(frozen=True)
class LiveInteractionDepthFrame:
    rgb_sequence_number: int
    depth_sequence_number: int
    timestamp_delta_milliseconds: float
    frame_mm: np.ndarray


def resolve_product_interaction_depth(
    result: ProductRecognitionResult,
    state: "LiveSyncedStreamState",
) -> tuple[str, LiveInteractionDepthFrame | None]:
    """Resolve an exact delayed RGB/depth join without substituting another frame."""
    for depth_frame in reversed(state.recent_interaction_depth_frames):
        if depth_frame.rgb_sequence_number == result.rgb_sequence_number:
            return "matched", depth_frame

    if (
        state.recent_interaction_depth_frames
        and state.recent_interaction_depth_frames[-1].rgb_sequence_number
        > result.rgb_sequence_number
    ):
        return "expired", None
    return "waiting", None


@dataclass
class LiveSyncedStreamState:
    device_id: str
    camera_role: str
    device: dai.Device
    pipeline: dai.Pipeline
    rgb_queue: dai.MessageQueue
    processing_rgb_queue: dai.MessageQueue
    depth_queue: dai.MessageQueue
    intrinsics: CameraIntrinsics
    tracker: PersonTracker
    training_capture_control_queue: dai.MessageQueue | None = None
    training_capture_frame_queue: dai.MessageQueue | None = None
    depth_states: dict[int, DepthEntranceState] = field(default_factory=dict)
    telemetry_queue: dai.MessageQueue | None = None
    visit_plane_states: dict[int, VisitPlaneState] = field(default_factory=dict)
    recent_raw_rgb_messages: deque[Any] = field(default_factory=deque)
    recent_processing_rgb_messages: deque[Any] = field(default_factory=deque)
    recent_rgb_track_snapshots: deque[LiveRgbTrackSnapshot] = field(default_factory=deque)
    recent_plane_evidence_frames: deque[PlaneEvidenceFrame] = field(default_factory=deque)
    recent_interaction_depth_frames: deque[LiveInteractionDepthFrame] = field(
        default_factory=deque
    )
    plane: object | None = None
    plane_enter_direction: str | None = None
    cached_rgb_raw: np.ndarray | None = None
    cached_rgb_overlay: np.ndarray | None = None
    cached_observer_snapshot: ObserverCameraSnapshot | None = None
    cached_shelf_snapshot: ShelfCameraSnapshot | None = None
    cached_depth_overlay: np.ndarray | None = None
    last_raw_rgb_sequence: int | None = None
    last_rgb_evidence_sequence: int | None = None
    last_processed_rgb_sequence: int | None = None
    last_raw_rgb_host_synced_seconds: float | None = None
    last_rgb_host_synced_seconds: float | None = None
    last_depth_sync_warning_seconds: float | None = None
    last_shelf_push_depth_sequence: int | None = None
    shelf_anchor_manager: ShelfAnchorManager | None = None
    pose_observations_by_track: dict[int, PoseObservation] = field(default_factory=dict)
    shelf_regions: dict[int, ShelfRegion] = field(default_factory=dict)


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        return None


@dataclass(frozen=True)
class ShopVisitBindingResult:
    status: str
    customer_id: str | None = None
    reason: str | None = None


class ShopApiClient:
    def __init__(
        self,
        *,
        base_url: str | None,
        api_key: str | None,
        shop_id: int | None,
        max_age_seconds: int,
        timeout_seconds: float,
    ) -> None:
        self.enabled = bool(base_url)
        self.base_url = "" if base_url is None else base_url.rstrip("/")
        self.api_key = api_key
        self.shop_id = shop_id
        self.max_age_seconds = max_age_seconds
        self.timeout_seconds = timeout_seconds
        self.opener = urllib.request.build_opener(NoRedirectHandler)
        self._request_lock = threading.Lock()
        self.bound_visit_ids: set[int] = set()
        self.left_visit_ids: set[int] = set()

        if self.enabled and not self.api_key:
            raise ValueError("--shop-api-key is required when --shop-api-base-url is set.")
        if self.enabled and self.shop_id is None:
            raise ValueError("--shop-id is required when --shop-api-base-url is set.")

    def bind_visit(self, visit_id: int | None) -> ShopVisitBindingResult:
        if not self.enabled:
            return ShopVisitBindingResult(status="skipped", reason="shop_api_disabled")
        if visit_id is None:
            return ShopVisitBindingResult(status="skipped", reason="missing_visit_id")
        if visit_id in self.bound_visit_ids:
            return ShopVisitBindingResult(status="skipped", reason="visit_already_bound")
        latest = self._post(
            "/shop-api/shopping-customer/latest-without-visit-id",
            {
                "shopId": self.shop_id,
                "maxAgeSeconds": self.max_age_seconds,
            },
            not_found_ok=True,
        )
        if latest is None:
            print(
                f"SHOP_API_BIND_SKIPPED visit_id={visit_id} "
                f"reason=no_recent_unbound_customer max_age_seconds={self.max_age_seconds}"
            )
            return ShopVisitBindingResult(
                status="skipped",
                reason="no_recent_unbound_customer",
            )

        customer_id = latest.get("customerId")
        if not customer_id:
            print(f"SHOP_API_BIND_FAILED visit_id={visit_id} reason=missing_customer_id")
            return ShopVisitBindingResult(status="failed", reason="missing_customer_id")

        self._post(
            "/shop-api/shopping-customer/set-visit-id",
            {
                "shopId": self.shop_id,
                "customerId": customer_id,
                "visitId": visit_id,
            },
        )
        self.bound_visit_ids.add(visit_id)
        print(f"SHOP_API_VISIT_BOUND visit_id={visit_id} customer_id={customer_id}")
        return ShopVisitBindingResult(status="bound", customer_id=str(customer_id))

    def mark_left(self, visit_id: int | None) -> dict[str, Any] | None:
        if not self.enabled or visit_id is None or visit_id in self.left_visit_ids:
            return None
        response = self._post(
            "/shop-api/shopping-customer/mark-left",
            {
                "shopId": self.shop_id,
                "visitId": visit_id,
            },
        )
        self.left_visit_ids.add(visit_id)
        result = {} if response is None else response
        print(
            f"SHOP_API_VISIT_LEFT visit_id={visit_id} "
            f"customer_id={result.get('customerId')} "
            f"shop_left_at={result.get('shopLeftAt')}"
        )
        return result

    def update_shelf_position(self, payload: dict[str, object]) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        return self._request(
            "PUT",
            "/shop-api/shopping-customer/shelf-position",
            payload,
        )

    def get_shelf_position(self, visit_id: int) -> dict[str, Any] | None:
        if not self.enabled or self.shop_id is None:
            return None
        query = urllib.parse.urlencode(
            {"shopId": self.shop_id, "visitId": visit_id}
        )
        return self._request(
            "GET",
            f"/shop-api/shopping-customer/shelf-position?{query}",
            None,
        )

    def open_shop(self) -> dict[str, Any]:
        if not self.enabled or self.shop_id is None:
            raise RuntimeError("Shop API is not configured for operator shop opening.")
        response = self._post(
            "/shop-api/shopping-customer/open-shop",
            {"shopId": self.shop_id},
        )
        if response is None:
            raise RuntimeError("Shop API returned no open-shop response.")
        print(
            f"SHOP_API_TEST_SHOP_OPENED shop_id={self.shop_id} "
            f"customer_id={response.get('customerId')}"
        )
        return response

    def _post(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        not_found_ok: bool = False,
    ) -> dict[str, Any] | None:
        return self._request("POST", path, payload, not_found_ok=not_found_ok)

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, object] | None,
        *,
        not_found_ok: bool = False,
    ) -> dict[str, Any] | None:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        url = self.base_url + path
        request = urllib.request.Request(
            url,
            data=body,
            method=method,
            headers={
                "Content-Type": "application/json",
                "X-Api-Key": str(self.api_key),
            },
        )
        try:
            with self._request_lock:
                with self.opener.open(request, timeout=self.timeout_seconds) as response:
                    response_body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            if 300 <= exc.code < 400:
                location = exc.headers.get("Location", "")
                raise RuntimeError(
                    f"Shop API {method} {url} was redirected to {location}. "
                    "Use the final non-redirecting --shop-api-base-url."
                ) from exc
            if not_found_ok and exc.code == 404:
                return None
            error_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Shop API {method} {url} failed: {exc.code} {error_body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Shop API {method} {url} failed: {exc}") from exc

        if not response_body:
            return {}
        return json.loads(response_body)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Live synchronized RGBD processing for multiple OAK cameras."
    )
    parser.add_argument("--collection-mode", action="store_true",
                        help="Capture-only mode: 720p preview and 4K stills; all recognition and shop events paused.")
    parser.add_argument(
        "--device-id",
        type=str,
        nargs="+",
        default=None,
        help="One or more OAK device ids/MXIDs to process together.",
    )
    parser.add_argument("--list-devices", action="store_true", help="List available OAK devices and exit.")
    parser.add_argument(
        "--fps", type=int, default=DEFAULT_LIVE_CAMERA_FPS, help="Camera output FPS. Default: 30."
    )
    parser.add_argument(
        "--frame-width",
        type=int,
        default=DEFAULT_LIVE_FRAME_WIDTH,
        help="RGB camera and raw MJPEG stream width. Default: 1920.",
    )
    parser.add_argument(
        "--frame-height",
        type=int,
        default=DEFAULT_LIVE_FRAME_HEIGHT,
        help="RGB camera and raw MJPEG stream height. Default: 1080.",
    )
    parser.add_argument(
        "--processing-width",
        type=int,
        default=DEFAULT_LIVE_PROCESSING_WIDTH,
        help="Width used for detection, tracking, and aligned depth. Default: 1280.",
    )
    parser.add_argument(
        "--processing-height",
        type=int,
        default=DEFAULT_LIVE_PROCESSING_HEIGHT,
        help="Height used for detection, tracking, and aligned depth. Default: 720.",
    )
    parser.add_argument(
        "--depth-median-filter",
        choices=("off", "3x3", "5x5", "7x7"),
        default="7x7",
        help=(
            "StereoDepth on-device median filter kernel. Default: 7x7. "
            "Use off to disable spatial smoothing."
        ),
    )
    parser.add_argument(
        "--max-rgb-depth-delta-ms",
        type=float,
        default=DEFAULT_MAX_RGB_DEPTH_DELTA_MS,
        help=(
            "Reject RGB/depth pairs farther apart than this before running depth or visit logic. "
            "Default: 250 ms."
        ),
    )
    parser.add_argument(
        "--processing-buffer-seconds",
        type=float,
        default=6.0,
        help=(
            "Seconds of low-resolution track/evidence snapshots retained while waiting for delayed aligned depth. "
            "Default: 6."
        ),
    )
    parser.add_argument("--columns", type=int, default=2, help="Columns for tiled live view.")
    parser.add_argument(
        "--show-annotated-preview",
        action="store_true",
        default=True,
        help="Show the delayed synchronized processing overlay in the GUI. This is the default.",
    )
    parser.add_argument(
        "--show-raw-preview",
        action="store_false",
        dest="show_annotated_preview",
        help="Show current raw RGB in the GUI instead of the delayed annotated overlay.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without OpenCV windows. Use this for systemd/background service mode.",
    )
    parser.add_argument("--stream-host", default="0.0.0.0", help="MJPEG streaming API bind address.")
    parser.add_argument("--stream-port", type=int, default=8002, help="MJPEG streaming API port.")
    parser.add_argument("--stream-jpeg-quality", type=int, default=70, help="MJPEG quality from 1 to 100.")
    parser.add_argument(
        "--stream-annotated",
        action="store_true",
        help="Stream the annotated tracking view instead of raw RGB frames.",
    )
    parser.add_argument(
        "--stream-camera-timeout-seconds",
        type=float,
        default=3.0,
        help="Seconds without a published frame before a camera is reported offline.",
    )
    parser.add_argument(
        "--disable-streaming",
        action="store_true",
        help="Disable the complete streaming, world-state, and operator HTTP API.",
    )
    parser.add_argument(
        "--disable-mjpeg-streaming",
        action="store_true",
        help=(
            "Disable camera MJPEG endpoints and JPEG encoding while keeping the "
            "world-state and operator HTTP APIs available."
        ),
    )
    parser.add_argument(
        "--enable-operator-console",
        action="store_true",
        help=(
            "Enable the mobile operator test console and test-run API. "
            "Requires --operator-api-token."
        ),
    )
    parser.add_argument(
        "--operator-runs-root",
        type=Path,
        default=Path("test-runs"),
        help="Directory for exported operator test runs. Default: test-runs.",
    )
    parser.add_argument(
        "--operator-api-token",
        help=(
            "Bearer token for the operator console and test-run API. "
            "Used only with --enable-operator-console."
        ),
    )
    parser.add_argument(
        "--enable-person-photo-api",
        action="store_true",
        help=(
            "Enable authenticated, person photo routes on "
            "the streaming HTTP server. Requires --person-photo-api-token."
        ),
    )
    parser.add_argument(
        "--person-photo-api-token",
        help="Dedicated bearer token for the person-photo API.",
    )
    parser.add_argument(
        "--person-photo-directory", type=Path, default=Path("state/person-photos"),
        help="Directory retaining captured person JPEGs for troubleshooting (no automatic cleanup).",
    )
    parser.add_argument(
        "--product-training-captures-dir",
        type=Path,
        default=DEFAULT_PRODUCT_TRAINING_CAPTURES_DIR,
        help=(
            "Directory for operator-triggered raw 4K product training images. "
            "Default: /var/lib/person-recognition/product-training-captures."
        ),
    )
    parser.add_argument(
        "--product-training-capture-jpeg-quality",
        type=int,
        default=95,
        help="JPEG quality for 4K product training captures. Default: 95.",
    )
    parser.add_argument(
        "--product-training-capture-timeout-seconds",
        type=float,
        default=5.0,
        help="Timeout for an operator-triggered 4K capture. Default: 5 seconds.",
    )
    parser.add_argument(
        "--capture-plane-crossing-evidence",
        action="store_true",
        help=(
            "Save an annotated, bounded RGB contact sheet and JSON metadata for "
            "each plane crossing while an operator test run is active."
        ),
    )
    parser.add_argument(
        "--plane-crossing-evidence-frame-count",
        type=int,
        default=5,
        help="Frames included in each plane-crossing contact sheet. Default: 5.",
    )
    parser.add_argument(
        "--plane-crossing-evidence-jpeg-quality",
        type=int,
        default=85,
        help="JPEG quality for plane-crossing evidence. Default: 85.",
    )
    parser.add_argument(
        "--hide-depth-window",
        action="store_true",
        default=True,
        help="Show only the synchronized RGB window. This is the default.",
    )
    parser.add_argument(
        "--show-depth-window",
        action="store_false",
        dest="hide_depth_window",
        help="Show the synchronized tiled depth window for debugging.",
    )
    parser.add_argument("--max-window-width", type=int, default=1600, help="Maximum RGB/depth window width.")
    parser.add_argument("--max-window-height", type=int, default=900, help="Maximum RGB/depth window height.")
    parser.add_argument(
        "--log-performance",
        action="store_true",
        help="Log aggregated live-pipeline stage timings for performance analysis.",
    )
    parser.add_argument(
        "--performance-log-interval-seconds",
        type=float,
        default=5.0,
        help="Aggregation window for --log-performance. Default: 5 seconds.",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Optional live artifact output directory.")
    parser.add_argument(
        "--state-db",
        type=Path,
        default=DEFAULT_SHOP_STATE_DB,
        help="SQLite database for operational live visit state. Default: state/shop_state.sqlite.",
    )
    parser.add_argument(
        "--enable-shelf-watching",
        action="store_true",
        help=(
            "Measure each visit against saved shelf anchors and publish its "
            "nearest shelf position."
        ),
    )
    parser.add_argument(
        "--shelf-config",
        type=Path,
        default=DEFAULT_SHELF_CONFIG_PATH,
        help="Shelf catalog and proximity thresholds. Default: config/shelves.json.",
    )
    parser.add_argument(
        "--shelf-calibrations-root",
        type=Path,
        default=DEFAULT_SHELF_CALIBRATIONS_DIR,
        help="Directory containing per-camera shelf anchor calibrations.",
    )
    parser.add_argument(
        "--log-shelf-distance",
        action="store_true",
        help="Log detailed shelf person-distance diagnostics.",
    )
    parser.add_argument(
        "--enable-product-recognition",
        action="store_true",
        help="Recognize products near active person tracks using expanded raw RGB crops.",
    )
    parser.add_argument(
        "--product-model",
        type=Path,
        default=DEFAULT_PRODUCT_MODEL,
        help="Custom product YOLO ONNX model. Default: ../models/best.onnx.",
    )
    parser.add_argument(
        "--product-full-frame",
        action="store_true",
        help=(
            "Debug product recognition on each complete raw camera frame instead "
            "of person crops. Results are camera evidence, not held-product claims."
        ),
    )
    parser.add_argument(
        "--product-score-threshold",
        type=float,
        default=DEFAULT_PRODUCT_SCORE_THRESHOLD,
        help="Minimum product detection confidence. Default: 0.55.",
    )
    parser.add_argument("--product-nms-threshold", type=float, default=0.45)
    parser.add_argument(
        "--product-scan-interval-seconds",
        type=float,
        default=1.0,
        help="Minimum interval between product scans for one camera track.",
    )
    parser.add_argument(
        "--product-crop-margin",
        type=float,
        default=0.30,
        help="Expansion around the raw-frame person rectangle. Default: 0.30.",
    )
    parser.add_argument(
        "--product-association-margin",
        type=float,
        default=0.10,
        help="Allowed product-center margin outside the person rectangle.",
    )
    parser.add_argument(
        "--product-result-max-age-seconds",
        type=float,
        default=3.0,
        help="Age after which a product result is reported stale.",
    )
    parser.add_argument(
        "--log-product-recognition",
        action="store_true",
        help="Log product inference timing and recognized candidates.",
    )
    parser.add_argument(
        "--enable-pose-estimation",
        action="store_true",
        help="Run optional YOLO pose inference on visible person crops.",
    )
    parser.add_argument(
        "--pose-model",
        type=Path,
        default=DEFAULT_POSE_MODEL,
        help="YOLO pose ONNX model. Default: ../models/yolo26n-pose.onnx.",
    )
    parser.add_argument(
        "--pose-score-threshold",
        type=float,
        default=DEFAULT_POSE_SCORE_THRESHOLD,
    )
    parser.add_argument(
        "--pose-keypoint-threshold",
        type=float,
        default=DEFAULT_POSE_KEYPOINT_THRESHOLD,
    )
    parser.add_argument("--pose-nms-threshold", type=float, default=0.45)
    parser.add_argument(
        "--pose-scan-interval-seconds",
        type=float,
        default=0.2,
        help="Minimum pose interval per camera track. Default: 0.2 seconds.",
    )
    parser.add_argument("--pose-crop-margin", type=float, default=0.05)
    parser.add_argument(
        "--pose-result-max-age-seconds",
        type=float,
        default=1.0,
        help="Maximum age for pose API/overlay evidence. Default: 1 second.",
    )
    parser.add_argument("--log-pose", action="store_true")
    parser.add_argument(
        "--enable-product-interactions",
        action="store_true",
        help=(
            "Generate diagnostic PRODUCT_PICKED/PRODUCT_RETURNED candidates from "
            "pose, product, and calibrated shelf-region evidence."
        ),
    )
    parser.add_argument(
        "--log-product-interactions",
        action="store_true",
        help="Log diagnostic product interaction candidate events.",
    )
    parser.add_argument("--detector-backend", choices=DETECTOR_BACKEND_CHOICES, default=DEFAULT_PERSON_DETECTOR_BACKEND)
    parser.add_argument("--model", type=Path, default=DEFAULT_PERSON_DETECTOR_MODEL)
    parser.add_argument("--input-width", type=int, default=DEFAULT_DETECTION_INPUT_WIDTH)
    parser.add_argument("--input-height", type=int, default=DEFAULT_DETECTION_INPUT_HEIGHT)
    parser.add_argument("--score-threshold", type=float, default=DEFAULT_DETECTION_SCORE_THRESHOLD)
    parser.add_argument("--nms-threshold", type=float, default=DEFAULT_DETECTION_NMS_THRESHOLD)
    parser.add_argument("--yolo-person-class-id", type=int, default=0)
    parser.add_argument("--tracker-backend", choices=["iou"], default=DEFAULT_PERSON_TRACKER_BACKEND)
    parser.add_argument("--iou-threshold", type=float, default=DEFAULT_TRACKING_IOU_THRESHOLD)
    parser.add_argument("--max-missed", type=int, default=DEFAULT_TRACKING_MAX_MISSED)
    parser.add_argument(
        "--plane-json",
        type=Path,
        default=None,
        help="Optional explicit plane-fit JSON to use for every entrance-capable stream.",
    )
    parser.add_argument("--depth-trigger-mode", choices=["threshold", "plane"], default="plane")
    parser.add_argument("--depth-threshold-mm", type=int, default=2000)
    parser.add_argument("--depth-hysteresis-mm", type=int, default=250)
    parser.add_argument("--plane-point-x-mm", type=float, default=0.0)
    parser.add_argument("--plane-point-y-mm", type=float, default=0.0)
    parser.add_argument("--plane-point-z-mm", type=float, default=2000.0)
    parser.add_argument("--plane-normal-x", type=float, default=0.0)
    parser.add_argument("--plane-normal-y", type=float, default=0.0)
    parser.add_argument("--plane-normal-z", type=float, default=1.0)
    parser.add_argument(
        "--plane-enter-direction",
        choices=["positive_to_negative", "negative_to_positive"],
        default="positive_to_negative",
    )
    parser.add_argument("--plane-hysteresis-mm", type=float, default=150.0)
    parser.add_argument("--depth-min-valid-pixels", type=int, default=25)
    parser.add_argument("--depth-roi-width-fraction", type=float, default=0.30)
    parser.add_argument("--depth-roi-height-fraction", type=float, default=0.22)
    parser.add_argument("--shop-api-base-url", type=str, default=None, help="Optional shop API base URL.")
    parser.add_argument("--shop-api-key", type=str, default=None, help="Shop API X-Api-Key value.")
    parser.add_argument("--shop-id", type=int, default=None, help="Shop id for shop API visit binding.")
    parser.add_argument("--shop-api-max-age-seconds", type=int, default=30)
    parser.add_argument("--shop-api-timeout-seconds", type=float, default=2.0)
    parser.add_argument("--shop-api-shelf-stability-seconds", type=float, default=0.75)
    parser.add_argument("--shop-api-shelf-stale-seconds", type=float, default=2.0)
    parser.add_argument("--shop-api-shelf-heartbeat-seconds", type=float, default=15.0)
    parser.add_argument(
        "--log-plane-trace",
        action="store_true",
        help=(
            "Log per-frame plane signed distance for each entrance-capable camera track. "
            "Useful for debugging missed entry/leave crossings and track splits."
        ),
    )
    add_plane_track_split_recovery_args(parser)
    add_face_identity_args(parser)
    add_body_evidence_args(parser)
    add_visit_identity_args(parser)
    add_visit_registry_args(parser)
    return parser


def validate_operator_console_args(args: argparse.Namespace) -> None:
    if args.enable_operator_console and not args.operator_api_token:
        raise ValueError(
            "--operator-api-token is required with --enable-operator-console."
        )
    if args.operator_api_token and not args.enable_operator_console:
        raise ValueError(
            "--operator-api-token requires --enable-operator-console."
        )
    if args.enable_operator_console and args.disable_streaming:
        raise ValueError(
            "--enable-operator-console cannot be used with --disable-streaming."
        )
    if args.capture_plane_crossing_evidence and not args.enable_operator_console:
        raise ValueError(
            "--capture-plane-crossing-evidence requires --enable-operator-console."
        )


def validate_person_photo_args(args: argparse.Namespace) -> None:
    if args.enable_person_photo_api and not args.person_photo_api_token:
        raise ValueError(
            "--person-photo-api-token is required with --enable-person-photo-api."
        )
    if args.person_photo_api_token and not args.enable_person_photo_api:
        raise ValueError(
            "--person-photo-api-token requires --enable-person-photo-api."
        )
    if args.enable_person_photo_api and args.disable_streaming:
        raise ValueError(
            "--enable-person-photo-api cannot be used with --disable-streaming."
        )


def validate_product_interaction_args(args: argparse.Namespace) -> None:
    if not args.enable_product_interactions:
        if args.log_product_interactions:
            raise ValueError(
                "--log-product-interactions requires --enable-product-interactions."
            )
        return
    required = {
        "--enable-product-recognition": args.enable_product_recognition,
        "--enable-pose-estimation": args.enable_pose_estimation,
        "--enable-shelf-watching": args.enable_shelf_watching,
    }
    missing = [name for name, enabled in required.items() if not enabled]
    if missing:
        raise ValueError(
            "--enable-product-interactions requires " + ", ".join(missing) + "."
        )
    if args.product_full_frame:
        raise ValueError(
            "--enable-product-interactions cannot be combined with --product-full-frame."
        )
    raw_aspect = args.frame_width / args.frame_height
    processing_aspect = args.processing_width / args.processing_height
    if not math.isclose(raw_aspect, processing_aspect, rel_tol=0.0, abs_tol=1e-3):
        raise ValueError(
            "--enable-product-interactions requires raw and processing RGB "
            "resolutions with the same aspect ratio."
        )


def resolve_camera_roles(args: argparse.Namespace) -> list[str]:
    if args.camera_role is None or len(args.camera_role) == 0:
        return [CAMERA_ROLE_ENTRANCE for _device_id in args.device_id]
    if len(args.camera_role) != len(args.device_id):
        raise ValueError("--camera-role must be omitted or provide exactly one role per --device-id.")
    return list(args.camera_role)


def resolve_live_device(device_id: str) -> dai.Device:
    last_error: Exception | None = None
    for attempt in range(1, CAMERA_CONNECT_ATTEMPTS + 1):
        device: dai.Device | None = None
        try:
            # Enumeration is intentionally repeated because OAK devices can be
            # temporarily absent while another camera starts or USB resets.
            available = list_available_devices()
            matching = [
                info for info in available if device_identifier(info) == device_id
            ]
            if not matching:
                available_ids = (
                    ", ".join(camera_log_fields(device_identifier(info)) for info in available)
                    or "none"
                )
                raise RuntimeError(
                    f"Requested camera {camera_log_fields(device_id)} not found. "
                    f"Available device ids: {available_ids}"
                )
            device = dai.Device(device_id)
            configure_live_device(device)
            if attempt > 1:
                print(
                    f"CAMERA_CONNECT_RECOVERED {camera_log_fields(device_id)} "
                    f"attempt={attempt}/{CAMERA_CONNECT_ATTEMPTS}"
                )
            return device
        except Exception as exc:
            last_error = exc
            if device is not None:
                try:
                    device.close()
                except Exception:
                    pass
            if attempt >= CAMERA_CONNECT_ATTEMPTS:
                break
            print(
                f"CAMERA_CONNECT_RETRY {camera_log_fields(device_id)} "
                f"attempt={attempt}/{CAMERA_CONNECT_ATTEMPTS} "
                f"retry_in_seconds={CAMERA_CONNECT_RETRY_DELAY_SECONDS:.1f} "
                f"error={exc}"
            )
            time.sleep(CAMERA_CONNECT_RETRY_DELAY_SECONDS)

    raise RuntimeError(
        f"Failed to connect to camera {camera_log_fields(device_id)} after "
        f"{CAMERA_CONNECT_ATTEMPTS} attempts. Last error: {last_error}"
    ) from last_error


def drain_latest_message(queue: dai.MessageQueue) -> Any | None:
    latest_message = queue.tryGet()
    if latest_message is None:
        return None

    next_message = queue.tryGet()
    while next_message is not None:
        latest_message = next_message
        next_message = queue.tryGet()
    return latest_message


def create_live_stream_state(
    *,
    device_id: str,
    camera_role: str,
    args: argparse.Namespace,
    stack: ExitStack,
    shelf_config: ShelfWatchingConfig | None = None,
) -> LiveSyncedStreamState:
    device = resolve_live_device(device_id)
    calibration = device.readCalibration()
    intrinsics = intrinsics_from_matrix(
        calibration.getCameraIntrinsics(
            dai.CameraBoardSocket.CAM_A,
            (args.processing_width, args.processing_height),
        )
    )

    pipeline = stack.enter_context(dai.Pipeline(device))
    cam_rgb = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    rgb_output = cam_rgb.requestOutput(
        size=(args.frame_width, args.frame_height),
        type=dai.ImgFrame.Type.BGR888p,
        fps=args.fps,
    )
    processing_rgb_output = cam_rgb.requestOutput(
        size=(args.processing_width, args.processing_height),
        type=dai.ImgFrame.Type.BGR888p,
        fps=args.fps,
    )
    training_capture_control_queue: dai.MessageQueue | None = None
    training_capture_frame_queue: dai.MessageQueue | None = None
    if args.enable_operator_console:
        training_rgb_output = cam_rgb.requestFullResolutionOutput(
            type=dai.ImgFrame.Type.NV12,
        )
        training_capture_control_queue = cam_rgb.inputControl.createInputQueue()
        training_capture_frame_queue = training_rgb_output.createOutputQueue(
            maxSize=1,
            blocking=False,
        )

    mono_left = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    mono_right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
    stereo = pipeline.create(dai.node.StereoDepth)
    stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.DEFAULT)
    median_filter = {
        "off": dai.MedianFilter.MEDIAN_OFF,
        "3x3": dai.MedianFilter.KERNEL_3x3,
        "5x5": dai.MedianFilter.KERNEL_5x5,
        "7x7": dai.MedianFilter.KERNEL_7x7,
    }[args.depth_median_filter]
    stereo.initialConfig.setMedianFilter(median_filter)
    stereo.setLeftRightCheck(True)
    stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
    stereo.setOutputSize(args.processing_width, args.processing_height)
    mono_left.requestFullResolutionOutput(fps=args.fps).link(stereo.left)
    mono_right.requestFullResolutionOutput(fps=args.fps).link(stereo.right)

    processing_buffer_frames = max(8, int(math.ceil(args.fps * args.processing_buffer_seconds)))
    rgb_queue = rgb_output.createOutputQueue(maxSize=8, blocking=False)
    processing_rgb_queue = processing_rgb_output.createOutputQueue(
        maxSize=8,
        blocking=False,
    )
    depth_queue = stereo.depth.createOutputQueue(
        maxSize=processing_buffer_frames,
        blocking=False,
    )
    tracker = build_person_tracker(args)
    telemetry_queue = None
    if not args.disable_streaming:
        system_logger = pipeline.create(dai.node.SystemLogger)
        system_logger.setRate(0.5)
        telemetry_queue = system_logger.out.createOutputQueue(maxSize=1, blocking=False)
    state = LiveSyncedStreamState(
        device_id=device_id,
        camera_role=camera_role,
        device=device,
        pipeline=pipeline,
        rgb_queue=rgb_queue,
        processing_rgb_queue=processing_rgb_queue,
        depth_queue=depth_queue,
        intrinsics=intrinsics,
        tracker=tracker,
        telemetry_queue=telemetry_queue,
        training_capture_control_queue=training_capture_control_queue,
        training_capture_frame_queue=training_capture_frame_queue,
        recent_raw_rgb_messages=deque(maxlen=8),
        recent_processing_rgb_messages=deque(maxlen=8),
        recent_rgb_track_snapshots=deque(maxlen=processing_buffer_frames),
        recent_plane_evidence_frames=deque(
            maxlen=max(8, args.plane_crossing_evidence_frame_count * 3)
        ),
        recent_interaction_depth_frames=deque(maxlen=12),
    )
    if shelf_config is not None and is_observer_enabled(camera_role):
        shelf_anchor_manager = load_saved_shelf_anchor_manager(
            device_id=device_id,
            config=shelf_config,
            calibration_root=args.shelf_calibrations_root,
        )
        if shelf_anchor_manager is not None:
            state.shelf_anchor_manager = shelf_anchor_manager
            print(
                f"Configured shelf watching {camera_log_fields(device_id)} "
                f"catalog_shelves={len(shelf_anchor_manager.shelves)} "
                f"anchors={len(shelf_anchor_manager.anchors)} mode=saved_anchors"
            )
        else:
            calibration_path = (
                args.shelf_calibrations_root
                / f"shelf_anchors_{device_id}.json"
            )
            print(
                f"Skipping shelf watching {camera_log_fields(device_id)} "
                f"reason=no_saved_anchors calibration={calibration_path}"
            )
    if args.enable_product_interactions and is_observer_enabled(camera_role):
        regions_path = shelf_regions_path(args.shelf_calibrations_root, device_id)
        if regions_path.exists():
            regions = load_camera_shelf_regions(regions_path)
            if regions.device_id != device_id:
                raise ValueError(
                    f"Shelf-region deviceId {regions.device_id!r} does not match "
                    f"camera {device_id!r}."
                )
            if not regions.has_3d_calibration:
                raise ValueError(
                    f"Shelf calibration {regions_path} uses schemaVersion "
                    f"{regions.schema_version}; product interactions require "
                    f"schemaVersion {SHELF_REGION_SCHEMA_VERSION} with 3D depth models."
                )
            expected_calibration_id = depth_calibration_identity(
                device_id,
                width=args.processing_width,
                height=args.processing_height,
                intrinsics=(intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy),
            )
            for region in regions.regions:
                model = region.depth_model
                if model is None:
                    raise ValueError(f"Shelf {region.shelf_id} has no 3D depth model.")
                if (
                    model.aligned_depth_width != args.processing_width
                    or model.aligned_depth_height != args.processing_height
                ):
                    raise ValueError(
                        f"Shelf {region.shelf_id} depth model is "
                        f"{model.aligned_depth_width}x{model.aligned_depth_height}; "
                        f"runtime depth is {args.processing_width}x{args.processing_height}."
                    )
                if model.camera_calibration_id != expected_calibration_id:
                    raise ValueError(
                        f"Shelf {region.shelf_id} calibration identity does not match "
                        f"the current camera/alignment configuration. Recalibrate {camera_log_fields(device_id)}."
                    )
            state.shelf_regions = regions.by_shelf_id()
            print(
                f"Loaded shelf regions {camera_log_fields(device_id)} "
                f"regions={len(state.shelf_regions)} calibration={regions_path}"
            )
        else:
            print(
                f"Skipping product interactions {camera_log_fields(device_id)} "
                f"reason=no_shelf_regions calibration={regions_path}"
            )

    if args.depth_trigger_mode == "plane" and is_entrance_enabled(camera_role):
        args_for_stream = argparse.Namespace(**vars(args))
        args_for_stream.plane_json = resolve_plane_json_path(
            plane_json=args.plane_json,
            device_id=device_id,
            calibrations_root=DEFAULT_PLANE_CALIBRATIONS_DIR,
            recording_dir=None,
        )
        if args_for_stream.plane_json is None:
            raise FileNotFoundError(
                "Plane mode requested, but no plane JSON was provided and "
                f"no calibration was found for {camera_log_fields(device_id)}."
            )
        state.plane = plane_from_args(args_for_stream)
        state.plane_enter_direction = plane_enter_direction_from_args(args_for_stream)
        print(f"Loaded plane for {camera_log_fields(device_id)} from {args_for_stream.plane_json}")
    elif args.depth_trigger_mode == "plane":
        print(f"Skipping plane load for observer-only {camera_log_fields(device_id)}.")

    pipeline.start()
    print(
        f"Started live RGBD stream {camera_log_fields(device_id)} role={camera_role} "
        f"{format_usb_connection(device)}"
    )
    return state


def load_saved_shelf_anchor_manager(
    *,
    device_id: str,
    config: ShelfWatchingConfig,
    calibration_root: Path,
) -> ShelfAnchorManager | None:
    manager = ShelfAnchorManager(
        device_id=device_id,
        config=config,
        calibration_root=calibration_root,
        auto_save=False,
    )
    return manager if manager.anchors else None


def write_live_config(
    *,
    artifact_writer: ReplayArtifactWriter,
    args: argparse.Namespace,
    camera_roles: list[str],
) -> None:
    if artifact_writer.output_dir is None:
        return
    payload = {
        "type": "live_synced_rgbd_streams_config",
        "device_ids": list(args.device_id),
        "camera_roles": camera_roles,
        "width": args.frame_width,
        "height": args.frame_height,
        "processing_width": args.processing_width,
        "processing_height": args.processing_height,
        "fps": args.fps,
        "args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
            if key not in {"shop_api_key", "operator_api_token", "person_photo_api_token"}
        },
    }
    (artifact_writer.output_dir / "live_config.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def operator_runtime_configuration(
    *,
    args: argparse.Namespace,
    camera_roles: list[str],
) -> dict[str, object]:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            check=True,
            text=True,
            timeout=2.0,
        )
        git_commit = result.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        git_commit = None
    return {
        "gitCommit": git_commit,
        "deviceIds": list(args.device_id),
        "cameraRoles": list(camera_roles),
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
            if key not in {"shop_api_key", "operator_api_token", "person_photo_api_token"}
        },
    }


def drain_messages_into_buffer(
    queue: dai.MessageQueue, messages: deque[Any],
    on_received: Callable[[Any], None] | None = None,
) -> int:
    drained = 0
    message = queue.tryGet()
    while message is not None:
        if on_received is not None:
            on_received(message)
        messages.append(message)
        drained += 1
        message = queue.tryGet()
    return drained


def pop_latest_matching_rgb_pair(
    raw_messages: deque[Any],
    processing_messages: deque[Any],
) -> tuple[Any, Any] | None:
    if not raw_messages or not processing_messages:
        return None

    processing_indices_by_sequence = {
        int(message.getSequenceNum()): index
        for index, message in enumerate(processing_messages)
    }
    matching_pairs = [
        (raw_index, processing_indices_by_sequence[int(raw_message.getSequenceNum())])
        for raw_index, raw_message in enumerate(raw_messages)
        if int(raw_message.getSequenceNum()) in processing_indices_by_sequence
    ]
    if not matching_pairs:
        return None

    raw_index, processing_index = max(
        matching_pairs,
        key=lambda pair: float(raw_messages[pair[0]].getTimestamp().total_seconds()),
    )
    for _index in range(raw_index):
        raw_messages.popleft()
    raw_message = raw_messages.popleft()
    for _index in range(processing_index):
        processing_messages.popleft()
    processing_message = processing_messages.popleft()
    return raw_message, processing_message


def pop_matching_rgb_track_snapshot(
    snapshots: deque[LiveRgbTrackSnapshot],
    *,
    depth_sequence_num: int,
    depth_host_synced_seconds: float,
    max_delta_ms: float,
) -> tuple[LiveRgbTrackSnapshot | None, float | None]:
    if not snapshots:
        return None, None

    exact_index = next(
        (
            index
            for index, snapshot in enumerate(snapshots)
            if snapshot.sequence_num == depth_sequence_num
        ),
        None,
    )
    selected_index = exact_index
    if exact_index is not None:
        exact_delta_ms = (
            depth_host_synced_seconds - snapshots[exact_index].host_synced_seconds
        ) * 1000.0
        if abs(exact_delta_ms) > max_delta_ms:
            selected_index = None
    if selected_index is None:
        selected_index = min(
            range(len(snapshots)),
            key=lambda index: abs(
                snapshots[index].host_synced_seconds - depth_host_synced_seconds
            ),
        )

    selected_snapshot = snapshots[selected_index]
    delta_ms = (
        depth_host_synced_seconds - selected_snapshot.host_synced_seconds
    ) * 1000.0
    if abs(delta_ms) > max_delta_ms:
        return None, delta_ms

    for _index in range(selected_index):
        snapshots.popleft()
    return snapshots.popleft(), delta_ms


def drain_latest_depth_message_for_snapshots(
    queue: dai.MessageQueue,
    snapshots: deque[LiveRgbTrackSnapshot],
    *,
    max_delta_ms: float,
) -> tuple[Any | None, Any | None]:
    latest_message = None
    latest_matching_message = None
    latest_matching_key: tuple[float, float] | None = None
    message = queue.tryGet()
    while message is not None:
        latest_message = message
        if snapshots:
            depth_sequence = int(message.getSequenceNum())
            depth_host_seconds = float(message.getTimestamp().total_seconds())
            exact_snapshot = next(
                (
                    snapshot
                    for snapshot in snapshots
                    if snapshot.sequence_num == depth_sequence
                ),
                None,
            )
            if exact_snapshot is not None:
                exact_delta_ms = (
                    depth_host_seconds - exact_snapshot.host_synced_seconds
                ) * 1000.0
                if abs(exact_delta_ms) > max_delta_ms:
                    exact_snapshot = None
            matched_snapshot = exact_snapshot or min(
                snapshots,
                key=lambda snapshot: abs(
                    snapshot.host_synced_seconds - depth_host_seconds
                ),
            )
            delta_ms = (
                depth_host_seconds - matched_snapshot.host_synced_seconds
            ) * 1000.0
            if abs(delta_ms) <= max_delta_ms:
                candidate_key = (
                    matched_snapshot.host_synced_seconds,
                    -abs(delta_ms),
                )
                if latest_matching_key is None or candidate_key > latest_matching_key:
                    latest_matching_message = message
                    latest_matching_key = candidate_key
        message = queue.tryGet()
    return latest_matching_message, latest_message


def update_cached_depth_overlay(
    *,
    state: LiveSyncedStreamState,
    depth_frame_mm: np.ndarray,
    hide_depth_window: bool,
    performance: LivePerformanceLogger,
) -> None:
    if hide_depth_window:
        state.cached_depth_overlay = None
        return

    depth_colorize_started = performance.start()
    state.cached_depth_overlay = colorize_depth(depth_frame_mm)
    performance.record_duration("depth_colorize", depth_colorize_started)


def rgb_depth_delta_ms(
    depth_packet: LiveDepthPacket,
    rgb_host_synced_seconds: float,
) -> float:
    return (depth_packet.host_synced_seconds - rgb_host_synced_seconds) * 1000.0


def rgb_depth_pair_is_synchronized(
    depth_packet: LiveDepthPacket,
    rgb_host_synced_seconds: float,
    *,
    max_delta_ms: float,
) -> bool:
    return abs(rgb_depth_delta_ms(depth_packet, rgb_host_synced_seconds)) <= max_delta_ms


def process_latest_rgb_pair(
    *,
    camera_index: int,
    state: LiveSyncedStreamState,
    detector: PersonDetector,
    face_matcher: FaceRecognizer | None,
    body_evidence_extractor: BodyEvidenceExtractor,
    product_worker: ProductRecognitionWorker | None,
    pose_worker: PoseEstimationWorker | None,
    visit_registry: VisitRegistry,
    customer_ids_by_visit: dict[int, str],
    stream_server: MjpegStreamServer | None,
    args: argparse.Namespace,
    performance: LivePerformanceLogger,
) -> bool:
    rgb_poll_started = performance.start()
    raw_drained = drain_messages_into_buffer(
        state.rgb_queue,
        state.recent_raw_rgb_messages,
        on_received=(stream_server.camera_stats[camera_index].record_rgb_packet
                     if stream_server is not None else None),
    )
    processing_drained = drain_messages_into_buffer(
        state.processing_rgb_queue,
        state.recent_processing_rgb_messages,
    )
    performance.record_metric("raw_rgb_queue_drained", float(raw_drained))
    performance.record_metric(
        "processing_rgb_queue_drained",
        float(processing_drained),
    )
    matched_pair = pop_latest_matching_rgb_pair(
        state.recent_raw_rgb_messages,
        state.recent_processing_rgb_messages,
    )
    performance.record_duration("rgb_poll", rgb_poll_started)
    if matched_pair is None:
        return False

    raw_rgb_msg, processing_rgb_msg = matched_pair
    raw_rgb_host_synced_seconds = float(raw_rgb_msg.getTimestamp().total_seconds())
    processing_rgb_host_synced_seconds = float(
        processing_rgb_msg.getTimestamp().total_seconds()
    )
    captured_age_reference = time.monotonic()
    performance.record_metric(
        "raw_rgb_capture_age_ms",
        max(0.0, captured_age_reference - raw_rgb_host_synced_seconds) * 1000.0,
    )
    performance.record_metric(
        "processing_rgb_capture_age_ms",
        max(0.0, captured_age_reference - processing_rgb_host_synced_seconds) * 1000.0,
    )
    performance.record_metric(
        "rgb_pair_delta_ms",
        abs(raw_rgb_host_synced_seconds - processing_rgb_host_synced_seconds) * 1000.0,
    )
    rgb_sequence = int(processing_rgb_msg.getSequenceNum())
    if state.last_rgb_evidence_sequence == rgb_sequence:
        return False

    rgb_decode_started = performance.start()
    raw_rgb_frame = raw_rgb_msg.getCvFrame()
    processing_rgb_frame = processing_rgb_msg.getCvFrame()
    performance.record_duration("rgb_decode", rgb_decode_started)
    state.cached_rgb_raw = raw_rgb_frame
    state.last_raw_rgb_sequence = int(raw_rgb_msg.getSequenceNum())
    if state.cached_rgb_overlay is None:
        state.cached_rgb_overlay = raw_rgb_frame

    inference_started = time.monotonic()
    yolo_started = performance.start()
    detections = detector.detect(processing_rgb_frame)
    performance.record_duration("yolo", yolo_started)
    if stream_server is not None:
        stream_server.camera_stats[camera_index].record_inference(
            detections=len(detections),
            inference_ms=(time.monotonic() - inference_started) * 1000,
        )
    tracking_started = performance.start()
    current_processing_tracks = state.tracker.update(detections)
    processing_height, processing_width = processing_rgb_frame.shape[:2]
    processing_tracks = scale_tracks(
        current_processing_tracks,
        source_width=processing_width,
        source_height=processing_height,
        target_width=processing_width,
        target_height=processing_height,
    )
    display_tracks = scale_tracks(
        processing_tracks,
        source_width=processing_width,
        source_height=processing_height,
        target_width=raw_rgb_frame.shape[1],
        target_height=raw_rgb_frame.shape[0],
    )
    performance.record_duration("tracking", tracking_started)

    if pose_worker is not None:
        pose_crop_started = performance.start()
        for track in processing_tracks:
            if track.status not in {"NEW", "TRACKED"}:
                continue
            if not pose_worker.is_due(
                camera_index, track.track_id, processing_rgb_host_synced_seconds
            ):
                continue
            try:
                pose_crop, pose_crop_box = crop_person_for_pose(
                    processing_rgb_frame,
                    (track.x1, track.y1, track.x2, track.y2),
                    margin_fraction=args.pose_crop_margin,
                )
            except ValueError:
                continue
            pose_worker.submit(
                PoseRequest(
                    camera_index=camera_index,
                    device_id=state.device_id,
                    track_id=track.track_id,
                    rgb_sequence_number=rgb_sequence,
                    host_synced_seconds=processing_rgb_host_synced_seconds,
                    submitted_at_unix_milliseconds=time.time_ns() // 1_000_000,
                    source_frame_width=processing_width,
                    source_frame_height=processing_height,
                    crop_box=pose_crop_box,
                    person_box=(track.x1, track.y1, track.x2, track.y2),
                    crop=pose_crop,
                )
            )
        performance.record_duration("pose_crop", pose_crop_started)

    if product_worker is not None:
        product_crop_started = performance.start()
        if args.product_full_frame:
            if product_worker.is_due(
                camera_index,
                None,
                processing_rgb_host_synced_seconds,
            ):
                raw_height, raw_width = raw_rgb_frame.shape[:2]
                product_worker.submit(
                    ProductCropRequest(
                        camera_index=camera_index,
                        device_id=state.device_id,
                        track_id=None,
                        scope="full_frame",
                        rgb_sequence_number=rgb_sequence,
                        host_synced_seconds=processing_rgb_host_synced_seconds,
                        submitted_at_unix_milliseconds=time.time_ns()
                        // 1_000_000,
                        crop_box=(0, 0, raw_width, raw_height),
                        person_box_in_crop=(0, 0, raw_width, raw_height),
                        crop=raw_rgb_frame.copy(),
                    )
                )
        else:
            for track in display_tracks:
                if track.status not in {"NEW", "TRACKED"}:
                    continue
                if not product_worker.is_due(
                    camera_index,
                    track.track_id,
                    processing_rgb_host_synced_seconds,
                ):
                    continue
                try:
                    crop, crop_box, person_box_in_crop = expanded_person_crop(
                        raw_rgb_frame,
                        (track.x1, track.y1, track.x2, track.y2),
                        margin_fraction=args.product_crop_margin,
                    )
                except ValueError:
                    continue
                product_worker.submit(
                    ProductCropRequest(
                        camera_index=camera_index,
                        device_id=state.device_id,
                        track_id=track.track_id,
                        scope="person",
                        rgb_sequence_number=rgb_sequence,
                        host_synced_seconds=processing_rgb_host_synced_seconds,
                        submitted_at_unix_milliseconds=time.time_ns()
                        // 1_000_000,
                        crop_box=crop_box,
                        person_box_in_crop=person_box_in_crop,
                        crop=crop,
                    )
                )
        performance.record_duration("product_crop", product_crop_started)
    performance.record_processed_frame(
        detection_count=len(detections),
        track_count=len(processing_tracks),
    )

    face_started = performance.start()
    recognized_faces: list[RecognizedFace] = []
    if face_matcher is not None:
        eligible_processing_tracks = face_recognition_eligible_tracks(
            processing_tracks,
            min_width_px=args.face_min_track_width_px,
            min_height_px=args.face_min_track_height_px,
        )
        eligible_track_ids = {
            track.track_id for track in eligible_processing_tracks
        }
        eligible_display_tracks = [
            track
            for track in display_tracks
            if track.track_id in eligible_track_ids
        ]
        recognized_faces = face_matcher.recognize_crops(
            raw_rgb_frame,
            tracks=eligible_display_tracks,
        )
    performance.record_duration("face", face_started)

    if stream_server is not None and stream_server.person_photo_active():
        person_photo_started = performance.start()
        stream_server.update_person_photo_visit_state(
            {
                visit_id: (
                    visit.origin,
                    customer_ids_by_visit.get(visit_id),
                    visit.status,
                )
                for visit_id, visit in visit_registry.visits.items()
            }
        )
        current_assignments = {
            track.track_id: assignment
            for track in display_tracks
            if (
                assignment := visit_registry.assignment_for_track(
                    device_id=state.device_id,
                    track_id=track.track_id,
                )
            )
            is not None
        }
        stream_server.observe_person_photo_frame(
            camera_index=camera_index,
            device_id=state.device_id,
            rgb_sequence_number=rgb_sequence,
            observed_at_unix_milliseconds=time.time_ns() // 1_000_000,
            frame=raw_rgb_frame,
            tracks=display_tracks,
            assignments=current_assignments,
            customer_ids_by_visit=customer_ids_by_visit,
        )
        performance.record_duration("person_photo", person_photo_started)

    body_started = performance.start()
    processing_body_evidence_by_track = body_evidence_extractor.extract(
        processing_rgb_frame,
        tracks=processing_tracks,
    )
    body_evidence_by_track = scale_body_evidence_heights(
        processing_body_evidence_by_track,
        scale_y=raw_rgb_frame.shape[0] / processing_height,
    )
    performance.record_duration("body", body_started)

    rgb_host_synced_seconds = processing_rgb_host_synced_seconds
    rgb_track_snapshot = LiveRgbTrackSnapshot(
        sequence_num=rgb_sequence,
        host_synced_seconds=rgb_host_synced_seconds,
        processing_frame=processing_rgb_frame,
        processing_tracks=tuple(processing_tracks),
        display_tracks=tuple(display_tracks),
        recognized_faces=tuple(recognized_faces),
        body_evidence_by_track=body_evidence_by_track,
    )
    state.recent_rgb_track_snapshots.append(rgb_track_snapshot)
    if args.capture_plane_crossing_evidence:
        state.recent_plane_evidence_frames.append(
            PlaneEvidenceFrame(
                sequence_num=rgb_sequence,
                host_synced_seconds=rgb_host_synced_seconds,
                frame=processing_rgb_frame,
                tracks=tuple(processing_tracks),
            )
        )
    performance.record_rgb_frame()
    state.last_raw_rgb_host_synced_seconds = raw_rgb_host_synced_seconds
    state.last_rgb_host_synced_seconds = rgb_host_synced_seconds
    state.last_rgb_evidence_sequence = rgb_sequence
    return True


def process_latest_depth_frame(
    *,
    camera_index: int,
    state: LiveSyncedStreamState,
    visit_registry: VisitRegistry,
    artifact_writer: ReplayArtifactWriter,
    shop_api_client: ShopApiClient,
    shop_state_store: ShopStateStore,
    customer_ids_by_visit: dict[int, str],
    stream_server: MjpegStreamServer | None,
    args: argparse.Namespace,
    performance: LivePerformanceLogger,
) -> bool:
    depth_msg, latest_depth_msg = drain_latest_depth_message_for_snapshots(
        state.depth_queue,
        state.recent_rgb_track_snapshots,
        max_delta_ms=args.max_rgb_depth_delta_ms,
    )
    if depth_msg is None:
        if latest_depth_msg is not None:
            latest_depth_seconds = float(
                latest_depth_msg.getTimestamp().total_seconds()
            )
            if (
                state.last_depth_sync_warning_seconds is None
                or latest_depth_seconds - state.last_depth_sync_warning_seconds >= 5.0
            ):
                print(
                    f"LIVE_RGB_DEPTH_MATCH_PENDING {camera_log_fields(state.device_id)} "
                    f"latest_depth_sequence_num={int(latest_depth_msg.getSequenceNum())} "
                    f"buffered_rgb_snapshots={len(state.recent_rgb_track_snapshots)}"
                )
                state.last_depth_sync_warning_seconds = latest_depth_seconds
        return False

    depth_sequence = int(depth_msg.getSequenceNum())
    depth_host_synced_seconds = float(depth_msg.getTimestamp().total_seconds())
    rgb_snapshot, matched_delta_ms = pop_matching_rgb_track_snapshot(
        state.recent_rgb_track_snapshots,
        depth_sequence_num=depth_sequence,
        depth_host_synced_seconds=depth_host_synced_seconds,
        max_delta_ms=args.max_rgb_depth_delta_ms,
    )
    if rgb_snapshot is None:
        if (
            state.last_depth_sync_warning_seconds is None
            or depth_host_synced_seconds - state.last_depth_sync_warning_seconds >= 5.0
        ):
            delta_text = "none" if matched_delta_ms is None else f"{matched_delta_ms:.1f}"
            print(
                f"LIVE_RGB_DEPTH_SYNC_REJECTED {camera_log_fields(state.device_id)} "
                f"depth_sequence_num={depth_sequence} delta_ms={delta_text} "
                f"max_delta_ms={args.max_rgb_depth_delta_ms:.1f} "
                f"buffered_rgb_snapshots={len(state.recent_rgb_track_snapshots)}"
            )
            state.last_depth_sync_warning_seconds = depth_host_synced_seconds
        return False

    rgb_sequence = rgb_snapshot.sequence_num
    if state.last_processed_rgb_sequence == rgb_sequence:
        return False

    depth_drain_started = performance.start()
    best_depth = LiveDepthPacket(
        sequence_num=depth_sequence,
        host_synced_seconds=depth_host_synced_seconds,
        device_monotonic_seconds=float(depth_msg.getTimestampDevice().total_seconds()),
        frame_mm=depth_msg.getFrame().copy(),
    )
    performance.record_duration("depth_drain", depth_drain_started)
    state.last_processed_rgb_sequence = rgb_sequence

    if not rgb_depth_pair_is_synchronized(
        best_depth,
        rgb_snapshot.host_synced_seconds,
        max_delta_ms=args.max_rgb_depth_delta_ms,
    ):
        return False

    if state.shelf_regions:
        state.recent_interaction_depth_frames.append(
            LiveInteractionDepthFrame(
                rgb_sequence_number=rgb_sequence,
                depth_sequence_number=depth_sequence,
                timestamp_delta_milliseconds=float(matched_delta_ms or 0.0),
                frame_mm=best_depth.frame_mm,
            )
        )

    processed_frame = build_processed_live_rgb_frame(
        camera_index=camera_index,
        state=state,
        rgb_snapshot=rgb_snapshot,
        depth_frame_mm=best_depth.frame_mm,
        depth_packet=best_depth,
        visit_registry=visit_registry,
        artifact_writer=artifact_writer,
        shop_api_client=shop_api_client,
        shop_state_store=shop_state_store,
        customer_ids_by_visit=customer_ids_by_visit,
        stream_server=stream_server,
        args=args,
        performance=performance,
    )
    state.cached_rgb_overlay = processed_frame.overlay
    state.cached_observer_snapshot = processed_frame.observer_snapshot
    state.cached_shelf_snapshot = processed_frame.shelf_snapshot
    update_cached_depth_overlay(
        state=state,
        depth_frame_mm=best_depth.frame_mm,
        hide_depth_window=args.hide_depth_window,
        performance=performance,
    )
    return True


def _compact_int_tuple(values: tuple[int, ...] | None) -> str:
    if values is None:
        return "none"
    return ",".join(str(value) for value in values)


def _compact_float_tuple(values: tuple[float, ...]) -> str:
    return ",".join(f"{value:.1f}" for value in values)


def _optional_float(value: float | None) -> str:
    return "none" if value is None else f"{value:.0f}"


def capture_plane_crossing_evidence(
    *,
    camera_index: int,
    state: LiveSyncedStreamState,
    rgb_snapshot: LiveRgbTrackSnapshot,
    track_id: int,
    visit_id: int | None,
    event_type: str,
    sample: DepthSample,
    plane_signed_distance_mm: float | None,
    depth_packet: LiveDepthPacket,
    stream_server: MjpegStreamServer | None,
    args: argparse.Namespace,
) -> str | None:
    if (
        not args.capture_plane_crossing_evidence
        or args.depth_trigger_mode != "plane"
        or stream_server is None
    ):
        return None
    try:
        selected_frames = select_plane_evidence_frames(
            tuple(state.recent_plane_evidence_frames),
            crossing_sequence_num=rgb_snapshot.sequence_num,
            frame_count=args.plane_crossing_evidence_frame_count,
        )
        if not selected_frames:
            return None
        contact_sheet, frame_metadata = render_plane_crossing_contact_sheet(
            selected_frames,
            crossing_sequence_num=rgb_snapshot.sequence_num,
            track_id=track_id,
            visit_id=visit_id,
            event_type=event_type,
            plane_signed_distance_mm=plane_signed_distance_mm,
            depth_mm=sample.depth_mm,
            depth_roi=sample.roi,
        )
        metadata = {
            "eventType": event_type,
            "cameraIndex": camera_index,
            "deviceId": state.device_id,
            "trackId": track_id,
            "visitId": visit_id,
            "rgbSequenceNumber": rgb_snapshot.sequence_num,
            "depthSequenceNumber": depth_packet.sequence_num,
            "hostSyncedSeconds": rgb_snapshot.host_synced_seconds,
            "matchedDepthDeltaMilliseconds": (
                depth_packet.host_synced_seconds - rgb_snapshot.host_synced_seconds
            )
            * 1000.0,
            "planeSignedDistanceMillimeters": plane_signed_distance_mm,
            "depthMillimeters": sample.depth_mm,
            "depthRoi": sample.roi,
            "depthAnchorPixel": sample.anchor_px,
            "depthValidPixelCount": sample.valid_pixel_count,
            "frames": frame_metadata,
        }
        filename_stem = (
            f"plane-{event_type}-camera-{camera_index + 1}-track-{track_id}-"
            f"sequence-{rgb_snapshot.sequence_num}"
        )
        evidence_path = stream_server.save_plane_crossing_evidence(
            filename_stem=filename_stem,
            image=contact_sheet,
            jpeg_quality=args.plane_crossing_evidence_jpeg_quality,
            metadata=metadata,
        )
    except Exception as exc:
        print(
            f"PLANE_CROSSING_EVIDENCE_ERROR event={event_type} "
            f"{camera_log_fields(state.device_id)} track_id={track_id} error={exc}"
        )
        return None
    if evidence_path is not None:
        print(
            f"PLANE_CROSSING_EVIDENCE event={event_type} {camera_log_fields(state.device_id)} "
            f"track_id={track_id} visit_id={visit_id} path={evidence_path}"
        )
    return evidence_path


def build_shelf_camera_observations(
    *,
    camera_index: int,
    state: LiveSyncedStreamState,
    processing_tracks: list[Track],
    shelf_person_depth_samples: dict[int, DepthSample],
    visit_assignments: dict[int, VisitAssignment],
    customer_ids_by_visit: dict[int, str],
    host_synced_seconds: float,
    observed_at_unix_milliseconds: int,
    rgb_sequence_number: int,
    depth_sequence_number: int,
) -> tuple[ShelfCameraObservation, ...]:
    manager = state.shelf_anchor_manager
    if manager is None:
        return ()
    closest_observations: dict[tuple[int, int], ShelfCameraObservation] = {}
    for shelf in manager.shelves:
        anchors = manager.anchors_for_shelf(shelf.shelf_id)
        if not anchors:
            continue
        for track in processing_tracks:
            if track.status not in {"NEW", "TRACKED"}:
                continue
            sample = shelf_person_depth_samples.get(track.track_id)
            if sample is None:
                continue
            assignment = visit_assignments.get(track.track_id)
            visit_id = None if assignment is None else assignment.visit_id
            for anchor in anchors:
                observation = ShelfCameraObservation(
                    shelf_id=shelf.shelf_id,
                    shelf_label=shelf.label,
                    marker_id=anchor.marker_id,
                    camera_index=camera_index,
                    device_id=state.device_id,
                    track_id=track.track_id,
                    visit_id=visit_id,
                    visit_origin=None if assignment is None else assignment.origin,
                    customer_id=(
                        None
                        if visit_id is None
                        else customer_ids_by_visit.get(visit_id)
                    ),
                    distance_mm=person_to_shelf_distance_mm(
                        sample.point_3d_mm,
                        anchor.point_3d_mm,
                    ),
                    person_point_3d_mm=sample.point_3d_mm,
                    anchor=anchor,
                    host_synced_seconds=host_synced_seconds,
                    observed_at_unix_milliseconds=observed_at_unix_milliseconds,
                    rgb_sequence_number=rgb_sequence_number,
                    depth_sequence_number=depth_sequence_number,
                    track_bounding_box=(track.x1, track.y1, track.x2, track.y2),
                    person_depth_mm=sample.depth_mm,
                    person_depth_valid_pixel_count=sample.valid_pixel_count,
                    person_depth_roi=sample.roi,
                    person_depth_anchor_px=sample.anchor_px,
                )
                key = (shelf.shelf_id, track.track_id)
                current = closest_observations.get(key)
                if current is None or observation.distance_mm < current.distance_mm:
                    closest_observations[key] = observation
    return tuple(closest_observations.values())


def build_processed_live_rgb_frame(
    *,
    camera_index: int,
    state: LiveSyncedStreamState,
    rgb_snapshot: LiveRgbTrackSnapshot,
    depth_frame_mm: np.ndarray,
    depth_packet: LiveDepthPacket,
    visit_registry: VisitRegistry,
    artifact_writer: ReplayArtifactWriter,
    shop_api_client: ShopApiClient,
    shop_state_store: ShopStateStore,
    customer_ids_by_visit: dict[int, str],
    stream_server: MjpegStreamServer | None,
    args: argparse.Namespace,
    performance: LivePerformanceLogger,
) -> ProcessedLiveFrame:
    processing_rgb_frame = rgb_snapshot.processing_frame
    processing_tracks = list(rgb_snapshot.processing_tracks)
    tracks = list(rgb_snapshot.display_tracks)
    recognized_faces = list(rgb_snapshot.recognized_faces)
    body_evidence_by_track = rgb_snapshot.body_evidence_by_track
    rgb_host_synced_seconds = rgb_snapshot.host_synced_seconds
    rgb_sequence_num = rgb_snapshot.sequence_num
    processing_height, processing_width = processing_rgb_frame.shape[:2]
    display_width = args.frame_width
    display_height = args.frame_height
    processing_coordinate_scale = min(
        processing_width / display_width,
        processing_height / display_height,
    )
    entrance_enabled = is_entrance_enabled(state.camera_role)

    depth_logic_started = performance.start()
    if args.depth_trigger_mode == "plane" and entrance_enabled:
        depth_result = process_depth_plane_logic(
            tracks=processing_tracks,
            depth_frame_mm=depth_frame_mm,
            intrinsics=state.intrinsics,
            states=state.depth_states,
            plane=state.plane,
            plane_enter_direction=str(state.plane_enter_direction),
            plane_hysteresis_mm=float(args.plane_hysteresis_mm),
            min_valid_pixels=args.depth_min_valid_pixels,
            roi_width_fraction=args.depth_roi_width_fraction,
            roi_height_fraction=args.depth_roi_height_fraction,
            host_seconds=rgb_host_synced_seconds,
            track_split_recovery=args.plane_track_split_recovery,
            track_split_recovery_max_age_seconds=args.plane_track_split_recovery_max_age_seconds,
            track_split_recovery_max_centroid_distance_px=(
                args.plane_track_split_recovery_max_centroid_distance_px
                * processing_coordinate_scale
            ),
        )
    else:
        depth_result = process_depth_entrance_logic(
            tracks=processing_tracks,
            depth_frame_mm=depth_frame_mm,
            intrinsics=state.intrinsics,
            states=state.depth_states,
            depth_threshold_mm=float(args.depth_threshold_mm),
            depth_hysteresis_mm=float(args.depth_hysteresis_mm),
            min_valid_pixels=args.depth_min_valid_pixels,
            roi_width_fraction=args.depth_roi_width_fraction,
            roi_height_fraction=args.depth_roi_height_fraction,
        )
    performance.record_duration("depth_logic", depth_logic_started)

    frame_unix_milliseconds = time.time_ns() // 1_000_000
    shelf_person_depth_samples: dict[int, DepthSample] = {}
    if state.shelf_anchor_manager is not None:
        shelf_depth_started = performance.start()
        for track in processing_tracks:
            if track.status not in {"NEW", "TRACKED"}:
                continue
            sample = sample_shelf_person_depth(
                depth_frame_mm,
                track,
                intrinsics=state.intrinsics,
                config=state.shelf_anchor_manager.config.person_depth,
            )
            if sample is not None:
                shelf_person_depth_samples[track.track_id] = sample
        performance.record_duration("shelf_depth", shelf_depth_started)

    entered_track_ids = depth_result.entered_track_ids
    exited_track_ids = depth_result.exited_track_ids
    depth_samples = depth_result.depth_samples
    signed_distances_mm = depth_result.signed_distances_mm
    entry_reasons_by_track = depth_result.entry_reasons_by_track
    recovered_entry_source_track_ids = depth_result.recovered_entry_source_track_ids
    leave_reasons_by_track = depth_result.leave_reasons_by_track
    recovered_leave_source_track_ids = depth_result.recovered_leave_source_track_ids
    if not entrance_enabled:
        entered_track_ids = []
        exited_track_ids = []
    if args.log_plane_trace and args.depth_trigger_mode == "plane" and entrance_enabled:
        log_plane_trace(
            prefix="LIVE_PLANE_TRACE",
            device_id=state.device_id,
            host_seconds=rgb_host_synced_seconds,
            tracks=processing_tracks,
            depth_samples=depth_samples,
            signed_distances_mm=signed_distances_mm,
            depth_states=state.depth_states,
            entered_track_ids=set(entered_track_ids),
            exited_track_ids=set(exited_track_ids),
        )

    registry_started = performance.start()
    frame_evidence = FrameEvidence(
        device_id=state.device_id,
        host_seconds=rgb_host_synced_seconds,
        camera_role=state.camera_role,
        tracks=tracks,
        depth_samples_by_track=depth_samples,
        recognized_faces=recognized_faces,
        body_evidence_by_track=body_evidence_by_track,
    )
    track_visit_evidence_by_id = build_track_visit_evidence(frame_evidence)
    for track_evidence in track_visit_evidence_by_id.values():
        artifact_writer.write_track_evidence(track_evidence)

    visit_assignments = {}
    visit_decisions: dict[int, VisitRegistryDecision] = {}
    observer_enabled = is_observer_enabled(state.camera_role)
    for track_id, track_evidence in track_visit_evidence_by_id.items():
        decision = visit_registry.resolve_existing_track(track_evidence)
        resolution = "existing_track"
        signed_distance_mm = signed_distances_mm.get(track_id)
        if (
            decision is None
            and args.depth_trigger_mode == "plane"
            and entrance_enabled
            and track_id not in entered_track_ids
            and signed_distance_mm is not None
            and _visit_plane_inside(
                signed_distance_mm,
                plane_enter_direction=str(state.plane_enter_direction),
            )
        ):
            decision = visit_registry.resolve_plane_inside_track(
                track_evidence,
                entered_visit_ids=[
                    visit_id
                    for visit_id, plane_state in state.visit_plane_states.items()
                    if plane_state.entered
                ],
            )
            resolution = "plane_inside_track"
        if decision is None and observer_enabled:
            decision = visit_registry.resolve_observer_track(track_evidence)
            resolution = "observer_track"
        if decision is not None:
            visit_assignments[track_id] = decision.assignment
            visit_decisions[track_id] = decision
            artifact_writer.write_visit_decision(
                resolution=resolution,
                track_evidence=track_evidence,
                decision=decision,
            )

    entered_visit_ids_this_frame: set[int] = set()
    for track_id in entered_track_ids:
        sample = depth_samples.get(track_id)
        if sample is None:
            continue
        track_evidence = track_visit_evidence_by_id.get(track_id)
        if track_evidence is not None:
            decision = visit_registry.resolve_entrance_track(track_evidence)
            visit_assignments[track_id] = decision.assignment
            visit_decisions[track_id] = decision
            artifact_writer.write_visit_decision(
                resolution="entrance_track",
                track_evidence=track_evidence,
                decision=decision,
            )

        visit_assignment = visit_assignments.get(track_id)
        visit_id = None if visit_assignment is None else visit_assignment.visit_id
        if visit_assignment is not None:
            entered_visit_ids_this_frame.add(visit_assignment.visit_id)
        crossing_evidence_path = capture_plane_crossing_evidence(
            camera_index=camera_index,
            state=state,
            rgb_snapshot=rgb_snapshot,
            track_id=track_id,
            visit_id=visit_id,
            event_type="entry",
            sample=sample,
            plane_signed_distance_mm=signed_distances_mm.get(track_id),
            depth_packet=depth_packet,
            stream_server=stream_server,
            args=args,
        )
        event_payload = {
            "type": "live_depth_plane_entry_event"
            if args.depth_trigger_mode == "plane"
            else "live_depth_entry_event",
            "device_id": state.device_id,
            "camera_role": state.camera_role,
            "track_id": track_id,
            "visit_id": visit_id,
            "host_synced_seconds": rgb_host_synced_seconds,
            "rgb_sequence_num": rgb_sequence_num,
            "depth_sequence_num": depth_packet.sequence_num,
            "matched_depth_delta_ms": (depth_packet.host_synced_seconds - rgb_host_synced_seconds) * 1000.0,
            "depth_mm": sample.depth_mm,
            "plane_signed_distance_mm": signed_distances_mm.get(track_id)
            if args.depth_trigger_mode == "plane"
            else None,
            "entry_reason": entry_reasons_by_track.get(track_id, "direct_crossing"),
            "recovered_entry_source_track_id": recovered_entry_source_track_ids.get(track_id),
            "crossing_evidence_path": crossing_evidence_path,
        }
        artifact_writer.write_entrance_event(event_payload)
        shop_state_store.record_entry(
            visit_id=visit_id,
            host_seconds=rgb_host_synced_seconds,
            device_id=state.device_id,
            camera_role=state.camera_role,
            track_id=track_id,
            depth_mm=sample.depth_mm,
            plane_signed_distance_mm=signed_distances_mm.get(track_id)
            if args.depth_trigger_mode == "plane"
            else None,
            reason=entry_reasons_by_track.get(track_id, "direct_crossing"),
            event_payload=event_payload,
        )
        if stream_server is not None:
            stream_server.publish_entrance_event(
                event_type="entry_accepted",
                camera_index=camera_index,
                payload=event_payload,
            )
        if args.depth_trigger_mode == "plane":
            print(
                f"LIVE_DEPTH_PLANE_ENTRY_EVENT {camera_log_fields(state.device_id)} "
                f"track_id={track_id} visit_id={visit_id} "
                f"reason={entry_reasons_by_track.get(track_id, 'direct_crossing')} "
                f"source_track_id={recovered_entry_source_track_ids.get(track_id)} "
                f"host_synced_seconds={rgb_host_synced_seconds:.3f} "
                f"plane_mm={signed_distances_mm.get(track_id, float('nan')):.0f} "
                f"depth_mm={sample.depth_mm:.0f}"
            )
            if visit_assignment is not None:
                visit_plane_state = state.visit_plane_states.setdefault(
                    visit_assignment.visit_id,
                    VisitPlaneState(),
                )
                visit_plane_state.entered = True
                visit_plane_state.inside_track_ids_after_entry = {track_id}
                visit_plane_state.last_signed_distance_mm = signed_distances_mm.get(track_id)
                visit_plane_state.last_track_id = track_id
                visit_plane_state.last_seen_seconds = rgb_host_synced_seconds
        else:
            print(
                f"LIVE_DEPTH_ENTRY_EVENT {camera_log_fields(state.device_id)} "
                f"track_id={track_id} visit_id={visit_id} "
                f"host_synced_seconds={rgb_host_synced_seconds:.3f} depth_mm={sample.depth_mm:.0f}"
            )
        try:
            binding_result = shop_api_client.bind_visit(visit_id)
            shopping_customer_id = binding_result.customer_id
            if shopping_customer_id is not None:
                shop_state_store.record_shop_customer_binding(
                    visit_id=visit_id,
                    shopping_customer_id=shopping_customer_id,
                )
            if visit_id is not None and shopping_customer_id is not None:
                customer_ids_by_visit[visit_id] = shopping_customer_id
                if stream_server is not None:
                    stream_server.publish_customer_binding(
                        visit_id=visit_id,
                        customer_id=shopping_customer_id,
                        host_synced_seconds=rgb_host_synced_seconds,
                        camera_index=camera_index,
                        device_id=state.device_id,
                        track_id=track_id,
                    )
            if stream_server is not None:
                event_type = {
                    "bound": "shop_entry_bound",
                    "skipped": "shop_entry_bind_skipped",
                    "failed": "shop_entry_bind_failed",
                }[binding_result.status]
                stream_server.publish_shop_api_entry_result(
                    event_type=event_type,
                    camera_index=camera_index,
                    device_id=state.device_id,
                    track_id=track_id,
                    visit_id=visit_id,
                    host_synced_seconds=rgb_host_synced_seconds,
                    payload={
                        "shopId": shop_api_client.shop_id,
                        "visitId": visit_id,
                        "customerId": shopping_customer_id,
                        "reason": binding_result.reason,
                    },
                )
        except RuntimeError as exc:
            print(f"SHOP_API_BIND_ERROR visit_id={visit_id} error={exc}")
            if stream_server is not None:
                stream_server.publish_shop_api_entry_result(
                    event_type="shop_entry_bind_failed",
                    camera_index=camera_index,
                    device_id=state.device_id,
                    track_id=track_id,
                    visit_id=visit_id,
                    host_synced_seconds=rgb_host_synced_seconds,
                    payload={"visitId": visit_id, "error": str(exc)},
                )

    visit_plane_leave_track_ids: list[int] = []
    if args.depth_trigger_mode == "plane" and entrance_enabled:
        for track_id, visit_assignment in visit_assignments.items():
            if track_id in entered_track_ids or track_id in exited_track_ids:
                continue
            if visit_assignment.visit_id in entered_visit_ids_this_frame:
                continue
            signed_distance_mm = signed_distances_mm.get(track_id)
            if signed_distance_mm is None:
                continue
            visit_plane_state = state.visit_plane_states.setdefault(
                visit_assignment.visit_id,
                VisitPlaneState(),
            )
            if (
                visit_plane_state.entered
                and track_id in visit_plane_state.inside_track_ids_after_entry
                and _visit_plane_outside(
                    signed_distance_mm,
                    plane_enter_direction=str(state.plane_enter_direction),
                    plane_hysteresis_mm=float(args.plane_hysteresis_mm),
                )
            ):
                visit_plane_state.entered = False
                visit_plane_state.inside_track_ids_after_entry.clear()
                visit_plane_state.last_signed_distance_mm = signed_distance_mm
                visit_plane_state.last_track_id = track_id
                visit_plane_state.last_seen_seconds = rgb_host_synced_seconds
                visit_plane_leave_track_ids.append(track_id)
                leave_reasons_by_track[track_id] = "visit_plane_crossing"
            elif _visit_plane_inside(
                signed_distance_mm,
                plane_enter_direction=str(state.plane_enter_direction),
            ):
                visit_plane_state.inside_track_ids_after_entry.add(track_id)
                visit_plane_state.last_signed_distance_mm = signed_distance_mm
                visit_plane_state.last_track_id = track_id
                visit_plane_state.last_seen_seconds = rgb_host_synced_seconds

    closed_visit_ids_this_frame: set[int] = set()
    for track_id in [*exited_track_ids, *visit_plane_leave_track_ids]:
        sample = depth_samples.get(track_id)
        if sample is None:
            continue
        visit_assignment = visit_assignments.get(track_id)
        recovered_source_track_id = recovered_leave_source_track_ids.get(track_id)
        if visit_assignment is None and recovered_source_track_id is not None:
            visit_assignment = visit_registry.assignment_for_track(
                device_id=state.device_id,
                track_id=recovered_source_track_id,
            )
        visit_id = None if visit_assignment is None else visit_assignment.visit_id
        if visit_id is not None and visit_id in closed_visit_ids_this_frame:
            continue
        crossing_evidence_path = capture_plane_crossing_evidence(
            camera_index=camera_index,
            state=state,
            rgb_snapshot=rgb_snapshot,
            track_id=track_id,
            visit_id=visit_id,
            event_type="leave",
            sample=sample,
            plane_signed_distance_mm=signed_distances_mm.get(track_id),
            depth_packet=depth_packet,
            stream_server=stream_server,
            args=args,
        )
        event_payload = {
            "type": "live_depth_plane_leave_event"
            if args.depth_trigger_mode == "plane"
            else "live_depth_leave_event",
            "device_id": state.device_id,
            "camera_role": state.camera_role,
            "track_id": track_id,
            "visit_id": visit_id,
            "host_synced_seconds": rgb_host_synced_seconds,
            "rgb_sequence_num": rgb_sequence_num,
            "depth_sequence_num": depth_packet.sequence_num,
            "matched_depth_delta_ms": (depth_packet.host_synced_seconds - rgb_host_synced_seconds) * 1000.0,
            "depth_mm": sample.depth_mm,
            "plane_signed_distance_mm": signed_distances_mm.get(track_id)
            if args.depth_trigger_mode == "plane"
            else None,
            "leave_reason": leave_reasons_by_track.get(track_id, "direct_crossing"),
            "recovered_leave_source_track_id": recovered_source_track_id,
            "crossing_evidence_path": crossing_evidence_path,
        }
        artifact_writer.write_entrance_event(event_payload)
        shop_state_store.record_leave(
            visit_id=visit_id,
            host_seconds=rgb_host_synced_seconds,
            device_id=state.device_id,
            camera_role=state.camera_role,
            track_id=track_id,
            depth_mm=sample.depth_mm,
            plane_signed_distance_mm=signed_distances_mm.get(track_id)
            if args.depth_trigger_mode == "plane"
            else None,
            reason=leave_reasons_by_track.get(track_id, "direct_crossing"),
            event_payload=event_payload,
        )
        visit_registry.close_visit(visit_id, host_seconds=rgb_host_synced_seconds)
        if stream_server is not None:
            stream_server.publish_entrance_event(
                event_type="leave_accepted",
                camera_index=camera_index,
                payload=event_payload,
            )
        if visit_id is not None:
            closed_visit_ids_this_frame.add(visit_id)
        if args.depth_trigger_mode == "plane":
            if visit_assignment is not None:
                visit_plane_state = state.visit_plane_states.setdefault(
                    visit_assignment.visit_id,
                    VisitPlaneState(),
                )
                visit_plane_state.entered = False
                visit_plane_state.inside_track_ids_after_entry.clear()
                visit_plane_state.last_signed_distance_mm = signed_distances_mm.get(track_id)
                visit_plane_state.last_track_id = track_id
                visit_plane_state.last_seen_seconds = rgb_host_synced_seconds
            print(
                f"LIVE_DEPTH_PLANE_LEAVE_EVENT {camera_log_fields(state.device_id)} "
                f"track_id={track_id} visit_id={visit_id} "
                f"reason={leave_reasons_by_track.get(track_id, 'direct_crossing')} "
                f"source_track_id={recovered_source_track_id} "
                f"host_synced_seconds={rgb_host_synced_seconds:.3f} "
                f"plane_mm={signed_distances_mm.get(track_id, float('nan')):.0f} "
                f"depth_mm={sample.depth_mm:.0f}"
            )
        else:
            print(
                f"LIVE_DEPTH_LEAVE_EVENT {camera_log_fields(state.device_id)} "
                f"track_id={track_id} visit_id={visit_id} "
                f"host_synced_seconds={rgb_host_synced_seconds:.3f} depth_mm={sample.depth_mm:.0f}"
            )
        try:
            mark_left_response = shop_api_client.mark_left(visit_id)
            if stream_server is not None and mark_left_response is not None:
                stream_server.publish_shop_api_leave_result(
                    event_type="shop_leave_persisted",
                    camera_index=camera_index,
                    device_id=state.device_id,
                    track_id=track_id,
                    visit_id=visit_id,
                    host_synced_seconds=rgb_host_synced_seconds,
                    payload={
                        "shopId": mark_left_response.get("shopId"),
                        "customerId": mark_left_response.get("customerId"),
                        "visitId": mark_left_response.get("visitId", visit_id),
                        "shopLeftAt": mark_left_response.get("shopLeftAt"),
                    },
                )
        except RuntimeError as exc:
            print(f"SHOP_API_MARK_LEFT_ERROR visit_id={visit_id} error={exc}")
            if stream_server is not None:
                stream_server.publish_shop_api_leave_result(
                    event_type="shop_leave_persist_failed",
                    camera_index=camera_index,
                    device_id=state.device_id,
                    track_id=track_id,
                    visit_id=visit_id,
                    host_synced_seconds=rgb_host_synced_seconds,
                    payload={"visitId": visit_id, "error": str(exc)},
                )

    shelf_snapshot = None
    if state.shelf_anchor_manager is not None:
        shelf_distance_started = performance.start()
        shelf_observations = build_shelf_camera_observations(
            camera_index=camera_index,
            state=state,
            processing_tracks=processing_tracks,
            shelf_person_depth_samples=shelf_person_depth_samples,
            visit_assignments=visit_assignments,
            customer_ids_by_visit=customer_ids_by_visit,
            host_synced_seconds=rgb_host_synced_seconds,
            observed_at_unix_milliseconds=frame_unix_milliseconds,
            rgb_sequence_number=rgb_sequence_num,
            depth_sequence_number=depth_packet.sequence_num,
        )
        if args.log_shelf_distance:
            closest_by_shelf: dict[int, ShelfCameraObservation] = {}
            for observation in shelf_observations:
                current = closest_by_shelf.get(observation.shelf_id)
                if current is None or observation.distance_mm < current.distance_mm:
                    closest_by_shelf[observation.shelf_id] = observation
            for observation in closest_by_shelf.values():
                track_box = observation.track_bounding_box
                depth_roi = observation.person_depth_roi
                depth_anchor = observation.person_depth_anchor_px
                person_point = observation.person_point_3d_mm
                anchor_point = observation.anchor.point_3d_mm
                print(
                    f"SHELF_DISTANCE_TRACE shelf_id={observation.shelf_id} "
                    f"marker_id={observation.marker_id} "
                    f"camera_index={observation.camera_index} "
                    f"visit_id={observation.visit_id} {camera_log_fields(observation.device_id)} "
                    f"track_id={observation.track_id} "
                    f"host_synced_seconds={observation.host_synced_seconds:.3f} "
                    f"rgb_sequence={observation.rgb_sequence_number} "
                    f"depth_sequence={observation.depth_sequence_number} "
                    f"track_box={_compact_int_tuple(track_box)} "
                    f"depth_roi={_compact_int_tuple(depth_roi)} "
                    f"depth_anchor_px={_compact_int_tuple(depth_anchor)} "
                    f"person_depth_mm={_optional_float(observation.person_depth_mm)} "
                    f"valid_depth_pixels={observation.person_depth_valid_pixel_count} "
                    f"person_point_mm={_compact_float_tuple(person_point)} "
                    f"anchor_point_mm={_compact_float_tuple(anchor_point)} "
                    f"anchor_samples={observation.anchor.sample_count} "
                    f"anchor_rms_mm={observation.anchor.rms_spread_mm:.1f} "
                    f"distance_mm={observation.distance_mm:.0f}"
                )
        shelf_snapshot = build_shelf_camera_snapshot(
            camera_index=camera_index,
            device_id=state.device_id,
            camera_role=state.camera_role,
            rgb_sequence_number=rgb_sequence_num,
            depth_sequence_number=depth_packet.sequence_num,
            host_synced_seconds=rgb_host_synced_seconds,
            shelves=state.shelf_anchor_manager.anchored_shelves,
            anchors_by_shelf=state.shelf_anchor_manager.anchors_by_shelf,
            observations=shelf_observations,
            states_by_shelf={
                observation.shelf_id: "observed"
                for observation in shelf_observations
            },
        )
        performance.record_duration("shelf_distance", shelf_distance_started)

    observer_snapshot = None
    display_depth_samples = scale_depth_samples(
        depth_samples,
        source_width=processing_width,
        source_height=processing_height,
        target_width=display_width,
        target_height=display_height,
    )
    if observer_enabled:
        observer_snapshot = build_observer_camera_snapshot(
            camera_index=camera_index,
            device_id=state.device_id,
            camera_role=state.camera_role,
            rgb_frame=processing_rgb_frame,
            rgb_sequence_number=rgb_sequence_num,
            host_synced_seconds=rgb_host_synced_seconds,
            tracks=tracks,
            track_visit_evidence_by_id=track_visit_evidence_by_id,
            visit_assignments=visit_assignments,
            depth_samples=display_depth_samples,
            customer_ids_by_visit=customer_ids_by_visit,
            visit_decisions=visit_decisions,
            frame_width=display_width,
            frame_height=display_height,
            provisional_track_ids={
                track_id
                for track_id in track_visit_evidence_by_id
                if visit_registry.is_observer_track_provisional(
                    device_id=state.device_id,
                    track_id=track_id,
                )
            },
            pose_observations_by_track={
                track_id: pose
                for track_id, pose in state.pose_observations_by_track.items()
                if rgb_host_synced_seconds - pose.host_synced_seconds
                <= args.pose_result_max_age_seconds
            },
        )
    performance.record_duration("registry_io", registry_started)

    overlay_started = performance.start()
    processing_overlay = processing_rgb_frame.copy()
    draw_tracks(processing_overlay, processing_tracks)
    for pose in state.pose_observations_by_track.values():
        if (
            rgb_host_synced_seconds - pose.host_synced_seconds
            <= args.pose_result_max_age_seconds
        ):
            draw_pose_observation(
                processing_overlay,
                pose,
                keypoint_threshold=args.pose_keypoint_threshold,
            )
    draw_visit_labels(
        processing_overlay,
        processing_tracks,
        visit_assignments,
        show_face_evidence=False,
    )
    draw_depth_samples(
        processing_overlay,
        tracks=processing_tracks,
        depth_samples=depth_samples,
        depth_threshold_mm=float(args.depth_threshold_mm),
        signed_distances_mm=signed_distances_mm,
        plane_mode=args.depth_trigger_mode == "plane",
    )
    if recognized_faces:
        processing_faces = scale_recognized_faces(
            recognized_faces,
            source_width=display_width,
            source_height=display_height,
            target_width=processing_width,
            target_height=processing_height,
        )
        draw_recognized_faces(processing_overlay, processing_faces, show_labels=False)
    if args.stream_annotated or args.show_annotated_preview:
        overlay = cv2.resize(
            processing_overlay,
            (display_width, display_height),
            interpolation=cv2.INTER_LINEAR,
        )
    else:
        overlay = processing_overlay
    performance.record_duration("overlay", overlay_started)
    return ProcessedLiveFrame(
        overlay=overlay,
        observer_snapshot=observer_snapshot,
        shelf_snapshot=shelf_snapshot,
    )


def placeholder_frame(label: str, *, width: int, height: int) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.putText(
        frame,
        label,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    return frame


def select_preview_frame(
    state: LiveSyncedStreamState,
    *,
    show_annotated_preview: bool,
) -> np.ndarray | None:
    if show_annotated_preview and state.cached_rgb_overlay is not None:
        return state.cached_rgb_overlay
    if state.cached_rgb_raw is not None:
        return state.cached_rgb_raw
    return state.cached_rgb_overlay


def preview_frame_or_placeholder(
    state: LiveSyncedStreamState,
    *,
    label: str,
    width: int,
    height: int,
    show_annotated_preview: bool,
) -> np.ndarray:
    selected = select_preview_frame(
        state,
        show_annotated_preview=show_annotated_preview,
    )
    if selected is not None:
        return selected
    return placeholder_frame(label, width=width, height=height)


def product_training_capture_context(
    state: LiveSyncedStreamState,
) -> dict[str, object]:
    snapshot = state.cached_observer_snapshot
    age_milliseconds = (
        0
        if snapshot is None
        else max(
            0,
            time.time_ns() // 1_000_000
            - snapshot.published_at_unix_milliseconds,
        )
    )
    return {
        "observerSnapshot": (
            None
            if snapshot is None
            else observer_snapshot_payload(
                snapshot,
                age_milliseconds=age_milliseconds,
                status="active",
                include_observations=True,
            )
        )
    }


def main() -> None:
    args = build_argparser().parse_args()
    if args.collection_mode:
        from pipeline.collection_mode import run_collection
        run_collection(args, resolve_live_device)
        return
    validate_operator_console_args(args)
    validate_person_photo_args(args)
    validate_product_interaction_args(args)
    if args.frame_width <= 0 or args.frame_height <= 0:
        raise ValueError("--frame-width and --frame-height must be greater than zero.")
    if args.processing_width <= 0 or args.processing_height <= 0:
        raise ValueError("--processing-width and --processing-height must be greater than zero.")
    if args.max_rgb_depth_delta_ms < 0.0:
        raise ValueError("--max-rgb-depth-delta-ms must be zero or greater.")
    if args.processing_buffer_seconds <= 0.0:
        raise ValueError("--processing-buffer-seconds must be greater than zero.")
    if args.plane_crossing_evidence_frame_count <= 0:
        raise ValueError(
            "--plane-crossing-evidence-frame-count must be greater than zero."
        )
    if not 1 <= args.plane_crossing_evidence_jpeg_quality <= 100:
        raise ValueError(
            "--plane-crossing-evidence-jpeg-quality must be between 1 and 100."
        )
    if args.list_devices:
        print_available_devices()
        return
    if not args.device_id:
        raise ValueError("--device-id is required unless --list-devices is set.")
    configure_camera_logging(args.device_id)
    for device_id in args.device_id:
        print(f"CAMERA_MAPPING {camera_log_fields(device_id)}", flush=True)
    if not 1 <= args.stream_port <= 65535:
        raise ValueError("--stream-port must be between 1 and 65535.")
    if not 1 <= args.stream_jpeg_quality <= 100:
        raise ValueError("--stream-jpeg-quality must be between 1 and 100.")
    if args.stream_camera_timeout_seconds <= 0:
        raise ValueError("--stream-camera-timeout-seconds must be greater than zero.")
    if not 1 <= args.product_training_capture_jpeg_quality <= 100:
        raise ValueError(
            "--product-training-capture-jpeg-quality must be between 1 and 100."
        )
    if args.product_training_capture_timeout_seconds <= 0.0:
        raise ValueError(
            "--product-training-capture-timeout-seconds must be greater than zero."
        )
    if args.frame_width <= 0 or args.frame_height <= 0:
        raise ValueError("--frame-width and --frame-height must be greater than zero.")
    if args.performance_log_interval_seconds <= 0:
        raise ValueError("--performance-log-interval-seconds must be greater than zero.")
    if not 0.0 <= args.product_score_threshold <= 1.0:
        raise ValueError("--product-score-threshold must be between zero and one.")
    if not 0.0 <= args.product_nms_threshold <= 1.0:
        raise ValueError("--product-nms-threshold must be between zero and one.")
    if args.product_scan_interval_seconds <= 0.0:
        raise ValueError("--product-scan-interval-seconds must be greater than zero.")
    if args.product_crop_margin < 0.0 or args.product_association_margin < 0.0:
        raise ValueError("Product crop and association margins must not be negative.")
    if args.product_result_max_age_seconds <= 0.0:
        raise ValueError("--product-result-max-age-seconds must be greater than zero.")
    for name in (
        "pose_score_threshold",
        "pose_keypoint_threshold",
        "pose_nms_threshold",
    ):
        if not 0.0 <= getattr(args, name) <= 1.0:
            raise ValueError(
                f"--{name.replace('_', '-')} must be between zero and one."
            )
    if args.pose_scan_interval_seconds <= 0.0:
        raise ValueError("--pose-scan-interval-seconds must be greater than zero.")
    if args.pose_crop_margin < 0.0:
        raise ValueError("--pose-crop-margin must not be negative.")
    if args.pose_result_max_age_seconds <= 0.0:
        raise ValueError("--pose-result-max-age-seconds must be greater than zero.")
    if args.shop_api_shelf_stability_seconds < 0.0:
        raise ValueError("--shop-api-shelf-stability-seconds must not be negative.")
    if args.shop_api_shelf_stale_seconds <= 0.0:
        raise ValueError("--shop-api-shelf-stale-seconds must be greater than zero.")
    if args.shop_api_shelf_heartbeat_seconds <= 0.0:
        raise ValueError("--shop-api-shelf-heartbeat-seconds must be greater than zero.")

    stop_requested = threading.Event()
    performance = LivePerformanceLogger(
        enabled=args.log_performance,
        interval_seconds=args.performance_log_interval_seconds,
    )

    def request_stop(_signum: int, _frame: object) -> None:
        stop_requested.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    camera_roles = resolve_camera_roles(args)
    shelf_config = None
    if args.enable_shelf_watching:
        shelf_config = load_shelf_config(args.shelf_config)
        validate_shelf_config_for_live_cameras(
            shelf_config,
            camera_device_ids=args.device_id,
            observer_capable_device_ids={
                device_id
                for device_id, camera_role in zip(args.device_id, camera_roles)
                if is_observer_enabled(camera_role)
            },
        )
        print(
            f"Loaded shelf config {args.shelf_config} "
            f"shelves={len(shelf_config.shelves)} mode=nearest_distance"
        )
    detector = build_person_detector(args)
    diagnostic_inference_lock = threading.Lock()
    product_worker: ProductRecognitionWorker | None = None
    if args.enable_product_recognition:
        product_worker = ProductRecognitionWorker(
            YoloOnnxProductDetector(
                args.product_model,
                score_threshold=args.product_score_threshold,
                nms_threshold=args.product_nms_threshold,
            ),
            scan_interval_seconds=args.product_scan_interval_seconds,
            association_margin_fraction=args.product_association_margin,
            log_results=args.log_product_recognition,
            inference_lock=diagnostic_inference_lock,
        )
    pose_worker: PoseEstimationWorker | None = None
    if args.enable_pose_estimation:
        pose_worker = PoseEstimationWorker(
            YoloOnnxPoseEstimator(
                args.pose_model,
                score_threshold=args.pose_score_threshold,
                keypoint_threshold=args.pose_keypoint_threshold,
                nms_threshold=args.pose_nms_threshold,
            ),
            scan_interval_seconds=args.pose_scan_interval_seconds,
            log_results=args.log_pose,
            inference_lock=diagnostic_inference_lock,
        )
    product_interactions = (
        ProductInteractionCoordinator(
            keypoint_threshold=args.pose_keypoint_threshold,
        )
        if args.enable_product_interactions
        else None
    )
    pending_product_interaction_results: deque[ProductRecognitionResult] = deque(maxlen=512)
    product_training_capture = (
        ProductTrainingCaptureService(
            args.product_training_captures_dir,
            jpeg_quality=args.product_training_capture_jpeg_quality,
            timeout_seconds=args.product_training_capture_timeout_seconds,
            target_width=PRODUCT_TRAINING_CAPTURE_WIDTH,
            target_height=PRODUCT_TRAINING_CAPTURE_HEIGHT,
        )
        if args.enable_operator_console
        else None
    )
    face_matcher = build_face_recognizer(args)
    body_evidence_extractor = build_body_evidence_extractor(args)
    visit_registry = VisitRegistry(
        entrance_merge_window_seconds=args.entrance_merge_window_seconds,
        observer_match_threshold=(
            args.visit_match_threshold
            if args.observer_match_threshold is None
            else args.observer_match_threshold
        ),
        observer_visit_max_age_seconds=args.observer_visit_max_age_seconds,
        observer_handoff_min_delay_seconds=args.observer_handoff_min_delay_seconds,
        observer_handoff_max_delay_seconds=args.observer_handoff_max_delay_seconds,
        observer_handoff_threshold=args.observer_handoff_threshold,
        observer_single_active_fallback_threshold=args.observer_single_active_fallback_threshold,
        observer_provisional_seconds=args.observer_provisional_seconds,
        observer_bootstrap_match_threshold=args.observer_bootstrap_match_threshold,
        observer_bootstrap_window_seconds=args.observer_bootstrap_window_seconds,
        log_decisions=args.log_visit_decisions,
    )
    shop_state_store = ShopStateStore(args.state_db)
    customer_ids_by_visit = shop_state_store.load_shop_customer_bindings()
    visit_registry.next_visit_id = max(visit_registry.next_visit_id, shop_state_store.next_visit_id())
    print(
        f"Using shop state DB {shop_state_store.db_path} "
        f"next_visit_id={visit_registry.next_visit_id}"
    )
    shop_api_client = ShopApiClient(
        base_url=args.shop_api_base_url,
        api_key=args.shop_api_key,
        shop_id=args.shop_id,
        max_age_seconds=args.shop_api_max_age_seconds,
        timeout_seconds=args.shop_api_timeout_seconds,
    )
    shelf_position_push: ShelfPositionPushService | None = None
    if shelf_config is not None and shop_api_client.enabled:
        assert args.shop_id is not None
        shelf_position_push = ShelfPositionPushService(
            db_path=args.state_db,
            shop_id=args.shop_id,
            sender=shop_api_client.update_shelf_position,
            reader=(
                shop_api_client.get_shelf_position
                if args.enable_operator_console
                else None
            ),
            stability_seconds=args.shop_api_shelf_stability_seconds,
            stale_seconds=args.shop_api_shelf_stale_seconds,
            heartbeat_seconds=args.shop_api_shelf_heartbeat_seconds,
        )
    artifact_writer = ReplayArtifactWriter(args.output_dir, diagnostic_max_bytes=25 * 1024 * 1024)
    write_live_config(artifact_writer=artifact_writer, args=args, camera_roles=camera_roles)
    if artifact_writer.enabled:
        print(f"Writing live artifacts to {artifact_writer.output_dir}")

    stream_server: MjpegStreamServer | None = None
    states: list[LiveSyncedStreamState] = []
    try:
        if shelf_position_push is not None:
            shelf_position_push.start()
            print(
                "Shop API shelf-position push worker started "
                f"reconciliation={'enabled' if args.enable_operator_console else 'disabled'}."
            )
        if product_worker is not None:
            product_worker.start()
        if pose_worker is not None:
            pose_worker.start()
        if not args.disable_streaming:
            stream_server = MjpegStreamServer(
                camera_device_ids=list(args.device_id),
                camera_roles=camera_roles,
                host=args.stream_host,
                port=args.stream_port,
                jpeg_quality=args.stream_jpeg_quality,
                camera_timeout_seconds=args.stream_camera_timeout_seconds,
                enable_mjpeg_streaming=not args.disable_mjpeg_streaming,
                world_state_db=args.state_db,
                operator_state_db=(
                    args.state_db if args.enable_operator_console else None
                ),
                operator_runs_root=args.operator_runs_root,
                operator_api_token=args.operator_api_token,
                enable_person_photo_api=args.enable_person_photo_api,
                person_photo_api_token=args.person_photo_api_token,
                person_photo_directory=args.person_photo_directory,
                operator_runtime_configuration=operator_runtime_configuration(
                    args=args,
                    camera_roles=camera_roles,
                ),
                shop_opener=(
                    shop_api_client.open_shop
                    if shop_api_client.enabled
                    else None
                ),
                shop_shelf_sync_provider=(
                    shelf_position_push.status_payload
                    if shelf_position_push is not None
                    and args.enable_operator_console
                    else None
                ),
                product_training_capturer=(
                    product_training_capture.capture
                    if product_training_capture is not None
                    else None
                ),
                product_redetector=(
                    product_worker.redetect_crop_image
                    if product_worker is not None
                    else None
                ),
                product_interaction_history=shop_state_store.load_product_interaction_events(
                    after_id=0,
                    limit=1000,
                ),
            )
            stream_server.start()
            if args.enable_operator_console:
                print(
                    f"Operator console available at "
                    f"http://{args.stream_host}:{args.stream_port}/operator/ "
                    "(bearer token required)"
                )
            if args.enable_person_photo_api:
                print(
                    f"Person photo API available at "
                    f"http://{args.stream_host}:{args.stream_port}/cameras/<index>/person "
                    "(bearer token required)"
                )

        with ExitStack() as stack:
            camera_specs = list(zip(args.device_id, camera_roles))
            for camera_position, (device_id, camera_role) in enumerate(
                camera_specs,
                start=1,
            ):
                if stop_requested.is_set():
                    break
                state = create_live_stream_state(
                    device_id=device_id,
                    camera_role=camera_role,
                    args=args,
                    stack=stack,
                    shelf_config=shelf_config,
                )
                states.append(state)
                camera_index = len(states) - 1
                if stream_server is not None and state.shelf_regions:
                    stream_server.publish_shelf_regions(
                        camera_index,
                        state.shelf_regions,
                    )
                if product_training_capture is not None:
                    if (
                        state.training_capture_control_queue is None
                        or state.training_capture_frame_queue is None
                    ):
                        raise RuntimeError(
                            "Operator 4K capture queues were not created for "
                            f"{camera_log_fields(state.device_id)}."
                        )
                    product_training_capture.register_camera(
                        camera_index,
                        device_id=state.device_id,
                        control_queue=state.training_capture_control_queue,
                        frame_queue=state.training_capture_frame_queue,
                        context_provider=(
                            lambda state=state: product_training_capture_context(
                                state
                            )
                        ),
                    )
                    print(
                        "PRODUCT_TRAINING_CAPTURE_READY "
                        f"{camera_log_fields(state.device_id)} "
                        f"size={PRODUCT_TRAINING_CAPTURE_WIDTH}x"
                        f"{PRODUCT_TRAINING_CAPTURE_HEIGHT}"
                    )
                if camera_position < len(camera_specs):
                    print(
                        f"CAMERA_START_DELAY completed={camera_position}/"
                        f"{len(camera_specs)} delay_seconds="
                        f"{CAMERA_START_DELAY_SECONDS:.1f}"
                    )
                    if stop_requested.wait(CAMERA_START_DELAY_SECONDS):
                        break
            if product_interactions is not None and not any(
                state.shelf_regions for state in states
            ):
                raise RuntimeError(
                    "Product interactions are enabled, but no camera has a saved "
                    "shelf-region calibration. Run calibrate_shelf_regions.py first."
                )
            print(
                "Camera roles: "
                + ", ".join(f"{camera_log_fields(state.device_id)} role={state.camera_role}" for state in states)
            )
            if args.headless:
                print("Running headless: OpenCV windows are disabled.")
            else:
                print("Controls: q=quit")
                cv2.namedWindow("Live Synchronized RGBD - RGB", cv2.WINDOW_NORMAL)
                if not args.hide_depth_window:
                    cv2.namedWindow("Live Synchronized RGBD - Depth", cv2.WINDOW_NORMAL)

            while not stop_requested.is_set():
                cycle_started = performance.start()
                for camera_index, state in enumerate(states):
                    camera_iteration_started = performance.start()
                    performance.record_camera_poll()
                    if state.device.isClosed() or not state.pipeline.isRunning():
                        raise RuntimeError(f"Live pipeline stopped for {camera_log_fields(state.device_id)}.")
                    if stream_server is not None and state.telemetry_queue is not None:
                        telemetry = drain_latest_message(state.telemetry_queue)
                        if telemetry is not None:
                            stream_server.camera_stats[camera_index].record_telemetry(telemetry)
                    previous_raw_rgb_sequence = state.last_raw_rgb_sequence
                    previous_processed_rgb_sequence = state.last_processed_rgb_sequence
                    process_latest_rgb_pair(
                        camera_index=camera_index,
                        state=state,
                        detector=detector,
                        face_matcher=face_matcher,
                        body_evidence_extractor=body_evidence_extractor,
                        product_worker=product_worker,
                        pose_worker=pose_worker,
                        visit_registry=visit_registry,
                        customer_ids_by_visit=customer_ids_by_visit,
                        stream_server=stream_server,
                        args=args,
                        performance=performance,
                    )
                    process_latest_depth_frame(
                        camera_index=camera_index,
                        state=state,
                        visit_registry=visit_registry,
                        artifact_writer=artifact_writer,
                        shop_api_client=shop_api_client,
                        shop_state_store=shop_state_store,
                        customer_ids_by_visit=customer_ids_by_visit,
                        stream_server=stream_server,
                        args=args,
                        performance=performance,
                    )
                    shelf_snapshot = state.cached_shelf_snapshot
                    if (
                        shelf_position_push is not None
                        and shelf_snapshot is not None
                        and shelf_snapshot.depth_sequence_number
                        != state.last_shelf_push_depth_sequence
                    ):
                        shelf_position_push.publish(shelf_snapshot)
                        state.last_shelf_push_depth_sequence = (
                            shelf_snapshot.depth_sequence_number
                        )
                    raw_rgb_changed = state.last_raw_rgb_sequence != previous_raw_rgb_sequence
                    processed_rgb_changed = (
                        state.last_processed_rgb_sequence != previous_processed_rgb_sequence
                    )
                    if stream_server is not None and (
                        raw_rgb_changed or processed_rgb_changed
                    ):
                        stream_started = performance.start()
                        if not args.disable_mjpeg_streaming:
                            stream_frame = (
                                state.cached_rgb_overlay
                                if args.stream_annotated
                                else state.cached_rgb_raw
                            )
                            if stream_frame is not None and (
                                (args.stream_annotated and processed_rgb_changed)
                                or (not args.stream_annotated and raw_rgb_changed)
                            ):
                                stream_server.publish(
                                    camera_index,
                                    stream_frame,
                                    rgb_sequence_number=(
                                        state.last_processed_rgb_sequence
                                        if args.stream_annotated
                                        else state.last_raw_rgb_sequence
                                    ),
                                )
                                performance.record_stream_frame()
                        if processed_rgb_changed and state.cached_observer_snapshot is not None:
                            stream_server.publish_observer_snapshot(
                                camera_index,
                                state.cached_observer_snapshot,
                            )
                        if processed_rgb_changed and state.cached_shelf_snapshot is not None:
                            stream_server.publish_shelf_snapshot(
                                camera_index,
                                state.cached_shelf_snapshot,
                            )
                        performance.record_duration("stream_publish", stream_started)
                    performance.record_duration("camera_iteration", camera_iteration_started)

                if product_worker is not None:
                    new_product_results = product_worker.drain_results()
                    deferred_product_results: list[ProductRecognitionResult] = []
                    still_pending: deque[ProductRecognitionResult] = deque(maxlen=512)
                    for pending_result in pending_product_interaction_results:
                        pending_state = next(
                            (
                                item
                                for item in states
                                if item.device_id == pending_result.device_id
                            ),
                            None,
                        )
                        if pending_state is None:
                            continue
                        depth_status, _ = resolve_product_interaction_depth(
                            pending_result,
                            pending_state,
                        )
                        if depth_status == "matched":
                            deferred_product_results.append(pending_result)
                        elif depth_status == "waiting":
                            still_pending.append(pending_result)
                        else:
                            performance.record_metric("product_depth_join_expired", 1.0)
                    pending_product_interaction_results = still_pending

                    product_results = tuple(
                        (result, True) for result in new_product_results
                    ) + tuple((result, False) for result in deferred_product_results)
                    for product_result, publish_result in product_results:
                        if product_result.scope == "full_frame":
                            if publish_result and stream_server is not None:
                                stream_server.publish_camera_product_recognition(
                                    product_result,
                                    max_age_seconds=(
                                        args.product_result_max_age_seconds
                                    ),
                                )
                            continue
                        if product_result.track_id is None:
                            continue
                        assignment = visit_registry.assignment_for_track(
                            device_id=product_result.device_id,
                            track_id=product_result.track_id,
                        )
                        if assignment is None:
                            continue
                        customer_id = customer_ids_by_visit.get(assignment.visit_id)
                        if publish_result and stream_server is not None:
                            stream_server.publish_product_recognition(
                                product_result,
                                visit_id=assignment.visit_id,
                                customer_id=customer_id,
                                max_age_seconds=args.product_result_max_age_seconds,
                            )
                        if product_interactions is not None:
                            interaction_state = next(
                                (
                                    item
                                    for item in states
                                    if item.device_id == product_result.device_id
                                ),
                                None,
                            )
                            if interaction_state is not None and interaction_state.shelf_regions:
                                interaction_started = performance.start()
                                depth_status, interaction_depth = (
                                    resolve_product_interaction_depth(
                                        product_result,
                                        interaction_state,
                                    )
                                )
                                performance.record_metric(
                                    "product_depth_cache_hit",
                                    1.0 if interaction_depth is not None else 0.0,
                                )
                                if interaction_depth is None:
                                    if depth_status == "waiting" and publish_result:
                                        pending_product_interaction_results.append(product_result)
                                        performance.record_metric(
                                            "product_depth_join_waiting",
                                            1.0,
                                        )
                                    elif depth_status == "expired":
                                        performance.record_metric(
                                            "product_depth_join_expired",
                                            1.0,
                                        )
                                    continue
                                if interaction_depth is not None:
                                    performance.record_metric(
                                        "product_depth_delta_ms",
                                        abs(interaction_depth.timestamp_delta_milliseconds),
                                    )
                                source_detections = tuple(
                                    translate_product_detection(
                                        detection,
                                        product_result.crop_box,
                                    )
                                    for detection in product_result.detections
                                )
                                events = product_interactions.process(
                                    camera_index=product_result.camera_index,
                                    device_id=product_result.device_id,
                                    person_track_id=product_result.track_id,
                                    visit_id=assignment.visit_id,
                                    customer_id=customer_id,
                                    rgb_sequence_number=product_result.rgb_sequence_number,
                                    host_synced_seconds=product_result.host_synced_seconds,
                                    detections=source_detections,
                                    frame_width=args.frame_width,
                                    frame_height=args.frame_height,
                                    shelf_regions=interaction_state.shelf_regions,
                                    depth_frame_mm=(
                                        None
                                        if interaction_depth is None
                                        else interaction_depth.frame_mm
                                    ),
                                    depth_sequence_number=(
                                        None
                                        if interaction_depth is None
                                        else interaction_depth.depth_sequence_number
                                    ),
                                    depth_delta_milliseconds=(
                                        None
                                        if interaction_depth is None
                                        else interaction_depth.timestamp_delta_milliseconds
                                    ),
                                    intrinsics=interaction_state.intrinsics,
                                )
                                performance.record_duration(
                                    "interaction_coordinator",
                                    interaction_started,
                                )
                                performance.record_metric(
                                    "product_interaction_candidates",
                                    float(len(events)),
                                )
                                performance.record_metric(
                                    "product_tracker_ms",
                                    product_interactions.last_tracker_milliseconds,
                                )
                                matching_interactions = tuple(
                                    interaction
                                    for interaction in product_interactions.current_payloads()
                                    if interaction["cameraIndex"]
                                    == product_result.camera_index
                                    and interaction["personTrackId"]
                                    == product_result.track_id
                                )
                                for interaction in matching_interactions:
                                    valid_fraction = interaction[
                                        "productDepthValidFraction"
                                    ]
                                    performance.record_metric(
                                        "product_depth_unknown",
                                        1.0 if valid_fraction is None else 0.0,
                                    )
                                    if valid_fraction is not None:
                                        performance.record_metric(
                                            "product_depth_valid_fraction",
                                            float(valid_fraction),
                                        )
                                if args.log_product_interactions:
                                    for interaction in matching_interactions:
                                            print(
                                                "PRODUCT_INTERACTION_TRACE "
                                                f"camera_number={product_result.camera_index + 1} "
                                                f"track_id={product_result.track_id} "
                                                f"product_track_id={interaction['productTrackId']} "
                                                f"visit_id={assignment.visit_id} "
                                                f"product={interaction['productLabel']} "
                                                f"shelf_id={interaction['shelfId']} "
                                                f"occupancy={interaction['shelfOccupancy']} "
                                                f"product_depth_mm={interaction['productDepthMm']} "
                                                f"expected_shelf_depth_mm={interaction['expectedShelfDepthMm']} "
                                                f"depth_residual_mm={interaction['shelfDepthResidualMm']} "
                                                f"depth_reason={interaction['depthSuppressionReason']} "
                                                f"hand={interaction['hand']} "
                                                f"hand_score={float(interaction['handScore']):.3f} "
                                                f"pose_delta_ms={interaction['poseDeltaMilliseconds']}"
                                            )
                                if stream_server is not None:
                                    stream_server.publish_current_product_interactions(
                                        product_interactions.current_payloads()
                                    )
                                for event in events:
                                    persisted_id = shop_state_store.record_product_interaction_event(
                                        event,
                                        status="candidate",
                                    )
                                    if persisted_id is None:
                                        continue
                                    if args.log_product_interactions:
                                        print(
                                            "PRODUCT_INTERACTION_CANDIDATE "
                                            f"event={event.event_type} "
                                            f"visit_id={event.visit_id} "
                                            f"customer_id={event.customer_id} "
                                            f"product={event.product_label} "
                                            f"shelf_id={event.shelf_id} "
                                            f"confidence={event.confidence:.3f} "
                                            f"camera_number={event.camera_index + 1} "
                                            f"track_id={event.person_track_id} "
                                            f"product_track_id={event.product_track_id}"
                                        )
                                    if stream_server is not None:
                                        stream_server.publish_product_interaction_event(
                                            event,
                                            persisted_id=persisted_id,
                                            status="candidate",
                                        )

                if pose_worker is not None:
                    for pose_result in pose_worker.drain_results():
                        performance.record_metric(
                            "pose_inference_ms",
                            float(pose_result.inference_milliseconds),
                        )
                        performance.record_metric(
                            "pose_queue_age_ms",
                            float(pose_result.queue_age_milliseconds),
                        )
                        pose_state = next(
                            (
                                item
                                for item in states
                                if item.device_id == pose_result.device_id
                            ),
                            None,
                        )
                        if pose_state is not None:
                            pose_state.pose_observations_by_track[
                                pose_result.track_id
                            ] = pose_result
                        if product_interactions is not None:
                            product_interactions.publish_pose(pose_result)
                    pending, replacements = pose_worker.drain_metrics()
                    performance.record_metric("pose_pending_depth", float(pending))
                    performance.record_metric(
                        "pose_pending_replacements",
                        float(replacements),
                    )

                if not args.headless:
                    gui_started = performance.start()
                    preview_time = time.monotonic()
                    for state in states:
                        if state.last_raw_rgb_host_synced_seconds is not None:
                            performance.record_metric(
                                "preview_age_ms",
                                max(
                                    0.0,
                                    preview_time - state.last_raw_rgb_host_synced_seconds,
                                )
                                * 1000.0,
                            )
                    rgb_frames = [
                        preview_frame_or_placeholder(
                            state,
                            label=f"Camera {index + 1}: waiting",
                            width=args.frame_width,
                            height=args.frame_height,
                            show_annotated_preview=args.show_annotated_preview,
                        )
                        for index, state in enumerate(states)
                    ]
                    rgb_grid = tile_frames([frame.copy() for frame in rgb_frames], args.columns)
                    cv2.imshow(
                        "Live Synchronized RGBD - RGB",
                        fit_to_window(
                            rgb_grid,
                            max_width=args.max_window_width,
                            max_height=args.max_window_height,
                        ),
                    )

                    if not args.hide_depth_window:
                        depth_frames = [
                            state.cached_depth_overlay
                            if state.cached_depth_overlay is not None
                            else placeholder_frame(
                                f"Camera {index + 1}: no depth",
                                width=args.processing_width,
                                height=args.processing_height,
                            )
                            for index, state in enumerate(states)
                        ]
                        depth_grid = tile_frames([frame.copy() for frame in depth_frames], args.columns)
                        cv2.imshow(
                            "Live Synchronized RGBD - Depth",
                            fit_to_window(
                                depth_grid,
                                max_width=args.max_window_width,
                                max_height=args.max_window_height,
                            ),
                        )

                    key = cv2.waitKey(1) & 0xFF
                    performance.record_duration("gui", gui_started)
                    if key == ord("q"):
                        break
                time.sleep(0.001)
                performance.complete_cycle(cycle_started)
                if stream_server is not None:
                    stream_server.record_processing_cycle()
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        if shelf_position_push is not None:
            shelf_position_push.stop()
        if product_worker is not None:
            product_worker.stop()
        if pose_worker is not None:
            pose_worker.stop()
        if stream_server is not None:
            stream_server.stop()
        artifact_writer.write_final_visits(visit_registry)
        artifact_writer.close()
        shop_state_store.close()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
