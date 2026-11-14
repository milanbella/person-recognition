"""Explicit capture-only runtime. Never opens the operational visit database."""
from contextlib import ExitStack
import signal
import threading

import depthai as dai

from pipeline.mjpeg_stream_server import MjpegStreamServer
from pipeline.product_training_capture import ProductTrainingCaptureService


def run_collection(args, resolve_device):
    if not args.device_id or len(set(args.device_id)) != len(args.device_id):
        raise ValueError("Collection mode requires distinct --device-id values in the usual order.")
    if not args.operator_api_token or args.disable_streaming or args.disable_mjpeg_streaming:
        raise ValueError("Collection mode requires --operator-api-token and enabled streaming.")
    stop = threading.Event()
    capturer = ProductTrainingCaptureService(
        args.product_training_captures_dir,
        jpeg_quality=args.product_training_capture_jpeg_quality,
        timeout_seconds=args.product_training_capture_timeout_seconds,
        target_width=3840, target_height=2160,
    )
    # Isolated console state cannot publish stale live visits or update shop state.
    server = MjpegStreamServer(
        camera_device_ids=list(args.device_id),
        host=args.stream_host, port=args.stream_port,
        jpeg_quality=args.stream_jpeg_quality,
        collection_mode=True,
        operator_state_db=args.state_db.parent / "collection-console.sqlite",
        operator_api_token=args.operator_api_token,
        operator_runtime_configuration={"collectionMode": True, "recognitionPaused": True},
        product_training_capturer=capturer.capture,
    )
    @server.app.get("/collection-status")
    def collection_status():
        return {"collectionMode": True, "recognitionPaused": True,
                "message": "COLLECTION ONLY: shop recognition and events are paused."}

    print("COLLECTION_MODE: ALL recognition, depth, pose, shelf/product events and shop API updates PAUSED.", flush=True)
    with ExitStack() as stack:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous = signal.signal(sig, lambda *_: stop.set())
            stack.callback(signal.signal, sig, previous)
        queues = []
        for index, device_id in enumerate(args.device_id):
            if stop.is_set():
                return
            device = resolve_device(device_id)
            stack.callback(device.close)
            pipeline = stack.enter_context(dai.Pipeline(device))
            camera = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
            preview = camera.requestOutput(size=(1280, 720), type=dai.ImgFrame.Type.BGR888p,
                                           fps=15).createOutputQueue(maxSize=2, blocking=False)
            still = camera.requestFullResolutionOutput(type=dai.ImgFrame.Type.NV12)
            control = camera.inputControl.createInputQueue()
            frames = still.createOutputQueue(maxSize=1, blocking=False)
            pipeline.start()
            capturer.register_camera(index, device_id=device_id, control_queue=control,
                                     frame_queue=frames, context_provider=lambda: {"collectionMode": True})
            queues.append((device, pipeline, preview))
            print(f"COLLECTION_CAMERA_READY camera_number={index + 1} device_id={device_id}", flush=True)
            stop.wait(1)
        server.start()
        stack.callback(server.stop)
        while not stop.is_set():
            for index, (device, pipeline, queue) in enumerate(queues):
                if device.isClosed() or not pipeline.isRunning():
                    raise RuntimeError(f"Collection camera {index + 1} stopped")
                latest = None
                # Bounded draining avoids starving still capture on a busy camera.
                for _ in range(4):
                    message = queue.tryGet()
                    if message is None:
                        break
                    server.camera_stats[index].record_rgb_packet(message)
                    latest = message
                if latest is not None:
                    server.publish(index, latest.getCvFrame(), rgb_sequence_number=latest.getSequenceNum())
            stop.wait(0.01)
