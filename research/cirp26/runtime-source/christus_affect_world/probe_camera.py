"""One-shot camera probe: capture a few frames, detect, print, save nothing.

Requires the explicit `--i-authorize-camera` flag. No raw frame is written to
disk. If cv2 or the camera is unavailable, it fails loudly.

Example:
    python -m christus_affect_world.probe_camera --i-authorize-camera
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .camera import CameraSensor, CameraUnavailable
from .vision import ModelNotConfigured, NullVision, OnnxYoloVision, build_observation

MODEL = Path(__file__).with_name("models") / "yolov8n.onnx"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--i-authorize-camera", action="store_true",
                        help="explicit consent to read the local camera")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--allow-screen-fallback", action="store_true")
    args = parser.parse_args(argv)

    if not args.i_authorize_camera:
        print("refusing to read camera without --i-authorize-camera", file=sys.stderr)
        return 2

    vision = NullVision()
    if args.model.is_file():
        try:
            vision = OnnxYoloVision(args.model)
        except ModelNotConfigured as error:
            print(f"vision model unavailable: {error}", file=sys.stderr)

    sensor = CameraSensor()
    try:
        sensor.start(authorized=True, index=args.index,
                     allow_screen_fallback=args.allow_screen_fallback)
        frame = None
        for _ in range(max(1, args.frames)):
            frame = sensor.read()
        if frame is None:
            print("camera opened but returned no frame", file=sys.stderr)
            return 3
        detections = vision.detect(frame.data)
        observation = build_observation(
            {"ts": frame.ts, "width": frame.width, "height": frame.height,
             "source": frame.source},
            detections, vision_status=vision.status, threshold=0.35,
        )
        print(json.dumps(observation, ensure_ascii=False, indent=2))
        return 0
    except (PermissionError, CameraUnavailable, ModelNotConfigured) as error:
        print(f"camera unavailable: {error}", file=sys.stderr)
        return 4
    finally:
        sensor.stop()


if __name__ == "__main__":
    raise SystemExit(main())
