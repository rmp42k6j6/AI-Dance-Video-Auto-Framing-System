"""Export the YOLO11 Pose model used by YOLO_track.py to another format.

Example:
    python export_model.py --format openvino
    python export_model.py --model yolo11m-pose.pt --format onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a YOLO11 Pose model (the tracker default is yolo11n-pose.pt)."
    )
    parser.add_argument(
        "--model",
        default="yolo11n-pose.pt",
        help="Pose model weights or model path (default: %(default)s).",
    )
    parser.add_argument(
        "--format",
        default="openvino",
        help="Ultralytics export format, such as openvino or onnx (default: %(default)s).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Export image size (default: %(default)s).",
    )
    parser.add_argument(
        "--device",
        help="Export device, for example cpu or 0. Uses the Ultralytics default if omitted.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model)
    print(f"Exporting pose model: {args.model}")
    model = YOLO(str(model_path))

    export_options = {"format": args.format, "imgsz": args.imgsz}
    if args.device:
        export_options["device"] = args.device

    exported_path = model.export(**export_options)
    print(f"Export complete: {exported_path}")


if __name__ == "__main__":
    main()
