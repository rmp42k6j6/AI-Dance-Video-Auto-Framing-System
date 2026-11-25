"""
模型	特性
yolov11s-pose	平衡（推薦）
yolov11m-pose	更準
yolov11l-pose	高精度
yolov11x-pose	最準但最慢
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
from ultralytics import YOLO
import torch


@dataclass(frozen=True)
class TrackingConfig:
    input_video: Path | None
    output_video: Path | None
    model_path: Path
    output_width: int = 1080
    output_height: int = 1920
    fallback_fps: float = 30.0
    preview: bool = True
    roi_scale: float = 0.5
    min_target_iou: float = 0.01
    max_missed_frames: int = 90
    reacquire_after_frames: int = 12
    reacquire_max_distance_ratio: float = 0.25
    dead_zone_x: float = 130.0
    dead_zone_y: float = 180.0
    comfort_zone_x_ratio: float = 0.24
    comfort_zone_y_ratio: float = 0.30
    smooth_x: float = 0.045
    smooth_y: float = 0.035
    edge_rescue_x_smooth: float = 0.14
    horizontal_edge_margin_ratio: float = 0.16
    kf_process_noise: float = 0.025
    kf_measurement_noise: float = 0.18
    kf_lead_min: float = 0.2
    kf_lead_max: float = 0.8
    torso_scale: float = 3 # 整體zoom比例，數值越大，zoom out越多，數值越小，zoom in越多
    torso_ema_alpha: float = 0.10
    zoom_alpha_max: float = 0.08
    zoom_threshold: float = 0.08
    velocity_zoom_gain: float = 0.0008
    velocity_zoom_max: float = 0.07
    min_crop_ratio: float = 0.22
    crop_anchor_y: float = 0.38
    headroom_ratio: float = 0.20
    motion_bias_gain: float = 0.0008
    motion_bias_x_max: float = 0.07
    motion_bias_y_max: float = 0.0


@dataclass(frozen=True)
class SubjectMeasurement:
    cx: float
    cy: float
    torso_length: float
    head_y: float
    foot_y: float
    box: np.ndarray


KPT_L_SHOULDER = 5
KPT_R_SHOULDER = 6
KPT_L_HIP = 11
KPT_R_HIP = 12


def parse_args() -> TrackingConfig:
    parser = argparse.ArgumentParser(
        description="Track one person in a video and export a smoothed vertical crop."
    )
    parser.add_argument(
        "--input",
        help="Input video path. If omitted, the program will prompt for a filename beside the script.",
    )
    parser.add_argument(
        "--output",
        help="Output video path. Defaults to '<input name> - Output.mp4' beside the input.",
    )
    parser.add_argument("--model", default="yolo11n-pose.pt", help="YOLO pose model path.")
    parser.add_argument("--width", type=int, default=1080, help="Output width.")
    parser.add_argument("--height", type=int, default=1920, help="Output height.")
    parser.add_argument("--no-preview", action="store_true", help="Disable preview window.")
    parser.add_argument(
        "--torso-scale",
        type=float,
        default=2.55,
        help="Larger values zoom out more. Smaller values zoom in.",
    )
    parser.add_argument(
        "--velocity-zoom-gain",
        type=float,
        default=0.0005,
        help="How much fast motion increases zoom-out.",
    )
    parser.add_argument(
        "--velocity-zoom-max",
        type=float,
        default=0.04,
        help="Maximum extra zoom-out ratio caused by motion.",
    )
    parser.add_argument(
        "--headroom",
        type=float,
        default=0.20,
        help="Target empty space above the head as a crop-height ratio.",
    )
    parser.add_argument(
        "--min-crop-ratio",
        type=float,
        default=0.22,
        help="Minimum crop height as a ratio of source height. Smaller values zoom in more.",
    )
    parser.add_argument(
        "--max-missed-frames",
        type=int,
        default=90,
        help="Keep writing the last crop for this many frames after target loss.",
    )
    args = parser.parse_args()

    return TrackingConfig(
        input_video=Path(args.input) if args.input else None,
        output_video=Path(args.output) if args.output else None,
        model_path=Path(args.model),
        output_width=args.width,
        output_height=args.height,
        preview=not args.no_preview,
        torso_scale=args.torso_scale,
        velocity_zoom_gain=args.velocity_zoom_gain,
        velocity_zoom_max=args.velocity_zoom_max,
        headroom_ratio=args.headroom,
        min_crop_ratio=args.min_crop_ratio,
        max_missed_frames=args.max_missed_frames,
    )


def open_video(path: Path) -> tuple[cv2.VideoCapture, float, int, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open input video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or np.isnan(fps) or fps <= 0:
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError(f"Cannot read video size from: {path}")

    return cap, fps, width, height


def make_writer(path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open output writer: {path}")
    return writer


def add_source_audio(
    ffmpeg_path: str, video_path: Path, source_path: Path, duration: float
) -> None:
    temp_file = tempfile.NamedTemporaryFile(
        suffix=".mp4", prefix=f"{video_path.stem}-", dir=video_path.parent, delete=False
    )
    temp_path = Path(temp_file.name)
    temp_file.close()
    try:
        result = subprocess.run(
            [
                ffmpeg_path,
                "-y",
                "-i",
                str(video_path),
                "-i",
                str(source_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a?",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-t",
                str(duration),
                str(temp_path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg failed to add source audio:\n{result.stderr.strip()}")
        os.replace(temp_path, video_path)
    finally:
        temp_path.unlink(missing_ok=True)


def make_kalman_filter(config: TrackingConfig, dt: float = 1.0) -> cv2.KalmanFilter:
    kf = cv2.KalmanFilter(4, 2)
    kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
    kf.transitionMatrix = np.array(
        [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]],
        np.float32,
    )
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * config.kf_process_noise
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * config.kf_measurement_noise
    kf.errorCovPost = np.eye(4, dtype=np.float32)
    return kf


def reset_kalman_filter(kf: cv2.KalmanFilter, raw_cx: float, raw_cy: float) -> None:
    state = np.array([[np.float32(raw_cx)], [np.float32(raw_cy)], [0.0], [0.0]], dtype=np.float32)
    kf.statePre = state.copy()
    kf.statePost = state.copy()


def select_target_roi(frame: np.ndarray, scale: float) -> list[float] | None:
    frame_h, frame_w = frame.shape[:2]
    scale = min(scale, 1280 / frame_w, 720 / frame_h)
    preview = cv2.resize(frame, None, fx=scale, fy=scale)
    roi = cv2.selectROI("Select target, then press Enter/Space", preview, showCrosshair=True)
    cv2.destroyWindow("Select target, then press Enter/Space")

    rx, ry, rw, rh = roi
    if rw <= 0 or rh <= 0:
        return None

    return [rx / scale, ry / scale, (rx + rw) / scale, (ry + rh) / scale]


def box_iou(box_a: np.ndarray | list[float], box_b: np.ndarray | list[float]) -> float:
    x_a = max(float(box_a[0]), float(box_b[0]))
    y_a = max(float(box_a[1]), float(box_b[1]))
    x_b = min(float(box_a[2]), float(box_b[2]))
    y_b = min(float(box_a[3]), float(box_b[3]))

    inter = max(0.0, x_b - x_a) * max(0.0, y_b - y_a)
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def choose_target_id(boxes: np.ndarray, ids: np.ndarray, user_box: list[float], min_iou: float) -> int | None:
    best_iou = 0.0
    best_id = None
    for box, track_id in zip(boxes, ids):
        iou = box_iou(box, user_box)
        if iou > best_iou:
            best_iou = iou
            best_id = int(track_id)

    if best_id is None or best_iou < min_iou:
        return None
    return best_id


def box_center(box: np.ndarray) -> tuple[float, float]:
    return float((box[0] + box[2]) / 2), float((box[1] + box[3]) / 2)


def reacquire_target_id(
    boxes: np.ndarray,
    ids: np.ndarray,
    last_position: tuple[float, float] | None,
    frame_shape: tuple[int, int, int],
    max_distance_ratio: float,
) -> int | None:
    if last_position is None or len(boxes) == 0:
        return None

    frame_h, frame_w = frame_shape[:2]
    max_distance = np.hypot(frame_w, frame_h) * max_distance_ratio
    best_distance = float("inf")
    best_id = None

    for box, track_id in zip(boxes, ids):
        cx, cy = box_center(box)
        distance = float(np.hypot(cx - last_position[0], cy - last_position[1]))
        if distance < best_distance:
            best_distance = distance
            best_id = int(track_id)

    return best_id if best_distance <= max_distance else None


def get_target_measurement(result, target_idx: int, boxes: np.ndarray) -> SubjectMeasurement:
    raw_cx = raw_cy = torso_length = None
    box = boxes[target_idx]
    box_h = box[3] - box[1]
    head_y = float(box[1])
    foot_y = float(box[3])

    if result.keypoints is not None and result.keypoints.xy is not None:
        kpts = result.keypoints.xy.cpu().numpy()[target_idx]
        ls = kpts[KPT_L_SHOULDER]
        rs = kpts[KPT_R_SHOULDER]
        lh = kpts[KPT_L_HIP]
        rh = kpts[KPT_R_HIP]

        has_torso = np.all(np.array([ls[0], rs[0], lh[0], rh[0]]) > 0)
        if has_torso:
            shoulder_cx = (ls[0] + rs[0]) / 2
            shoulder_cy = (ls[1] + rs[1]) / 2
            hip_cx = (lh[0] + rh[0]) / 2
            hip_cy = (lh[1] + rh[1]) / 2

            raw_cx = (shoulder_cx + hip_cx) / 2
            raw_cy = shoulder_cy * 0.70 + hip_cy * 0.30
            visible_y = kpts[kpts[:, 1] > 0, 1]
            if len(visible_y) > 0:
                head_y = float(np.min(visible_y))
                foot_y = float(np.max(visible_y))

            torso_length = (
                abs(shoulder_cy - hip_cy) * 0.7 +
                box_h * 0.3
            )

    if raw_cx is None or raw_cy is None or torso_length is None:
        raw_cx = (box[0] + box[2]) / 2
        raw_cy = (box[1] + box[3]) / 2
        torso_length = box_h * 0.40

    return SubjectMeasurement(
        cx=float(raw_cx),
        cy=float(raw_cy),
        torso_length=float(torso_length),
        head_y=head_y,
        foot_y=foot_y,
        box=box,
    )


def predict_camera_target(
    kf: cv2.KalmanFilter,
    is_initialized: bool,
    raw_cx: float,
    raw_cy: float,
    config: TrackingConfig,
) -> tuple[float, float, float, float, float, bool]:
    measurement = np.array([[np.float32(raw_cx)], [np.float32(raw_cy)]])

    if not is_initialized:
        reset_kalman_filter(kf, raw_cx, raw_cy)
        return raw_cx, raw_cy, 0.0, 0.0, 0.0, True

    prediction = kf.predict()
    vx = float(prediction[2][0])
    vy = float(prediction[3][0])
    speed = np.hypot(vx, vy)
    lead = min(config.kf_lead_max, max(config.kf_lead_min, speed / 25))
    pred_cx = float(prediction[0][0]) + vx * lead
    pred_cy = float(prediction[1][0]) + vy * lead
    kf.correct(measurement)
    return pred_cx, pred_cy, vx, vy, speed, True


def move_camera_with_dead_zone(
    cam_cx: float | None,
    cam_cy: float | None,
    pred_cx: float,
    pred_cy: float,
    crop_h: float,
    config: TrackingConfig,
) -> tuple[float, float]:
    if cam_cx is None or cam_cy is None:
        return pred_cx, pred_cy

    crop_w = crop_h * (config.output_width / config.output_height)
    dead_zone_x = max(config.dead_zone_x, crop_w * config.comfort_zone_x_ratio)
    dead_zone_y = max(config.dead_zone_y, crop_h * config.comfort_zone_y_ratio)

    if pred_cx > cam_cx + dead_zone_x:
        target_cx = pred_cx - dead_zone_x
        cam_cx = cam_cx * (1.0 - config.smooth_x) + target_cx * config.smooth_x
    elif pred_cx < cam_cx - dead_zone_x:
        target_cx = pred_cx + dead_zone_x
        cam_cx = cam_cx * (1.0 - config.smooth_x) + target_cx * config.smooth_x

    if pred_cy > cam_cy + dead_zone_y:
        target_cy = pred_cy - dead_zone_y
        cam_cy = cam_cy * (1.0 - config.smooth_y) + target_cy * config.smooth_y
    elif pred_cy < cam_cy - dead_zone_y:
        target_cy = pred_cy + dead_zone_y
        cam_cy = cam_cy * (1.0 - config.smooth_y) + target_cy * config.smooth_y

    return cam_cx, cam_cy


def smooth_torso_length(current_torso: float | None, torso_length: float, config: TrackingConfig) -> float:
    if current_torso is None:
        return torso_length
    return current_torso * (1.0 - config.torso_ema_alpha) + torso_length * config.torso_ema_alpha


def smooth_crop_height(
    current_crop_h: float | None,
    torso_length: float,
    speed: float,
    frame_h: int,
    config: TrackingConfig,
) -> float:
    velocity_zoom = min(config.velocity_zoom_max, speed * config.velocity_zoom_gain)
    target_crop_h = torso_length * config.torso_scale * (1.0 + velocity_zoom)
    if current_crop_h is None:
        current_crop_h = target_crop_h
    else:
        diff_ratio = abs(target_crop_h - current_crop_h) / max(current_crop_h, 1.0)
        alpha = min(config.zoom_alpha_max, diff_ratio * 0.3) if diff_ratio > config.zoom_threshold else 0.0
        current_crop_h = alpha * target_crop_h + (1.0 - alpha) * current_crop_h

    return float(np.clip(current_crop_h, frame_h * config.min_crop_ratio, frame_h))


def apply_cinematic_framing(
    pred_cx: float,
    pred_cy: float,
    vx: float,
    vy: float,
    measurement: SubjectMeasurement,
    crop_h: float,
    config: TrackingConfig,
) -> tuple[float, float]:
    crop_w = crop_h * (config.output_width / config.output_height)

    horizontal_bias = np.clip(
        vx * config.motion_bias_gain,
        -config.motion_bias_x_max,
        config.motion_bias_x_max,
    ) * crop_w
    vertical_bias = np.clip(
        vy * config.motion_bias_gain,
        -config.motion_bias_y_max,
        config.motion_bias_y_max,
    ) * crop_h

    headroom_cam_y = measurement.head_y + crop_h * (config.crop_anchor_y - config.headroom_ratio)
    rule_of_thirds_cam_y = pred_cy
    framed_cy = headroom_cam_y * 0.94 + rule_of_thirds_cam_y * 0.06 + vertical_bias
    framed_cx = pred_cx + horizontal_bias

    return float(framed_cx), float(framed_cy)


def make_vertical_crop(
    frame: np.ndarray,
    cam_cx: float,
    cam_cy: float,
    crop_h: float,
    config: TrackingConfig,
) -> np.ndarray:
    frame_h, frame_w = frame.shape[:2]
    crop_h = int(np.clip(crop_h, 1, frame_h))
    crop_w = int(crop_h * (config.output_width / config.output_height))
    crop_w = int(np.clip(crop_w, 1, frame_w))

    left = int(np.clip(cam_cx - crop_w / 2, 0, frame_w - crop_w))
    top = int(np.clip(cam_cy - crop_h * config.crop_anchor_y, 0, frame_h - crop_h))

    crop = frame[top : top + crop_h, left : left + crop_w]
    return cv2.resize(crop, (config.output_width, config.output_height), interpolation=cv2.INTER_LINEAR)


def write_lost_target_frame(writer: cv2.VideoWriter, last_output: np.ndarray | None, frame: np.ndarray, config: TrackingConfig) -> None:
    if last_output is not None:
        writer.write(last_output)
        return

    frame_h, frame_w = frame.shape[:2]
    crop_h = frame_h
    crop_w = int(crop_h * (config.output_width / config.output_height))
    crop_w = min(crop_w, frame_w)
    left = (frame_w - crop_w) // 2
    crop = frame[0:crop_h, left : left + crop_w]
    writer.write(cv2.resize(crop, (config.output_width, config.output_height)))


def main() -> None:
    config = parse_args()
    input_video = config.input_video
    if input_video is None:
        filename = input("請輸入影片檔名（相對路徑以程式所在資料夾為基準）：").strip()
        if not filename:
            raise SystemExit("未輸入影片檔名，程式結束。")
        input_video = Path(filename)
        if not input_video.is_absolute():
            input_video = Path(__file__).resolve().parent / input_video
    if not input_video.is_file():
        raise SystemExit(f"找不到影片：{input_video}")

    output_video = config.output_video or input_video.with_name(
        f"{input_video.stem} - Output.mp4"
    )
    if input_video.resolve() == output_video.resolve():
        raise SystemExit("輸出影片不能與輸入影片相同，請指定其他輸出路徑。")
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        raise FileNotFoundError("找不到 FFmpeg，請安裝 FFmpeg 並將它加入 PATH，才能保留原影片音訊。")

    cap, fps, _, _ = open_video(input_video)
    cap.release()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(config.model_path))
    model.to(device)
    writer = make_writer(output_video, fps, config.output_width, config.output_height)
    kf = make_kalman_filter(config, dt=1.0 / fps)

    results = model.track(
        source=str(input_video),
        persist=True,
        classes=[0],
        tracker="bytetrack.yaml",
        stream=True,
        verbose=False,
    )

    target_id = None
    user_box = None
    is_kf_initialized = False
    cam_cx = cam_cy = None
    current_crop_h = None
    smoothed_torso_length = None
    last_output = None
    last_position = None
    missed_frames = 0
    written_frames = 0

    print("請在第一個畫面框選要追蹤的人，然後按 Enter 或 Space。按 Esc 可中止。")

    try:
        for frame_idx, result in enumerate(results):
            frame = result.orig_img
            if frame is None:
                continue

            if user_box is None:
                user_box = select_target_roi(frame, config.roi_scale)
                if user_box is None:
                    print("未選擇追蹤目標，程式結束。")
                    break

            if result.boxes is None or result.boxes.id is None:
                missed_frames += 1
                if missed_frames <= config.max_missed_frames:
                    write_lost_target_frame(writer, last_output, frame, config)
                    written_frames += 1
                continue

            ids = result.boxes.id.cpu().numpy().astype(int)
            boxes = result.boxes.xyxy.cpu().numpy()

            if target_id is None:
                target_id = choose_target_id(boxes, ids, user_box, config.min_target_iou)
                if target_id is None:
                    write_lost_target_frame(writer, last_output, frame, config)
                    written_frames += 1
                    continue
                print(f"已鎖定追蹤 ID: {target_id}")

            matches = np.where(ids == target_id)[0]
            if len(matches) == 0:
                missed_frames += 1
                if missed_frames >= config.reacquire_after_frames:
                    reacquired_id = reacquire_target_id(
                        boxes,
                        ids,
                        last_position,
                        frame.shape,
                        config.reacquire_max_distance_ratio,
                    )
                    if reacquired_id is not None:
                        target_id = reacquired_id
                        matches = np.where(ids == target_id)[0]
                        missed_frames = 0
                        is_kf_initialized = False
                        print(f"重新接回追蹤 ID: {target_id}")

                if len(matches) > 0:
                    target_idx = int(matches[0])
                else:
                    if missed_frames <= config.max_missed_frames:
                        write_lost_target_frame(writer, last_output, frame, config)
                        written_frames += 1
                    continue
            else:
                missed_frames = 0
                target_idx = int(matches[0])

            measurement = get_target_measurement(result, target_idx, boxes)
            last_position = (measurement.cx, measurement.cy)
            smoothed_torso_length = smooth_torso_length(smoothed_torso_length, measurement.torso_length, config)
            pred_cx, pred_cy, vx, vy, speed, is_kf_initialized = predict_camera_target(
                kf,
                is_kf_initialized,
                measurement.cx,
                measurement.cy,
                config,
            )
            current_crop_h = smooth_crop_height(current_crop_h, smoothed_torso_length, speed, frame.shape[0], config)
            framed_cx, framed_cy = apply_cinematic_framing(
                pred_cx,
                pred_cy,
                vx,
                vy,
                measurement,
                current_crop_h,
                config,
            )
            cam_cx, cam_cy = move_camera_with_dead_zone(
                cam_cx,
                cam_cy,
                framed_cx,
                framed_cy,
                current_crop_h,
                config,
            )

            output = make_vertical_crop(frame, cam_cx, cam_cy, current_crop_h, config)
            writer.write(output)
            last_output = output
            written_frames += 1

            if config.preview:
                cv2.imshow("Follow", cv2.resize(output, (360, 640)))
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    print("收到 Esc，中止處理。")
                    break
                if key in (ord("r"), ord("R")):
                    new_box = select_target_roi(frame, config.roi_scale)
                    if new_box is not None:
                        user_box = new_box
                        target_id = None
                        is_kf_initialized = False
                        cam_cx = cam_cy = None
                        current_crop_h = None
                        smoothed_torso_length = None
                        last_position = None
                        missed_frames = 0
                        print("已重新選擇追蹤目標。")
    finally:
        writer.release()
        cv2.destroyAllWindows()

    if written_frames > 0:
        add_source_audio(ffmpeg_path, output_video, input_video, written_frames / fps)

    print(f"完成，已輸出 {written_frames} 幀到: {output_video}")


if __name__ == "__main__":
    print("YOLO 追蹤程式開始。")
    main()
