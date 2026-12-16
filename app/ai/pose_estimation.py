import json

import shutil
from pathlib import Path

import cv2
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

FRAME_DIR = BASE_DIR / "data" / "frames"
DETECTION_DIR = BASE_DIR / "data" / "detections"
MODEL_DIR = BASE_DIR / "models"

MODEL_NAME = "yolo11n-pose.pt"

CONFIDENCE = 0.35
IMAGE_SIZE = 640

COCO_KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle"
]

_model = None


# ============================================================
# MODEL LOADING
# ============================================================

def get_pose_model():
    global _model

    if _model is not None:
        return _model

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    local_model = MODEL_DIR / MODEL_NAME

    if local_model.exists():
        model_path = str(local_model)
    else:
        model_path = MODEL_NAME

    _model = YOLO(model_path)

    # Keep a local copy when the model was downloaded.
    if not local_model.exists():
        downloaded_path = Path(_model.ckpt_path) if hasattr(
            _model, "ckpt_path"
        ) else None

        if downloaded_path and downloaded_path.exists():
            try:
                shutil.copy2(downloaded_path, local_model)
            except OSError:
                pass

    return _model


# ============================================================
# FRAME PROCESSING
# ============================================================

def estimate_frame_pose(model, image_path, timestamp):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    height, width = image.shape[:2]

    results = model.predict(
        source=image,
        conf=CONFIDENCE,
        imgsz=IMAGE_SIZE,
        device="cpu",
        verbose=False
    )

    result = results[0]

    pose_detections = []

    if result.boxes is not None and result.keypoints is not None:

        boxes = result.boxes.xyxy.cpu().tolist()
        box_confidences = result.boxes.conf.cpu().tolist()
        keypoints_xy = result.keypoints.xy.cpu().tolist()

        if result.keypoints.conf is not None:
            keypoints_conf = result.keypoints.conf.cpu().tolist()
        else:
            keypoints_conf = [
                [0.0] * len(points) for points in keypoints_xy
            ]

        for box, box_conf, points, point_conf in zip(
            boxes,
            box_confidences,
            keypoints_xy,
            keypoints_conf
        ):

            keypoints = []

            for index, point in enumerate(points):

                name = (
                    COCO_KEYPOINT_NAMES[index]
                    if index < len(COCO_KEYPOINT_NAMES)
                    else f"keypoint_{index}"
                )

                confidence = (
                    float(point_conf[index])
                    if index < len(point_conf)
                    else 0.0
                )

                keypoints.append({
                    "name": name,
                    "x": round(float(point[0]), 2),
                    "y": round(float(point[1]), 2),
                    "confidence": round(confidence, 4)
                })

            pose_detections.append({
                "class_name": "person",
                "confidence": round(float(box_conf), 4),
                "bounding_box": {
                    "x1": round(float(box[0]), 2),
                    "y1": round(float(box[1]), 2),
                    "x2": round(float(box[2]), 2),
                    "y2": round(float(box[3]), 2)
                },
                "keypoints": keypoints
            })

    annotated = result.plot()

    return {
        "timestamp_seconds": float(timestamp),
        "image_width": width,
        "image_height": height,
        "people_detected": len(pose_detections),
        "pose_detections": pose_detections
    }, annotated


# ============================================================
# MAIN FUNCTION
# ============================================================

def estimate_video_poses(video_id, max_frames=1000):
    video_frame_dir = FRAME_DIR / video_id

    if not video_frame_dir.exists():
        raise FileNotFoundError(
            f"Extracted frames not found: {video_frame_dir}"
        )

    frame_files = sorted(
        video_frame_dir.glob("frame_*.jpg")
    )[:max_frames]

    if not frame_files:
        raise FileNotFoundError(
            f"No JPEG frames found in: {video_frame_dir}"
        )

    model = get_pose_model()

    output_dir = DETECTION_DIR / video_id / "pose_frames"
    output_dir.mkdir(parents=True, exist_ok=True)

    frame_results = []
    failed_frames = 0

    for frame_index, image_path in enumerate(frame_files):

        # Your current frame extraction uses approximately
        # one-second intervals. Frame numbering starts at 1.
        timestamp = float(frame_index)

        try:
            frame_data, annotated = estimate_frame_pose(
                model,
                image_path,
                timestamp
            )

            frame_data["frame_name"] = image_path.name

            frame_results.append(frame_data)

            output_path = output_dir / (
                image_path.stem + "_pose.jpg"
            )

            cv2.imwrite(str(output_path), annotated)

        except Exception as error:
            failed_frames += 1

            print(
                f"Pose processing failed for "
                f"{image_path.name}: {error}"
            )

        if (frame_index + 1) % 10 == 0:
            print(
                f"Pose progress: {frame_index + 1}/"
                f"{len(frame_files)} frames"
            )

    report = {
        "video_id": video_id,
        "analysis_type": "human_pose_estimation",
        "model": MODEL_NAME,
        "device": "cpu",
        "frames_requested": len(frame_files),
        "frames_processed": len(frame_results),
        "frames_failed": failed_frames,
        "total_pose_detections": sum(
            frame["people_detected"] for frame in frame_results
        ),
        "frame_results": frame_results
    }

    output_file = (
        DETECTION_DIR / f"{video_id}_pose.json"
    )

    DETECTION_DIR.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nPose estimation completed.")
    print(f"Frames processed: {len(frame_results)}")
    print(f"Frames failed: {failed_frames}")
    print(f"Report saved: {output_file}")

    return report
