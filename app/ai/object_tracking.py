from pathlib import Path
import json
from collections import defaultdict

import cv2
from ultralytics import YOLO

from app.ai.object_detection import MODEL_PATH, MODEL_NAME


BASE_DIR = Path(__file__).resolve().parents[2]
FRAME_DIR = BASE_DIR / "data" / "frames"
DETECTION_DIR = BASE_DIR / "data" / "detections"


def track_video_objects(
    video_id: str,
    confidence: float = 0.35,
    max_frames: int = 1000
):
    video_folder = FRAME_DIR / video_id

    if not video_folder.is_dir():
        raise FileNotFoundError("Video frames were not found.")

    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1.")

    if not 1 <= max_frames <= 1000:
        raise ValueError("max_frames must be between 1 and 1000.")

    frame_paths = sorted(video_folder.glob("frame_*.jpg"))

    if not frame_paths:
        raise ValueError("No frames were found.")

    frame_paths = frame_paths[:max_frames]

    if not MODEL_PATH.is_file():
        raise FileNotFoundError("Local YOLO model was not found.")

    # Create a fresh model instance for a clean tracking session.
    model = YOLO(str(MODEL_PATH))
    model.to("cpu")

    output_dir = DETECTION_DIR / video_id / "tracked_frames"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Read actual timestamps from the frame extraction report.
    metadata_path = video_folder / "frames.json"
    frame_metadata = {}

    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        frame_metadata = {
            item["filename"]: item["timestamp_seconds"]
            for item in metadata.get("frames", [])
        }

    tracks = defaultdict(lambda: {
        "class_name": None,
        "frames_seen": 0,
        "timestamps": []
    })

    frame_results = []
    errors = []

    print(f"Starting object tracking on {len(frame_paths)} frames...")

    for index, frame_path in enumerate(frame_paths, start=1):
        try:
            results = model.track(
                source=str(frame_path),
                persist=True,
                tracker="bytetrack.yaml",
                device="cpu",
                imgsz=640,
                conf=confidence,
                verbose=False
            )

            result = results[0]
            frame_detections = []
            timestamp = frame_metadata.get(frame_path.name)

            if result.boxes is not None and result.boxes.id is not None:
                boxes = result.boxes

                track_ids = boxes.id.int().cpu().tolist()
                classes = boxes.cls.int().cpu().tolist()
                scores = boxes.conf.cpu().tolist()
                coordinates = boxes.xyxy.cpu().tolist()

                for track_id, class_id, score, coords in zip(
                    track_ids, classes, scores, coordinates
                ):
                    class_name = result.names[class_id]

                    detection = {
                        "track_id": track_id,
                        "class_id": class_id,
                        "class_name": class_name,
                        "confidence": round(float(score), 4),
                        "bounding_box": {
                            "x1": round(float(coords[0]), 2),
                            "y1": round(float(coords[1]), 2),
                            "x2": round(float(coords[2]), 2),
                            "y2": round(float(coords[3]), 2)
                        }
                    }

                    frame_detections.append(detection)

                    tracks[track_id]["class_name"] = class_name
                    tracks[track_id]["frames_seen"] += 1

                    if timestamp is not None:
                        tracks[track_id]["timestamps"].append(timestamp)

            # Save the frame with tracking annotations.
            annotated = result.plot()
            output_path = output_dir / frame_path.name

            if not cv2.imwrite(str(output_path), annotated):
                raise RuntimeError("Could not save tracked frame.")

            frame_results.append({
                "frame": frame_path.name,
                "timestamp_seconds": timestamp,
                "detections": frame_detections
            })

        except Exception as error:
            errors.append({
                "frame": frame_path.name,
                "error": str(error)
            })

        if index % 10 == 0 or index == len(frame_paths):
            print(f"Processed {index}/{len(frame_paths)} frames")

    tracked_objects = [
        {
            "track_id": track_id,
            "class_name": details["class_name"],
            "frames_seen": details["frames_seen"],
            "first_seen_seconds": (
                min(details["timestamps"])
                if details["timestamps"] else None
            ),
            "last_seen_seconds": (
                max(details["timestamps"])
                if details["timestamps"] else None
            )
        }
        for track_id, details in sorted(tracks.items())
    ]

    report = {
        "video_id": video_id,
        "model": MODEL_NAME,
        "tracker": "ByteTrack",
        "device": "cpu",
        "frames_requested": len(frame_paths),
        "frames_processed": len(frame_paths) - len(errors),
        "frames_failed": len(errors),
        "unique_track_ids": len(tracked_objects),
        "tracked_objects": tracked_objects,
        "frame_results": frame_results,
        "errors": errors
    }

    report_path = DETECTION_DIR / f"{video_id}_tracking.json"

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nObject tracking completed.")
    print(f"Tracking report: {report_path}")
    print(f"Unique tracking IDs: {len(tracked_objects)}")

    return report

