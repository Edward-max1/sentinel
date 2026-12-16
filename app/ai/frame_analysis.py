from pathlib import Path
import json
from collections import Counter



from app.ai.object_detection import detect_image

BASE_DIR = Path(__file__).resolve().parents[2]
FRAME_DIR = BASE_DIR / "data" / "frames"
DETECTION_DIR = BASE_DIR / "data" / "detections"


def analyze_video_frames(
    video_id: str,
    confidence: float = 0.35,
    max_frames: int = 1000
):
    video_folder = FRAME_DIR / video_id

    if not video_folder.is_dir():
        raise FileNotFoundError("Extracted video frames were not found.")

    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1.")

    if not 1 <= max_frames <= 1000:
        raise ValueError("max_frames must be between 1 and 1000.")

    frame_paths = sorted(video_folder.glob("frame_*.jpg"))

    if not frame_paths:
        raise ValueError("No extracted frames were found.")

    frame_paths = frame_paths[:max_frames]

    DETECTION_DIR.mkdir(parents=True, exist_ok=True)

    all_detections = []
    object_counts = Counter()
    errors = []

    total_frames = len(frame_paths)

    print(f"Starting analysis of {total_frames} frames...")

    for index, frame_path in enumerate(frame_paths, start=1):
        try:
            result = detect_image(
                image_path=str(frame_path),
                confidence=confidence
            )

            frame_detections = result["detections"]

            for detection in frame_detections:
                object_counts[detection["class_name"]] += 1

                all_detections.append({
                    "frame": frame_path.name,
                    "timestamp_frame_index": index,
                    **detection
                })

            if index % 10 == 0 or index == total_frames:
                print(f"Processed {index}/{total_frames} frames")

        except Exception as error:
            errors.append({
                "frame": frame_path.name,
                "error": str(error)
            })

    report = {
        "video_id": video_id,
        "model": "yolo11n.pt",
        "processing_device": "cpu",
        "frames_requested": total_frames,
        "frames_processed": total_frames - len(errors),
        "frames_failed": len(errors),
        "total_detections": len(all_detections),
        "object_frequency": dict(object_counts),
        "detections": all_detections,
        "errors": errors
    }

    report_path = DETECTION_DIR / f"{video_id}_analysis.json"

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nVideo analysis completed.")
    print(f"Report saved to: {report_path}")

    return report
