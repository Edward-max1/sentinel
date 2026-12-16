
from pathlib import Path
import json
import math
import uuid

import cv2


BASE_DIR = Path(__file__).resolve().parents[2]

VIDEO_DIR = BASE_DIR / "data" / "videos"
FRAME_DIR = BASE_DIR / "data" / "frames"

FRAME_DIR.mkdir(parents=True, exist_ok=True)


def analyze_video_file(
    video_id: str,
    interval_seconds: float = 1.0,
    max_frames: int = 300
):
    """Extract selected frames from an uploaded video."""

    # Validate UUID
    try:
        video_id = str(uuid.UUID(video_id))
    except (ValueError, TypeError, AttributeError):
        raise ValueError("Invalid video ID.")

    if not 0.1 <= interval_seconds <= 60:
        raise ValueError("Interval must be between 0.1 and 60 seconds.")

    if not 1 <= max_frames <= 1000:
        raise ValueError("Maximum frames must be between 1 and 1000.")

    metadata_path = VIDEO_DIR / f"{video_id}.json"

    if not metadata_path.exists():
        raise FileNotFoundError("Uploaded video not found.")

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    stored_name = metadata.get("stored_filename")

    if not stored_name or Path(stored_name).name != stored_name:
        raise ValueError("Invalid stored video filename.")

    video_path = VIDEO_DIR / stored_name

    if not video_path.is_file():
        raise FileNotFoundError("Video file is missing.")

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise ValueError("OpenCV could not open this video.")

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        total_frames = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if fps <= 0 or total_frames <= 0:
            raise ValueError("Invalid video properties.")

        duration = total_frames / fps

        step = max(1, int(round(fps * interval_seconds)))

        estimated_samples = math.ceil(total_frames / step)

        if estimated_samples > max_frames:
            step = math.ceil(total_frames / max_frames)

        output_dir = FRAME_DIR / video_id
        output_dir.mkdir(parents=True, exist_ok=True)

        extracted_frames = []

        frame_number = 0
        saved_count = 0

        while frame_number < total_frames and saved_count < max_frames:

            capture.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_number
            )

            success, frame = capture.read()

            if not success:
                break

            filename = f"frame_{saved_count + 1:06d}.jpg"
            frame_path = output_dir / filename

            saved = cv2.imwrite(
                str(frame_path),
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 85]
            )

            if not saved:
                raise RuntimeError(f"Could not save {filename}")

            extracted_frames.append({
                "frame_number": frame_number,
                "timestamp_seconds": round(frame_number / fps, 3),
                "filename": filename,
                "relative_path": str(
                    frame_path.relative_to(BASE_DIR)
                )
            })

            saved_count += 1
            frame_number += step

        if not extracted_frames:
            raise ValueError("No frames could be extracted.")

        result = {
            "video_id": video_id,
            "original_filename": metadata["original_filename"],
            "video_properties": {
                "width": width,
                "height": height,
                "fps": round(fps, 3),
                "total_frames": total_frames,
                "duration_seconds": round(duration, 3)
            },
            "processing": {
                "requested_interval_seconds": interval_seconds,
                "actual_frame_step": step,
                "extracted_frames": len(extracted_frames),
                "status": "completed"
            },
            "frames": extracted_frames
        }

        result_path = output_dir / "frames.json"

        result_path.write_text(
            json.dumps(result, indent=4),
            encoding="utf-8"
        )

        return result

    finally:
        capture.release()
