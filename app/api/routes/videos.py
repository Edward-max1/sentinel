from fastapi import Query
from app.video.processor import analyze_video_file

from pathlib import Path
from uuid import uuid4
import json

from fastapi import APIRouter, UploadFile, File, HTTPException

router = APIRouter(
    prefix="/api/videos",
    tags=["videos"]
)


# Project storage directory
BASE_DIR = Path(__file__).resolve().parents[3]
VIDEO_DIR = BASE_DIR / "data" / "videos"

# Create storage directory if it does not exist
VIDEO_DIR.mkdir(parents=True, exist_ok=True)

# Initial upload restrictions
ALLOWED_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".webm"
}

MAX_FILE_SIZE = 500 * 1024 * 1024  # 500 MB
CHUNK_SIZE = 1024 * 1024  # 1 MB


@router.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    """
    Upload a video and store it locally.
    """

    original_name = Path(file.filename or "").name
    extension = Path(original_name).suffix.lower()

    if not original_name or extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload MP4, AVI, MOV, MKV or WEBM."
        )

    video_id = str(uuid4())
    stored_name = f"{video_id}{extension}"

    final_path = VIDEO_DIR / stored_name
    temporary_path = VIDEO_DIR / f"{video_id}.part"
    metadata_path = VIDEO_DIR / f"{video_id}.json"

    total_size = 0

    try:
        with temporary_path.open("wb") as video_file:
            while True:
                chunk = await file.read(CHUNK_SIZE)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="Video exceeds the 500 MB upload limit."
                    )

                video_file.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is empty."
            )

        temporary_path.replace(final_path)

        metadata = {
            "video_id": video_id,
            "original_filename": original_name,
            "stored_filename": stored_name,
            "file_size_bytes": total_size,
            "status": "uploaded"
        }

        metadata_path.write_text(
            json.dumps(metadata, indent=4),
            encoding="utf-8"
        )

        return {
            "message": "Video uploaded successfully.",
            **metadata
        }

    except HTTPException:
        temporary_path.unlink(missing_ok=True)
        final_path.unlink(missing_ok=True)
        metadata_path.unlink(missing_ok=True)
        raise

    except Exception as error:
        temporary_path.unlink(missing_ok=True)
        final_path.unlink(missing_ok=True)
        metadata_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail=f"Video upload failed: {str(error)}"
        )

    finally:
        await file.close()


@router.get("/")
async def list_videos():
    """
    Return the videos already uploaded.
    """

    videos = []

    for metadata_file in VIDEO_DIR.glob("*.json"):
        try:
            metadata = json.loads(
                metadata_file.read_text(encoding="utf-8")
            )
            videos.append(metadata)
        except (json.JSONDecodeError, OSError):
            continue

    return {
        "total_videos": len(videos),
        "videos": videos
    }


@router.get("/{video_id}")
async def get_video(video_id: str):
    """
    Retrieve metadata for one uploaded video.
    """

    if not video_id or any(
        character not in "0123456789abcdef-"
        for character in video_id.lower()
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid video ID."
        )

    metadata_path = VIDEO_DIR / f"{video_id}.json"

    if not metadata_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Video not found."
        )

    return json.loads(metadata_path.read_text(encoding="utf-8"))



@router.post("/{video_id}/process")
async def process_uploaded_video(
    video_id: str,
    interval_seconds: float = Query(default=1.0, ge=0.1, le=60),
    max_frames: int = Query(default=300, ge=1, le=1000)
):
    """
    Extract frames from an uploaded video.
    """

    try:
        result = analyze_video_file(
            video_id=video_id,
            interval_seconds=interval_seconds,
            max_frames=max_frames
        )

        return {
            "message": "Video processing completed successfully.",
            **result
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Video processing failed: {str(error)}"
        )
