from pathlib import Path
import cv2
from ultralytics import YOLO

# Project directories
BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "models"
DETECTION_DIR = BASE_DIR / "data" / "detections"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
DETECTION_DIR.mkdir(parents=True, exist_ok=True)

# Lightweight pretrained model
MODEL_NAME = "yolo11n.pt"
MODEL_PATH = MODEL_DIR / MODEL_NAME

# Load the model only when detection is requested.
_model = None


def get_model():
    global _model

    if _model is None:
        if MODEL_PATH.exists():
            print("Loading local YOLO model...")
            _model = YOLO(str(MODEL_PATH))
        else:
            print("Downloading YOLO11n model...")
            _model = YOLO(MODEL_NAME)

            # Keep a local copy inside Sentinel.
            downloaded_path = Path(_model.ckpt_path)

            if downloaded_path.is_file():
                if downloaded_path.resolve() != MODEL_PATH.resolve():
                    import shutil
                    shutil.copy2(downloaded_path, MODEL_PATH)

        _model.to("cpu")
        print("YOLO model loaded successfully.")

    return _model


def detect_image(image_path: str, confidence: float = 0.35):
    """
    Detect objects in a single image.

    Returns detected object names, confidence scores,
    bounding boxes and the annotated image location.
    """

    image_path = Path(image_path).resolve()

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    if image_path.suffix.lower() not in {
        ".jpg", ".jpeg", ".png", ".bmp", ".webp"
    }:
        raise ValueError("Unsupported image format.")

    if not 0.0 < confidence < 1.0:
        raise ValueError("Confidence must be between 0 and 1.")

    model = get_model()

    results = model.predict(
        source=str(image_path),
        device="cpu",
        imgsz=640,
        conf=confidence,
        verbose=False
    )

    result = results[0]
    detections = []

    for box in result.boxes:
        class_id = int(box.cls.item())
        class_name = result.names[class_id]
        score = float(box.conf.item())

        x1, y1, x2, y2 = [
            round(float(value), 2)
            for value in box.xyxy[0].tolist()
        ]

        detections.append({
            "class_id": class_id,
            "class_name": class_name,
            "confidence": round(score, 4),
            "bounding_box": {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2
            }
        })

    # Generate an annotated image.
    annotated_image = result.plot()

    output_path = DETECTION_DIR / f"{image_path.stem}_detected.jpg"

    if not cv2.imwrite(str(output_path), annotated_image):
        raise RuntimeError("Could not save annotated image.")

    return {
        "image": image_path.name,
        "model": MODEL_NAME,
        "device": "cpu",
        "total_detections": len(detections),
        "detections": detections,
        "annotated_image": str(output_path.relative_to(BASE_DIR))
    }
