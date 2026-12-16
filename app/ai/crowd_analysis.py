import json
from pathlib import Path
from collections import defaultdict

import cv2



# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

FRAME_DIR = BASE_DIR / "data" / "frames"
DETECTION_DIR = BASE_DIR / "data" / "detections"

# Initial thresholds. Calibrate for each camera scene.
LOW_CROWD_MAX = 5
MODERATE_CROWD_MAX = 15

# A change of this many detections between sampled frames
# produces a crowd-count-change indicator.
SIGNIFICANT_COUNT_CHANGE = 5


# ============================================================
# HELPERS
# ============================================================

def load_json(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required report not found: {path}"
        )

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_frame_dimensions(frame_result, frame_path=None):

    width = frame_result.get(
        "image_width",
        frame_result.get("frame_width")
    )

    height = frame_result.get(
        "image_height",
        frame_result.get("frame_height")
    )

    if width and height:
        return int(width), int(height)

    if frame_path and Path(frame_path).exists():

        image = cv2.imread(str(frame_path))

        if image is not None:
            image_height, image_width = image.shape[:2]

            return image_width, image_height

    return None, None


def classify_crowd_level(person_count):

    if person_count <= LOW_CROWD_MAX:
        return "low"

    if person_count <= MODERATE_CROWD_MAX:
        return "moderate"

    return "high"


# ============================================================
# MAIN CROWD ANALYSIS
# ============================================================

def analyze_crowd(video_id):

    tracking_file = (
        DETECTION_DIR / f"{video_id}_tracking.json"
    )

    tracking_data = load_json(tracking_file)

    frame_dir = FRAME_DIR / video_id

    frame_files = sorted(
        frame_dir.glob("frame_*.jpg")
    ) if frame_dir.exists() else []

    frame_lookup = {
        image.name: image for image in frame_files
    }

    frame_results = []

    previous_count = None

    total_person_detections = 0

    crowd_changes = []

    maximum_people_in_frame = 0

    for frame_index, frame_result in enumerate(
        tracking_data.get("frame_results", [])
    ):

        timestamp = frame_result.get(
            "timestamp_seconds", frame_index
        )

        detections = frame_result.get(
            "detections", []
        )

        # Count person detections in this frame.
        people = [
            detection
            for detection in detections
            if detection.get("class_name") == "person"
            and detection.get("bounding_box")
        ]

        person_count = len(people)

        total_person_detections += person_count

        maximum_people_in_frame = max(
            maximum_people_in_frame,
            person_count
        )

        # Find the corresponding image if dimensions
        # are not already available in the tracking report.
        frame_name = frame_result.get("frame_name")

        frame_path = (
            frame_lookup.get(frame_name)
            if frame_name
            else (
                frame_files[frame_index]
                if frame_index < len(frame_files)
                else None
            )
        )

        width, height = get_frame_dimensions(
            frame_result,
            frame_path
        )

        # Calculate approximate image-space occupancy.
        total_box_area = 0.0

        for person in people:

            box = person["bounding_box"]

            box_width = max(
                0.0, box["x2"] - box["x1"]
            )

            box_height = max(
                0.0, box["y2"] - box["y1"]
            )

            total_box_area += (
                box_width * box_height
            )

        if width and height:

            frame_area = width * height

            occupancy_ratio = min(
                total_box_area / frame_area,
                1.0
            )

            occupancy_percentage = round(
                occupancy_ratio * 100, 2
            )

        else:

            occupancy_ratio = None
            occupancy_percentage = None

        crowd_level = classify_crowd_level(
            person_count
        )

        indicators = []

        # Detect significant changes in detected people.
        if previous_count is not None:

            count_change = person_count - previous_count

            if abs(count_change) >= SIGNIFICANT_COUNT_CHANGE:

                change = {
                    "timestamp_seconds": timestamp,
                    "previous_count": previous_count,
                    "current_count": person_count,
                    "change": count_change,
                    "indicator": (
                        "significant_increase"
                        if count_change > 0
                        else "significant_decrease"
                    ),
                    "description": (
                        "The number of detected people changed "
                        "significantly between sampled frames."
                    ),
                    "review_required": True
                }

                crowd_changes.append(change)

                indicators.append(change)

        previous_count = person_count

        frame_results.append({
            "timestamp_seconds": timestamp,
            "people_detected": person_count,
            "crowd_level": crowd_level,
            "frame_width": width,
            "frame_height": height,
            "bounding_box_occupancy_percentage": (
                occupancy_percentage
            ),
            "indicators": indicators
        })

    # ========================================================
    # CROWD SUMMARY
    # ========================================================

    crowd_level_counts = defaultdict(int)

    for frame in frame_results:
        crowd_level_counts[frame["crowd_level"]] += 1

    report = {
        "video_id": video_id,
        "analysis_type": "frame_based_crowd_analysis",
        "frames_analysed": len(frame_results),
        "total_person_detections": total_person_detections,
        "maximum_people_detected_in_one_frame": (
            maximum_people_in_frame
        ),
        "average_people_detected_per_frame": round(
            total_person_detections / len(frame_results), 2
        ) if frame_results else 0,
        "crowd_level_frame_counts": dict(
            crowd_level_counts
        ),
        "significant_crowd_changes": crowd_changes,
        "crowd_change_count": len(crowd_changes),
        "settings": {
            "low_crowd_max_people": LOW_CROWD_MAX,
            "moderate_crowd_max_people": MODERATE_CROWD_MAX,
            "significant_count_change": SIGNIFICANT_COUNT_CHANGE
        },
        "frame_results": frame_results,
        "important_note": (
            "People counts are detections per frame, not unique "
            "individuals. Bounding-box occupancy is an approximate "
            "image-space measurement, not a physical crowd-density "
            "measurement. Crowd levels must be calibrated for "
            "each camera scene."
        )
    }

    # ========================================================
    # SAVE REPORT
    # ========================================================

    output_file = (
        DETECTION_DIR / f"{video_id}_crowd.json"
    )

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nCrowd analysis completed.")
    print(f"Frames analysed: {len(frame_results)}")
    print(
        "Maximum people detected in one frame: "
        f"{maximum_people_in_frame}"
    )
    print(f"Crowd changes: {len(crowd_changes)}")
    print(f"Report saved: {output_file}")

    return report