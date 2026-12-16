
import json
from pathlib import Path
from collections import defaultdict


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DETECTION_DIR = BASE_DIR / "data" / "detections"

MIN_KEYPOINT_CONFIDENCE = 0.30

MIN_ARM_HEIGHT_RATIO = 0.08

HORIZONTAL_ASPECT_RATIO = 1.15

CLOSE_PROXIMITY_RATIO = 0.50


# ============================================================
# FILE HELPERS
# ============================================================

def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Required report not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def box_center(box):
    return (
        (box["x1"] + box["x2"]) / 2,
        (box["y1"] + box["y2"]) / 2
    )


def box_dimensions(box):
    width = max(0.0, box["x2"] - box["x1"])
    height = max(0.0, box["y2"] - box["y1"])

    return width, height


def intersection_over_union(box_a, box_b):
    x1 = max(box_a["x1"], box_b["x1"])
    y1 = max(box_a["y1"], box_b["y1"])
    x2 = min(box_a["x2"], box_b["x2"])
    y2 = min(box_a["y2"], box_b["y2"])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = (
        max(0, box_a["x2"] - box_a["x1"])
        * max(0, box_a["y2"] - box_a["y1"])
    )

    area_b = (
        max(0, box_b["x2"] - box_b["x1"])
        * max(0, box_b["y2"] - box_b["y1"])
    )

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# ============================================================
# TRACK ASSOCIATION
# ============================================================

def associate_pose_with_tracks(pose_box, track_detections):
    best_track_id = None
    best_iou = 0.0

    for detection in track_detections:

        track_id = detection.get("track_id")
        track_box = detection.get("bounding_box")

        if track_id is None or not track_box:
            continue

        score = intersection_over_union(
            pose_box,
            track_box
        )

        if score > best_iou:
            best_iou = score
            best_track_id = track_id

    if best_iou < 0.20:
        return None

    return best_track_id


# ============================================================
# POSE INDICATORS
# ============================================================

def get_keypoint_map(keypoints):
    return {
        point["name"]: point
        for point in keypoints
    }


def is_visible(point):
    return (
        point is not None
        and point.get("confidence", 0)
        >= MIN_KEYPOINT_CONFIDENCE
    )


def detect_raised_arms(keypoints, box_height):
    points = get_keypoint_map(keypoints)

    raised_arms = []

    for side in ("left", "right"):

        shoulder = points.get(f"{side}_shoulder")
        wrist = points.get(f"{side}_wrist")

        if not is_visible(shoulder) or not is_visible(wrist):
            continue

        vertical_difference = shoulder["y"] - wrist["y"]

        if vertical_difference > (
            box_height * MIN_ARM_HEIGHT_RATIO
        ):
            raised_arms.append(side)

    return raised_arms


def detect_horizontal_posture(box):
    width, height = box_dimensions(box)

    if height <= 0:
        return False

    return (
        width / height >= HORIZONTAL_ASPECT_RATIO
    )


# ============================================================
# CLOSE PROXIMITY ANALYSIS
# ============================================================

def find_close_pairs(detections):
    pairs = []

    people = [
        detection
        for detection in detections
        if detection.get("class_name") == "person"
        and detection.get("track_id") is not None
        and detection.get("bounding_box")
    ]

    for index, person_a in enumerate(people):

        box_a = person_a["bounding_box"]

        center_a = box_center(box_a)

        width_a, height_a = box_dimensions(box_a)

        scale_a = max(width_a, height_a, 1.0)

        for person_b in people[index + 1:]:

            box_b = person_b["bounding_box"]

            center_b = box_center(box_b)

            width_b, height_b = box_dimensions(box_b)

            scale_b = max(width_b, height_b, 1.0)

            distance = (
                (center_a[0] - center_b[0]) ** 2
                + (center_a[1] - center_b[1]) ** 2
            ) ** 0.5

            reference_size = (scale_a + scale_b) / 2

            if distance <= (
                reference_size * CLOSE_PROXIMITY_RATIO
            ):

                pairs.append({
                    "track_id_a": person_a["track_id"],
                    "track_id_b": person_b["track_id"],
                    "center_distance_pixels": round(distance, 2),
                    "indicator": "close_proximity",
                    "description": (
                        "Two tracked people are close together. "
                        "This does not establish physical conflict."
                    ),
                    "review_required": True
                })

    return pairs


# ============================================================
# MAIN ACTION ANALYSIS
# ============================================================

def analyze_actions(video_id):

    pose_file = DETECTION_DIR / f"{video_id}_pose.json"

    tracking_file = (
        DETECTION_DIR / f"{video_id}_tracking.json"
    )

    behaviour_file = (
        DETECTION_DIR / f"{video_id}_behaviour.json"
    )

    pose_data = load_json(pose_file)
    tracking_data = load_json(tracking_file)
    behaviour_data = load_json(behaviour_file)

    tracking_frames = {
        float(frame["timestamp_seconds"]): frame
        for frame in tracking_data.get("frame_results", [])
        if frame.get("timestamp_seconds") is not None
    }

    # Index existing behaviour indicators by track ID.
    behaviour_by_track = defaultdict(list)

    for event in behaviour_data.get("candidate_events", []):

        behaviour_by_track[event["track_id"]].append(event)

    action_events = []

    frame_results = []

    for pose_frame in pose_data.get("frame_results", []):

        timestamp = float(
            pose_frame["timestamp_seconds"]
        )

        tracking_frame = tracking_frames.get(timestamp, {})

        track_detections = tracking_frame.get(
            "detections", []
        )

        frame_events = []

        # Analyse individual poses.
        for pose_detection in pose_frame.get(
            "pose_detections", []
        ):

            box = pose_detection["bounding_box"]

            keypoints = pose_detection["keypoints"]

            _, box_height = box_dimensions(box)

            track_id = associate_pose_with_tracks(
                box,
                track_detections
            )

            raised_arms = detect_raised_arms(
                keypoints,
                box_height
            )

            if raised_arms:

                frame_events.append({
                    "track_id": track_id,
                    "event_type": "raised_arm_posture",
                    "timestamp_seconds": timestamp,
                    "raised_arms": raised_arms,
                    "description": (
                        "One or both wrists appear above "
                        "their corresponding shoulders."
                    ),
                    "review_required": True
                })

            if detect_horizontal_posture(box):

                frame_events.append({
                    "track_id": track_id,
                    "event_type": "possible_horizontal_posture",
                    "timestamp_seconds": timestamp,
                    "description": (
                        "The detected body bounding box is "
                        "wider than it is tall. This may reflect "
                        "a horizontal posture but needs visual review."
                    ),
                    "review_required": True
                })

        # Include movement indicators from behaviour analysis.
        for track_id, events in behaviour_by_track.items():

            for event in events:

                event_type = event.get("event_type")

                event_timestamp = event.get(
                    "timestamp_seconds"
                )

                if event_timestamp is None:
                    continue

                if abs(
                    float(event_timestamp) - timestamp
                ) > 0.01:
                    continue

                if event_type in (
                    "rapid_movement",
                    "sudden_acceleration"
                ):

                    frame_events.append({
                        "track_id": track_id,
                        "event_type": event_type,
                        "timestamp_seconds": timestamp,
                        "description": (
                            "Movement indicator inherited from "
                            "behaviour analysis."
                        ),
                        "review_required": True
                    })

        # Identify close proximity between tracked people.
        proximity_events = find_close_pairs(
            track_detections
        )

        for event in proximity_events:
            event["timestamp_seconds"] = timestamp
            frame_events.append(event)

        action_events.extend(frame_events)

        frame_results.append({
            "timestamp_seconds": timestamp,
            "action_indicators": frame_events,
            "indicator_count": len(frame_events)
        })

    report = {
        "video_id": video_id,
        "analysis_type": "pose_and_motion_action_indicators",
        "frames_analysed": len(frame_results),
        "candidate_events_count": len(action_events),
        "candidate_events": action_events,
        "frame_results": frame_results,
        "important_note": (
            "These are posture and movement indicators, "
            "not confirmed actions or proof of threats. "
            "Human review is required."
        )
    }

    output_file = (
        DETECTION_DIR / f"{video_id}_actions.json"
    )

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nAction analysis completed.")
    print(f"Frames analysed: {len(frame_results)}")
    print(f"Candidate indicators: {len(action_events)}")
    print(f"Report saved: {output_file}")

    return report
