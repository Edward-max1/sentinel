
import json
import math
from pathlib import Path
from collections import defaultdict


# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DETECTION_DIR = BASE_DIR / "data" / "detections"


# ============================================================
# BEHAVIOUR ANALYSIS SETTINGS
# ============================================================

RAPID_SPEED_THRESHOLD = 80.0

LOW_SPEED_THRESHOLD = 2.0

ACCELERATION_THRESHOLD = 40.0

MIN_OBSERVATIONS = 3

MIN_INACTIVITY_SECONDS = 10.0

MAX_OBSERVATION_GAP = 2.0


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def calculate_center(bounding_box):
    """
    Calculate the centre point of an object's bounding box.
    """

    x1 = bounding_box["x1"]
    y1 = bounding_box["y1"]
    x2 = bounding_box["x2"]
    y2 = bounding_box["y2"]

    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    return center_x, center_y


def load_tracking_report(video_id):
    """
    Load the object tracking JSON report.
    """

    tracking_file = DETECTION_DIR / f"{video_id}_tracking.json"

    if not tracking_file.exists():
        raise FileNotFoundError(
            f"Tracking report not found: {tracking_file}"
        )

    with open(tracking_file, "r", encoding="utf-8") as file:
        return json.load(file)


# ============================================================
# MAIN BEHAVIOUR ANALYSIS FUNCTION
# ============================================================

def analyze_behaviour(video_id):
    """
    Analyse tracked object movement and identify possible
    behaviour indicators.

    Important:
    These indicators are not proof of a threat.
    Human review is required before taking action.
    """

    tracking_data = load_tracking_report(video_id)

    # Group observations by tracking ID.
    tracks = defaultdict(list)

    frame_results = tracking_data.get("frame_results", [])

    for frame_result in frame_results:

        timestamp = frame_result.get("timestamp_seconds")

        if timestamp is None:
            continue

        detections = frame_result.get("detections", [])

        for detection in detections:

            track_id = detection.get("track_id")

            bounding_box = detection.get("bounding_box")

            if track_id is None or not bounding_box:
                continue

            try:
                center_x, center_y = calculate_center(bounding_box)
                timestamp = float(timestamp)

            except (KeyError, TypeError, ValueError):
                continue

            tracks[track_id].append({
                "timestamp": timestamp,
                "x": center_x,
                "y": center_y,
                "class_name": detection.get(
                    "class_name", "unknown"
                )
            })

    # ========================================================
    # ANALYSE EACH TRACK
    # ========================================================

    movement_results = []

    all_candidate_events = []

    for track_id, observations in tracks.items():

        observations.sort(
            key=lambda item: item["timestamp"]
        )

        observation_count = len(observations)

        if observation_count < MIN_OBSERVATIONS:

            movement_results.append({
                "track_id": track_id,
                "class_name": observations[0]["class_name"],
                "observations": observation_count,
                "status": "insufficient_observations",
                "candidate_events": []
            })

            continue

        speeds = []

        observation_gaps = []

        candidate_events = []

        # Track continuous periods of low movement.
        inactivity_duration = 0.0
        inactivity_start = None

        # ====================================================
        # CALCULATE MOVEMENT BETWEEN CONSECUTIVE OBSERVATIONS
        # ====================================================

        for previous, current in zip(
            observations,
            observations[1:]
        ):

            elapsed = (
                current["timestamp"] - previous["timestamp"]
            )

            if elapsed <= 0:
                continue

            dx = current["x"] - previous["x"]
            dy = current["y"] - previous["y"]

            # Record large gaps but do not calculate movement
            # across them.
            if elapsed > MAX_OBSERVATION_GAP:

                observation_gaps.append({
                    "from_seconds": previous["timestamp"],
                    "to_seconds": current["timestamp"],
                    "gap_seconds": elapsed
                })

                # A large gap breaks continuous inactivity.
                if inactivity_duration >= MIN_INACTIVITY_SECONDS:

                    event = {
                        "track_id": track_id,
                        "event_type": "prolonged_low_movement",
                        "start_seconds": inactivity_start,
                        "end_seconds": previous["timestamp"],
                        "duration_seconds": inactivity_duration,
                        "description": (
                            "The tracked object showed very little "
                            "movement for a sustained period."
                        ),
                        "review_required": True
                    }

                    candidate_events.append(event)
                    all_candidate_events.append(event)

                inactivity_duration = 0.0
                inactivity_start = None

                continue

            # Calculate pixel distance.
            distance = math.hypot(dx, dy)

            # Calculate speed in pixels per second.
            speed = distance / elapsed

            speeds.append({
                "timestamp": current["timestamp"],
                "speed": speed,
                "elapsed": elapsed
            })

            # =================================================
            # RAPID MOVEMENT DETECTION
            # =================================================

            if speed >= RAPID_SPEED_THRESHOLD:

                event = {
                    "track_id": track_id,
                    "event_type": "rapid_movement",
                    "timestamp_seconds": current["timestamp"],
                    "speed_pixels_per_second": round(speed, 2),
                    "description": (
                        "The tracked object showed rapid movement."
                    ),
                    "review_required": True
                }

                candidate_events.append(event)
                all_candidate_events.append(event)

            # =================================================
            # PROLONGED LOW MOVEMENT DETECTION
            # =================================================

            if speed <= LOW_SPEED_THRESHOLD:

                if inactivity_start is None:
                    inactivity_start = previous["timestamp"]

                inactivity_duration += elapsed

            else:

                # End the low-movement period.
                if inactivity_duration >= MIN_INACTIVITY_SECONDS:

                    event = {
                        "track_id": track_id,
                        "event_type": "prolonged_low_movement",
                        "start_seconds": inactivity_start,
                        "end_seconds": previous["timestamp"],
                        "duration_seconds": round(
                            inactivity_duration, 2
                        ),
                        "description": (
                            "The tracked object showed very little "
                            "movement for a sustained period."
                        ),
                        "review_required": True
                    }

                    candidate_events.append(event)
                    all_candidate_events.append(event)

                inactivity_duration = 0.0
                inactivity_start = None

        # ====================================================
        # CHECK WHETHER INACTIVITY CONTINUES TO THE LAST FRAME
        # ====================================================

        if inactivity_duration >= MIN_INACTIVITY_SECONDS:

            event = {
                "track_id": track_id,
                "event_type": "prolonged_low_movement",
                "start_seconds": inactivity_start,
                "end_seconds": observations[-1]["timestamp"],
                "duration_seconds": round(
                    inactivity_duration, 2
                ),
                "description": (
                    "The tracked object showed very little "
                    "movement for a sustained period."
                ),
                "review_required": True
            }

            candidate_events.append(event)
            all_candidate_events.append(event)

        # ====================================================
        # CALCULATE MOVEMENT STATISTICS
        # ====================================================

        if speeds:

            speed_values = [
                item["speed"] for item in speeds
            ]

            average_speed = sum(speed_values) / len(speed_values)

            maximum_speed = max(speed_values)

        else:

            average_speed = 0.0
            maximum_speed = 0.0

        # ====================================================
        # SUDDEN ACCELERATION DETECTION
        # ====================================================

        for previous, current in zip(
            speeds,
            speeds[1:]
        ):

            time_difference = (
                current["timestamp"] - previous["timestamp"]
            )

            # Do not calculate acceleration across large gaps.
            if time_difference <= 0:
                continue

            if time_difference > MAX_OBSERVATION_GAP:
                continue

            acceleration = (
                current["speed"] - previous["speed"]
            ) / time_difference

            if acceleration >= ACCELERATION_THRESHOLD:

                event = {
                    "track_id": track_id,
                    "event_type": "sudden_acceleration",
                    "timestamp_seconds": current["timestamp"],
                    "acceleration_pixels_per_second_squared": round(
                        acceleration, 2
                    ),
                    "description": (
                        "The tracked object showed a sudden "
                        "increase in movement speed."
                    ),
                    "review_required": True
                }

                candidate_events.append(event)
                all_candidate_events.append(event)

        # ====================================================
        # STORE TRACK MOVEMENT RESULTS
        # ====================================================

        movement_results.append({
            "track_id": track_id,
            "class_name": observations[0]["class_name"],
            "observations": observation_count,
            "average_speed_pixels_per_second": round(
                average_speed, 2
            ),
            "maximum_speed_pixels_per_second": round(
                maximum_speed, 2
            ),
            "observation_gaps": observation_gaps,
            "candidate_events": candidate_events,
            "status": "analysed"
        })

    # ========================================================
    # CREATE FINAL REPORT
    # ========================================================

    report = {
        "video_id": video_id,
        "analysis_type": "corrected_interval_based_behaviour_analysis",
        "settings": {
            "rapid_speed_threshold": RAPID_SPEED_THRESHOLD,
            "low_speed_threshold": LOW_SPEED_THRESHOLD,
            "acceleration_threshold": ACCELERATION_THRESHOLD,
            "minimum_observations": MIN_OBSERVATIONS,
            "minimum_inactivity_seconds": MIN_INACTIVITY_SECONDS,
            "maximum_observation_gap_seconds": MAX_OBSERVATION_GAP
        },
        "objects_analysed": len(movement_results),
        "candidate_events_count": len(all_candidate_events),
        "candidate_events": all_candidate_events,
        "movement_results": movement_results,
        "important_note": (
            "Behaviour indicators are not proof of threats. "
            "They require contextual human review."
        )
    }

    # ========================================================
    # SAVE REPORT
    # ========================================================

    output_file = DETECTION_DIR / f"{video_id}_behaviour.json"

    DETECTION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_file, "w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nBehaviour analysis completed successfully.")

    print(f"Objects analysed: {len(movement_results)}")

    print(
        f"Candidate events: {len(all_candidate_events)}"
    )

    print(f"Report saved: {output_file}")

    return report
