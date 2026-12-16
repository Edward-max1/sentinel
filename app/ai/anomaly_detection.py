import json
from pathlib import Path
from collections import defaultdict




# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DETECTION_DIR = BASE_DIR / "data" / "detections"

HIGH_SPEED_THRESHOLD = 80.0

HIGH_ACCELERATION_THRESHOLD = 40.0

LONG_OBSERVATION_GAP = 5.0

REPEATED_ANOMALY_THRESHOLD = 2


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


# ============================================================
# MAIN ANOMALY DETECTION
# ============================================================

def detect_anomalies(video_id):

    behaviour_file = (
        DETECTION_DIR / f"{video_id}_behaviour.json"
    )

    movement_file = (
        DETECTION_DIR / f"{video_id}_movement.json"
    )

    tracking_file = (
        DETECTION_DIR / f"{video_id}_tracking.json"
    )

    behaviour_data = load_json(behaviour_file)
    movement_data = load_json(movement_file)
    tracking_data = load_json(tracking_file)

    anomalies = []

    track_anomaly_counts = defaultdict(int)

    # ========================================================
    # 1. ANALYSE BEHAVIOUR EVENTS
    # ========================================================

    for event in behaviour_data.get("candidate_events", []):

        track_id = event.get("track_id")

        event_type = event.get("event_type")

        anomaly = {
            "track_id": track_id,
            "anomaly_type": event_type,
            "timestamp_seconds": event.get(
                "timestamp_seconds"
            ),
            "description": event.get(
                "description", "Behaviour anomaly indicator."
            ),
            "source": "behaviour_analysis",
            "review_required": True
        }

        if event_type == "rapid_movement":

            speed = event.get(
                "speed_pixels_per_second", 0
            )

            anomaly["measured_value"] = speed

            anomaly["threshold"] = HIGH_SPEED_THRESHOLD

            anomaly["threshold_exceeded"] = (
                speed >= HIGH_SPEED_THRESHOLD
            )

        elif event_type == "sudden_acceleration":

            acceleration = event.get(
                "acceleration_pixels_per_second_squared", 0
            )

            anomaly["measured_value"] = acceleration

            anomaly["threshold"] = HIGH_ACCELERATION_THRESHOLD

            anomaly["threshold_exceeded"] = (
                acceleration >= HIGH_ACCELERATION_THRESHOLD
            )

        elif event_type == "prolonged_low_movement":

            anomaly["measured_value"] = event.get(
                "duration_seconds"
            )

        anomalies.append(anomaly)

        if track_id is not None:
            track_anomaly_counts[track_id] += 1

    # ========================================================
    # 2. ANALYSE OBSERVATION GAPS
    # ========================================================

    for movement_result in movement_data.get(
        "movement_results", []
    ):

        track_id = movement_result.get("track_id")

        for gap in movement_result.get(
            "observation_gaps", []
        ):

            gap_seconds = gap.get("gap_seconds", 0)

            if gap_seconds >= LONG_OBSERVATION_GAP:

                anomalies.append({
                    "track_id": track_id,
                    "anomaly_type": "long_observation_gap",
                    "timestamp_seconds": gap.get(
                        "from_seconds"
                    ),
                    "gap_seconds": gap_seconds,
                    "description": (
                        "The tracked object was not observed "
                        "continuously during this interval. "
                        "This may be caused by occlusion, "
                        "missed detection or leaving the scene."
                    ),
                    "source": "movement_analysis",
                    "review_required": True
                })

                if track_id is not None:
                    track_anomaly_counts[track_id] += 1

    # ========================================================
    # 3. IDENTIFY REPEATED ANOMALIES
    # ========================================================

    repeated_tracks = []

    for track_id, count in track_anomaly_counts.items():

        if count >= REPEATED_ANOMALY_THRESHOLD:

            repeated_tracks.append({
                "track_id": track_id,
                "anomaly_count": count,
                "indicator": "repeated_anomalies",
                "description": (
                    "Multiple anomaly indicators were recorded "
                    "for this temporary tracking ID."
                ),
                "review_required": True
            })

    # ========================================================
    # 4. BUILD SUMMARY
    # ========================================================

    anomaly_counts = defaultdict(int)

    for anomaly in anomalies:
        anomaly_counts[anomaly["anomaly_type"]] += 1

    report = {
        "video_id": video_id,
        "analysis_type": "movement_anomaly_detection",
        "total_anomalies": len(anomalies),
        "anomaly_type_counts": dict(anomaly_counts),
        "repeated_anomaly_tracks": repeated_tracks,
        "anomalies": anomalies,
        "settings": {
            "high_speed_threshold_pixels_per_second": (
                HIGH_SPEED_THRESHOLD
            ),
            "high_acceleration_threshold": (
                HIGH_ACCELERATION_THRESHOLD
            ),
            "long_observation_gap_seconds": (
                LONG_OBSERVATION_GAP
            ),
            "repeated_anomaly_threshold": (
                REPEATED_ANOMALY_THRESHOLD
            )
        },
        "important_note": (
            "Anomalies indicate unusual or incomplete observations, "
            "not criminal activity or confirmed threats."
        )
    }

    # ========================================================
    # SAVE REPORT
    # ========================================================

    output_file = (
        DETECTION_DIR / f"{video_id}_anomalies.json"
    )

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nAnomaly detection completed.")
    print(f"Total anomalies: {len(anomalies)}")
    print(f"Repeated anomaly tracks: {len(repeated_tracks)}")
    print(f"Report saved: {output_file}")

    return report