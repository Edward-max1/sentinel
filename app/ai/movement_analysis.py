from pathlib import Path
import json
import math
from collections import defaultdict



BASE_DIR = Path(__file__).resolve().parents[2]
DETECTION_DIR = BASE_DIR / "data" / "detections"


def analyze_movement(video_id: str):
    report_path = DETECTION_DIR / f"{video_id}_tracking.json"

    if not report_path.is_file():
        raise FileNotFoundError("Tracking report not found.")

    report = json.loads(
        report_path.read_text(encoding="utf-8")
    )

    tracks = defaultdict(list)

    # Collect object positions from every analysed frame.
    for frame in report["frame_results"]:
        timestamp = frame.get("timestamp_seconds")

        if timestamp is None:
            continue

        for detection in frame["detections"]:
            box = detection["bounding_box"]

            center_x = (box["x1"] + box["x2"]) / 2
            center_y = (box["y1"] + box["y2"]) / 2

            tracks[detection["track_id"]].append({
                "timestamp": timestamp,
                "x": center_x,
                "y": center_y,
                "class_name": detection["class_name"]
            })

    movement_results = []

    for track_id, positions in sorted(tracks.items()):
        positions.sort(key=lambda item: item["timestamp"])

        first = positions[0]
        last = positions[-1]

        elapsed = last["timestamp"] - first["timestamp"]

        distances = []

        for previous, current in zip(
            positions, positions[1:]
        ):
            distance = math.hypot(
                current["x"] - previous["x"],
                current["y"] - previous["y"]
            )

            distances.append(distance)

        total_distance = sum(distances)

        net_x = last["x"] - first["x"]
        net_y = last["y"] - first["y"]

        if elapsed > 0:
            average_speed = total_distance / elapsed
        else:
            average_speed = 0.0

        if abs(net_x) >= abs(net_y):
            direction = "Rightward" if net_x > 0 else (
                "Leftward" if net_x < 0 else "Stationary"
            )
        else:
            direction = "Downward" if net_y > 0 else "Upward"

        movement_results.append({
            "track_id": track_id,
            "class_name": first["class_name"],
            "frames_observed": len(positions),
            "first_seen_seconds": first["timestamp"],
            "last_seen_seconds": last["timestamp"],
            "elapsed_seconds": round(elapsed, 2),
            "total_distance_pixels": round(total_distance, 2),
            "net_displacement_pixels": round(
                math.hypot(net_x, net_y), 2
            ),
            "average_speed_pixels_per_second": round(
                average_speed, 2
            ),
            "direction": direction
        })

    result = {
        "video_id": video_id,
        "measurement_unit": "pixels and pixels/second",
        "coordinate_system": (
            "Image coordinates: x increases rightward, "
            "y increases downward"
        ),
        "tracked_objects_analyzed": len(movement_results),
        "movement_results": movement_results
    }

    output_path = (
        DETECTION_DIR / f"{video_id}_movement.json"
    )

    output_path.write_text(
        json.dumps(result, indent=4),
        encoding="utf-8"
    )

    print("Movement analysis completed.")
    print(f"Report saved to: {output_path}")

    return result

