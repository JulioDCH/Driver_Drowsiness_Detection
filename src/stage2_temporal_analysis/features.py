import numpy as np


LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 386, 263, 374, 380)
# Outer mouth corners, then matching inner-lip pairs (upper, lower) left to right.
MOUTH_CORNERS = (61, 291)
MOUTH_PAIRS = ((82, 87), (13, 14), (312, 317))
FRAME_FEATURES = ("left_ear", "right_ear", "ear", "mar", "pitch", "yaw", "roll")


def euclidean(left, right):
    return float(np.linalg.norm(left - right))


def eye_aspect_ratio(points, indices):
    p1, p2, p3, p4, p5, p6 = (points[index] for index in indices)
    vertical_one = euclidean(p2, p6)
    vertical_two = euclidean(p3, p5)
    horizontal = euclidean(p1, p4)
    if horizontal == 0:
        return 0.0
    return float((vertical_one + vertical_two) / (2.0 * horizontal))


def mouth_aspect_ratio(points):
    """Mean inner-lip opening divided by mouth width (points in pixels)."""
    vertical = np.mean([euclidean(points[up], points[low]) for up, low in MOUTH_PAIRS])
    horizontal = euclidean(points[MOUTH_CORNERS[0]], points[MOUTH_CORNERS[1]])
    if horizontal == 0:
        return 0.0
    return float(vertical / horizontal)


def head_pose(matrix):
    """Pitch, yaw, roll in degrees from MediaPipe's facial transformation matrix.

    A frontal face is close to (0, 0, 0); the angles do not wrap at +-180.
    """
    if matrix is None:
        return float("nan"), float("nan"), float("nan")
    rotation = np.asarray(matrix, dtype=np.float64)[:3, :3]
    pitch = np.arctan2(rotation[2, 1], rotation[2, 2])
    yaw = np.arcsin(-np.clip(rotation[2, 0], -1.0, 1.0))
    roll = np.arctan2(rotation[1, 0], rotation[0, 0])
    return tuple(float(value) for value in np.degrees([pitch, yaw, roll]))


def extract_frame_features(landmarks, matrix=None):
    """Per-frame features from landmarks in pixel coordinates."""
    left_ear = eye_aspect_ratio(landmarks, LEFT_EYE)
    right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE)
    ear = (left_ear + right_ear) / 2.0
    mar = mouth_aspect_ratio(landmarks)
    pitch, yaw, roll = head_pose(matrix)
    return {
        "left_ear": left_ear,
        "right_ear": right_ear,
        "ear": ear,
        "mar": mar,
        "pitch": pitch,
        "yaw": yaw,
        "roll": roll,
    }


def aggregate_window(frame_features, fps=25.0, ear_closed_threshold=0.21, mar_yawn_threshold=0.60):
    if not frame_features:
        raise ValueError("Cannot aggregate an empty window")
    names = ("ear", "mar", "pitch", "yaw", "roll")
    aggregate = {}
    for name in names:
        values = np.asarray([row[name] for row in frame_features], dtype=np.float32)
        aggregate[f"{name}_mean"] = float(values.mean())
        aggregate[f"{name}_std"] = float(values.std())
        aggregate[f"{name}_min"] = float(values.min())
        aggregate[f"{name}_max"] = float(values.max())

    ears = np.asarray([row["ear"] for row in frame_features], dtype=np.float32)
    mars = np.asarray([row["mar"] for row in frame_features], dtype=np.float32)
    aggregate["perclos"] = float(np.mean(ears < ear_closed_threshold))
    aggregate["yawning_frequency"] = float(
        count_threshold_crossings(mars, mar_yawn_threshold) * fps / max(len(mars), 1)
    )
    aggregate["eye_closure_duration"] = float(
        longest_true_run(ears < ear_closed_threshold) / fps
    )
    aggregate["detected_frames"] = len(frame_features)
    return aggregate


def count_threshold_crossings(values, threshold):
    above = np.asarray(values) >= threshold
    if len(above) == 0:
        return 0
    return int(np.sum(above[1:] & ~above[:-1]) + (1 if above[0] else 0))


def longest_true_run(mask):
    longest = current = 0
    for value in mask:
        if bool(value):
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest
