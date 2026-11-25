from collections import deque

import cv2
import numpy as np


LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 386, 263, 374, 380)
MOUTH = (61, 81, 13, 311, 291, 405, 178, 14)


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
    # MediaPipe points: outer corners, upper/lower lips, and cheek-adjacent anchors.
    left, upper_left, upper, upper_right, right, lower_right, lower, lower_left = (
        points[index] for index in MOUTH
    )
    vertical = (
        euclidean(upper, lower)
        + euclidean(upper_left, lower_left)
        + euclidean(upper_right, lower_right)
    ) / 3.0
    horizontal = euclidean(left, right)
    if horizontal == 0:
        return 0.0
    return float(vertical / horizontal)


def head_pose(points, width, height):
    image_points = np.asarray(
        [
            points[index][:2] * np.asarray([width, height])
            for index in (1, 152, 33, 263, 61, 291)
        ],
        dtype=np.float32,
    )
    model_points = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.0, -63.6, -12.5],
            [-43.3, 32.7, -26.0],
            [43.3, 32.7, -26.0],
            [-28.9, -28.9, -24.1],
            [28.9, -28.9, -24.1],
        ],
        dtype=np.float32,
    )
    camera_matrix = np.asarray(
        [
            [width, 0.0, width / 2.0],
            [0.0, width, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    success, rotation, translation = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        np.zeros((4, 1)),
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return 0.0, 0.0, 0.0
    rotation_matrix, _ = cv2.Rodrigues(rotation)
    sy = np.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2)
    singular = sy < 1e-6
    if singular:
        pitch = np.arctan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
        yaw = np.arctan2(-rotation_matrix[2, 0], sy)
        roll = 0.0
    else:
        pitch = np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
        yaw = np.arctan2(-rotation_matrix[2, 0], sy)
        roll = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
    degrees = np.degrees([pitch, yaw, roll])
    return tuple(float(value) for value in degrees)


def extract_frame_features(landmarks, width, height):
    left_ear = eye_aspect_ratio(landmarks, LEFT_EYE)
    right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE)
    ear = (left_ear + right_ear) / 2.0
    mar = mouth_aspect_ratio(landmarks)
    pitch, yaw, roll = head_pose(landmarks, width, height)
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
