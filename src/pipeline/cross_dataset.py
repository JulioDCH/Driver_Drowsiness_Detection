"""Cross-dataset check: Stage A image classifiers applied to NITYMED videos."""

import numpy as np
import pandas as pd

from src.stage2_temporal_analysis.features import LEFT_EYE, RIGHT_EYE
from src.stage2_temporal_analysis.landmarks import FaceLandmarkDetector

SPLITS = ("train", "val", "test")


def sample_frames(total_frames, stride, max_frames=None):
    indices = list(range(0, max(int(total_frames), 0), max(int(stride), 1)))
    if max_frames and len(indices) > max_frames:
        step = len(indices) / float(max_frames)
        indices = [indices[int(index * step)] for index in range(max_frames)]
    return indices


def expand_box(frame, points, indices, margin):
    selected = points[np.asarray(list(indices))][:, :2]
    x0, y0 = selected.min(axis=0)
    x1, y1 = selected.max(axis=0)
    width, height = x1 - x0, y1 - y0
    x0, x1 = x0 - margin * width, x1 + margin * width
    y0, y1 = y0 - margin * height, y1 + margin * height
    frame_height, frame_width = frame.shape[:2]
    left = max(0, int(round(x0)))
    top = max(0, int(round(y0)))
    right = min(frame_width, int(round(x1)))
    bottom = min(frame_height, int(round(y1)))
    if right - left < 8 or bottom - top < 8:
        return None
    return frame[top:bottom, left:right]


def prepare(image, size):
    import cv2

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32)


def predict(images, model, size, batch_size=32):
    if not images:
        return np.empty((0, 2), dtype=np.float32)
    chunks = []
    for start in range(0, len(images), batch_size):
        batch = np.stack([prepare(image, size) for image in images[start : start + batch_size]])
        chunks.append(model.predict(batch, verbose=0))
    return np.concatenate(chunks, axis=0)


def iter_sampled_frames(capture, indices):
    current = 0
    for target in indices:
        while current < target:
            if not capture.grab():
                return
            current += 1
        ok, frame = capture.read()
        current += 1
        if not ok:
            return
        yield target, frame


def process_video(video_path, category, split, config, eye_model, mouth_model):
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    indices = sample_frames(total, config["frame_stride"], config.get("max_frames_per_video"))

    left_images, right_images, face_images, frame_images = [], [], [], []
    rows = []
    with FaceLandmarkDetector(config["landmark_model"], num_faces=2) as detector:
        for frame_number, frame in iter_sampled_frames(capture, indices):
            detection = detector.detect(frame, frame_number * 1000.0 / fps)
            if detection is None:
                rows.append({"frame": frame_number, "detected": False, "faces": 0})
                continue
            points, _, faces = detection
            fallback = frame
            left = expand_box(frame, points, LEFT_EYE, config["eye_margin"])
            right = expand_box(frame, points, RIGHT_EYE, config["eye_margin"])
            face = expand_box(frame, points, range(len(points)), config["face_margin"])
            left_images.append(left if left is not None else fallback)
            right_images.append(right if right is not None else fallback)
            face_images.append(face if face is not None else fallback)
            frame_images.append(fallback)
            rows.append({"frame": frame_number, "detected": True, "faces": faces})
    capture.release()

    table = pd.DataFrame(rows)
    if table.empty:
        return table

    size = config["classifier_image_size"]
    detected = table[table["detected"]].copy()
    if len(detected):
        left = predict(left_images, eye_model, size)
        right = predict(right_images, eye_model, size)
        detected["p_closed"] = (left[:, 1] + right[:, 1]) / 2.0
        detected["p_yawn_face"] = predict(face_images, mouth_model, size)[:, 1]
        detected["p_yawn_frame"] = predict(frame_images, mouth_model, size)[:, 1]

    detected.insert(0, "split", split)
    detected.insert(0, "category", category)
    detected.insert(0, "path", str(video_path))
    missing = table[~table["detected"]].copy()
    missing.insert(0, "split", split)
    missing.insert(0, "category", category)
    missing.insert(0, "path", str(video_path))
    return pd.concat([detected, missing], ignore_index=True)


def detection_metrics(labels, predictions):
    labels = np.asarray(labels, dtype=int)
    predictions = np.asarray(predictions, dtype=int)
    tp = int(np.sum((labels == 1) & (predictions == 1)))
    fn = int(np.sum((labels == 1) & (predictions == 0)))
    fp = int(np.sum((labels == 0) & (predictions == 1)))
    tn = int(np.sum((labels == 0) & (predictions == 0)))
    result = {"n": int(len(labels)), "positives": int(tp + fn)}
    result["accuracy"] = (tp + tn) / len(labels) if len(labels) else float("nan")
    result["balanced_accuracy"] = (
        0.5 * (tp / (tp + fn) + tn / (tn + fp))
        if (tp + fn) and (tn + fp)
        else float("nan")
    )
    result["fnr"] = fn / (tp + fn) if (tp + fn) else float("nan")
    result["fpr"] = fp / (fp + tn) if (fp + tn) else float("nan")
    return result


def roc_auc(labels, scores):
    if len(set(np.asarray(labels, dtype=int))) < 2:
        return float("nan")
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(labels, scores))


def best_threshold(labels, scores):
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    best, best_score = 0.5, -1.0
    for threshold in grid:
        metrics = detection_metrics(labels, np.asarray(scores) >= threshold)
        score = metrics["balanced_accuracy"]
        closer_to_middle = abs(threshold - 0.5) < abs(best - 0.5)
        if score > best_score or (score == best_score and closer_to_middle):
            best, best_score = float(threshold), score
    return best, float(best_score)


def evaluate_signal(videos, score_column, positive_category):
    labels = (videos["category"] == positive_category).astype(int).to_numpy()
    scores = videos[score_column].to_numpy(dtype=float)

    train = videos["split"] == "train"
    threshold, train_score = best_threshold(labels[train], scores[train])

    result = {"positive_category": positive_category, "threshold": threshold, "train_balanced_accuracy": train_score}
    for split in SPLITS:
        mask = videos["split"] == split
        if not mask.any():
            continue
        predictions = scores[mask] >= threshold
        metrics = detection_metrics(labels[mask], predictions)
        metrics["auc"] = roc_auc(labels[mask], scores[mask])
        result[split] = metrics
    predictions = scores >= threshold
    metrics = detection_metrics(labels, predictions)
    metrics["auc"] = roc_auc(labels, scores)
    result["all"] = metrics
    return result
