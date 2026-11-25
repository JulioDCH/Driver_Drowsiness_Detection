from pathlib import Path
from typing import Optional

import numpy as np


class FaceLandmarkDetector:
    """Small wrapper around the MediaPipe FaceLandmarker Tasks API."""

    def __init__(
        self,
        model_path,
        num_faces: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Face landmarker model not found: {self.model_path}. "
                "Download it into models/ before running Sprint 3."
            )

        try:
            from mediapipe import Image, ImageFormat
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
        except ImportError as exc:
            raise ImportError(
                "MediaPipe Tasks is required. Install dependencies with "
                "`python -m pip install -r requirements.txt`."
            ) from exc

        base_options = python.BaseOptions(model_asset_path=str(self.model_path))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=num_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._Image = Image
        self._ImageFormat = ImageFormat
        self._detector = None
        self._timestamp_ms = 0

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int):
        rgb = frame_bgr[:, :, ::-1]
        mp_image = self._Image(
            image_format=self._ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb),
        )
        # VIDEO mode requires timestamps to increase for the lifetime of the
        # detector. Sliding windows restart at frame 0, so ignore the frame
        # index and maintain a detector-level monotonic timestamp.
        self._timestamp_ms += 33
        result = self._landmarker.detect_for_video(mp_image, self._timestamp_ms)
        if not result.face_landmarks:
            return None
        return np.asarray(
            [[landmark.x, landmark.y, landmark.z] for landmark in result.face_landmarks[0]],
            dtype=np.float32,
        )

    def close(self):
        if hasattr(self, "_landmarker"):
            self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
