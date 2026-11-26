"""MediaPipe FaceLandmarker (Tasks API) wrapper for driver videos."""

from pathlib import Path

import numpy as np


class FaceLandmarkDetector:
    """Detect the driver's face landmarks frame by frame.

    Use one instance per video: VIDEO mode tracks faces across frames, so a
    shared detector would carry tracking state from one video into the next.
    """

    def __init__(
        self,
        model_path,
        num_faces=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Face landmarker model not found: {self.model_path}. "
                "Run `python scripts/download_landmarker.py` first."
            )
        from mediapipe import Image, ImageFormat
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=num_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._Image = Image
        self._ImageFormat = ImageFormat
        self._last_timestamp = -1

    def detect(self, frame_bgr, timestamp_ms):
        """Return (landmarks in pixels, 4x4 face transform, faces found) or None.

        Landmarks are scaled to pixels (x*width, y*height, z*width) so that
        distance ratios such as EAR are not distorted by the frame aspect ratio.
        With several faces (e.g. a rear passenger) the largest one is the driver.
        """
        timestamp_ms = max(int(timestamp_ms), self._last_timestamp + 1)
        self._last_timestamp = timestamp_ms
        height, width = frame_bgr.shape[:2]
        image = self._Image(
            image_format=self._ImageFormat.SRGB,
            data=np.ascontiguousarray(frame_bgr[:, :, ::-1]),
        )
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result.face_landmarks:
            return None
        faces = [
            np.asarray([[p.x, p.y, p.z] for p in face], dtype=np.float32)
            for face in result.face_landmarks
        ]
        areas = [np.ptp(face[:, 0]) * np.ptp(face[:, 1]) for face in faces]
        best = int(np.argmax(areas))
        points = faces[best] * np.asarray([width, height, width], dtype=np.float32)
        matrices = result.facial_transformation_matrixes
        matrix = np.asarray(matrices[best], dtype=np.float32) if matrices else None
        return points, matrix, len(faces)

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
