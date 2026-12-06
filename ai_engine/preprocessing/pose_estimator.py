"""MediaPipe Pose Landmarker integration for Wearify body analysis.

Runs CPU-only MediaPipe Pose Landmarker (mediapipe==0.10.21) to extract
body landmarks, compute visibility and bounding geometry, classify
full-body vs partial-body framing, and reject garment-only/non-person images.
"""

from dataclasses import dataclass
import os
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np

from ai_engine.preprocessing.contracts import PoseEstimationHook, PreprocessingArtifact

REQUIRED_POSE_LANDMARKS: dict[str, int] = {
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}

# Auxiliary landmarks used only for complete head-to-toe bounding geometry
_BOUNDING_LANDMARK_INDICES: tuple[int, ...] = (
    0,  # nose (head top proxy)
    11, 12, 13, 14, 15, 16,
    23, 24, 25, 26, 27, 28,
    29, 30, 31, 32,  # heels & foot index
)

DEFAULT_MODEL_PATH = str(
    Path(__file__).resolve().parents[1] / "models" / "pose_landmarker_full.task"
)


class PoseEstimatorError(RuntimeError):
    """Raised when the MediaPipe pose landmarker cannot be initialized or run."""


@dataclass(frozen=True, slots=True)
class PoseEstimationConfig:
    model_path: str = DEFAULT_MODEL_PATH
    min_pose_detection_confidence: float = 0.5
    min_pose_presence_confidence: float = 0.5
    min_landmark_visibility: float = 0.5
    output_segmentation_mask: bool = False


class MediaPipePoseEstimator(PoseEstimationHook):
    """CPU-based MediaPipe Pose Landmarker implementing PoseEstimationHook."""

    def __init__(self, config: PoseEstimationConfig | None = None) -> None:
        self.config = config or PoseEstimationConfig(
            model_path=os.getenv("MEDIAPIPE_POSE_MODEL_PATH") or DEFAULT_MODEL_PATH
        )
        self._lock = threading.Lock()
        self._landmarker: vision.PoseLandmarker | None = None

    def _get_landmarker(self) -> vision.PoseLandmarker:
        if self._landmarker is not None:
            return self._landmarker

        with self._lock:
            if self._landmarker is not None:
                return self._landmarker

            model_path = os.path.abspath(self.config.model_path)
            if not os.path.isfile(model_path):
                raise PoseEstimatorError(
                    f"MediaPipe pose model not found at '{model_path}'. "
                    "Download pose_landmarker_full.task or configure MEDIAPIPE_POSE_MODEL_PATH."
                )

            base_options = mp_python.BaseOptions(
                model_asset_path=model_path,
                delegate=mp_python.BaseOptions.Delegate.CPU,
            )
            options = vision.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_poses=1,
                min_pose_detection_confidence=self.config.min_pose_detection_confidence,
                min_pose_presence_confidence=self.config.min_pose_presence_confidence,
                output_segmentation_masks=self.config.output_segmentation_mask,
            )
            self._landmarker = vision.PoseLandmarker.create_from_options(options)
            return self._landmarker

    def close(self) -> None:
        with self._lock:
            if self._landmarker is not None:
                self._landmarker.close()
                self._landmarker = None

    def estimate_pose(self, artifact: PreprocessingArtifact) -> dict[str, Any]:
        """Implement PoseEstimationHook for PreprocessingArtifact."""
        image_path = artifact.normalized_image_ref
        if not image_path or not os.path.isfile(image_path):
            raise PoseEstimatorError(
                f"Artifact image file does not exist: '{image_path}'."
            )

        bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            raise PoseEstimatorError(
                f"Failed to decode image for pose estimation: '{image_path}'."
            )
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        result = self.estimate_pose_from_rgb(rgb, category=artifact.category)
        artifact.metadata["pose_analysis"] = result
        return result

    def estimate_pose_from_bytes(
        self,
        image_bytes: bytes,
        category: str = "full_body_front",
    ) -> dict[str, Any]:
        np_arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            raise PoseEstimatorError("Failed to decode image bytes for pose analysis.")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return self.estimate_pose_from_rgb(rgb, category=category)

    def estimate_pose_from_rgb(
        self,
        rgb_image: np.ndarray,
        category: str = "full_body_front",
    ) -> dict[str, Any]:
        if rgb_image is None or rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
            raise PoseEstimatorError("Expected an RGB image array with shape (H, W, 3).")

        rgb_contiguous = np.ascontiguousarray(rgb_image, dtype=np.uint8)
        height, width = rgb_contiguous.shape[:2]

        landmarker = self._get_landmarker()
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_contiguous)

        start = time.perf_counter()
        with self._lock:
            detection = landmarker.detect(mp_image)
        inference_ms = round((time.perf_counter() - start) * 1000.0, 2)

        if not detection.pose_landmarks:
            return self._build_no_person_result(
                width=width,
                height=height,
                inference_ms=inference_ms,
                category=category,
            )

        raw_landmarks = detection.pose_landmarks[0]
        return self._evaluate_landmarks(
            raw_landmarks=raw_landmarks,
            width=width,
            height=height,
            inference_ms=inference_ms,
            category=category,
        )

    def _build_no_person_result(
        self,
        width: int,
        height: int,
        inference_ms: float,
        category: str,
    ) -> dict[str, Any]:
        return {
            "model": "mediapipe_pose_landmarker_full",
            "device": "cpu",
            "category": category,
            "person_detected": False,
            "suitable_for_body_analysis": False,
            "framing_classification": "no_person_detected",
            "rejection_reason": "no_human_pose_detected",
            "summary": (
                "No human body or pose landmarks were detected. Garment-only or non-person "
                "images are unsuitable for personal body analysis."
            ),
            "image_dimensions": {"width": width, "height": height},
            "landmarks": {},
            "landmark_visibility": {
                "visible_count": 0,
                "total_required": len(REQUIRED_POSE_LANDMARKS),
                "average_visibility": 0.0,
                "min_visibility": 0.0,
                "upper_body_visible": False,
                "torso_hips_visible": False,
                "lower_body_visible": False,
                "full_body_visible": False,
                "full_body_visibility_score": 0.0,
            },
            "bounding_geometry": None,
            "inference_time_ms": inference_ms,
        }

    def _evaluate_landmarks(
        self,
        raw_landmarks: list[Any],
        width: int,
        height: int,
        inference_ms: float,
        category: str,
    ) -> dict[str, Any]:
        vis_threshold = self.config.min_landmark_visibility
        landmarks: dict[str, dict[str, Any]] = {}
        visibilities: list[float] = []
        visible_flags: dict[str, bool] = {}

        for name, idx in REQUIRED_POSE_LANDMARKS.items():
            lm = raw_landmarks[idx]
            x = float(lm.x)
            y = float(lm.y)
            z = float(lm.z)
            vis = float(getattr(lm, "visibility", 0.0))
            pres = float(getattr(lm, "presence", 0.0))

            in_frame = 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0
            is_visible = in_frame and vis >= vis_threshold and pres >= 0.45

            landmarks[name] = {
                "x": round(x, 4),
                "y": round(y, 4),
                "z": round(z, 4),
                "px": int(round(x * width)),
                "py": int(round(y * height)),
                "visibility": round(vis, 3),
                "presence": round(pres, 3),
                "in_frame": in_frame,
                "visible": is_visible,
            }
            visibilities.append(vis)
            visible_flags[name] = is_visible

        visible_count = sum(1 for v in visible_flags.values() if v)
        avg_vis = round(sum(visibilities) / len(visibilities), 3) if visibilities else 0.0
        min_vis = round(min(visibilities), 3) if visibilities else 0.0

        shoulders_visible = (
            visible_flags["left_shoulder"] and visible_flags["right_shoulder"]
        )
        hips_visible = visible_flags["left_hip"] and visible_flags["right_hip"]
        upper_count = sum(
            1
            for k in (
                "left_shoulder",
                "right_shoulder",
                "left_elbow",
                "right_elbow",
                "left_wrist",
                "right_wrist",
            )
            if visible_flags[k]
        )
        knees_visible_count = sum(
            1 for k in ("left_knee", "right_knee") if visible_flags[k]
        )
        ankles_visible_count = sum(
            1 for k in ("left_ankle", "right_ankle") if visible_flags[k]
        )

        upper_body_visible = shoulders_visible and upper_count >= 4
        torso_hips_visible = hips_visible
        lower_body_visible = (
            knees_visible_count >= 1
            and ankles_visible_count >= 1
            and (knees_visible_count + ankles_visible_count) >= 3
        )
        full_body_visible = (
            upper_body_visible
            and torso_hips_visible
            and lower_body_visible
            and visible_count >= 10
        )

        # Require meaningful core landmarks before accepting a person detection
        person_detected = visible_count >= 4 and (shoulders_visible or hips_visible)
        if not person_detected:
            return self._build_no_person_result(
                width=width,
                height=height,
                inference_ms=inference_ms,
                category=category,
            )

        bounding_geometry = self._compute_bounding_geometry(
            raw_landmarks=raw_landmarks,
            width=width,
            height=height,
            vis_threshold=vis_threshold,
        )

        if full_body_visible:
            framing_classification = "full_body"
        elif upper_body_visible and not lower_body_visible:
            framing_classification = "upper_body"
        else:
            framing_classification = "partial_body"

        if category == "full_body_front":
            suitable = framing_classification == "full_body"
        elif category == "upper_body":
            suitable = upper_body_visible
        else:
            suitable = visible_count >= 6

        visibility_summary = {
            "visible_count": visible_count,
            "total_required": len(REQUIRED_POSE_LANDMARKS),
            "average_visibility": avg_vis,
            "min_visibility": min_vis,
            "upper_body_visible": upper_body_visible,
            "torso_hips_visible": torso_hips_visible,
            "lower_body_visible": lower_body_visible,
            "full_body_visible": full_body_visible,
            "full_body_visibility_score": round(
                visible_count / float(len(REQUIRED_POSE_LANDMARKS)), 3
            ),
        }

        summary = (
            f"Detected {visible_count}/{len(REQUIRED_POSE_LANDMARKS)} key landmarks "
            f"({framing_classification.replace('_', ' ')} framing)."
        )

        return {
            "model": "mediapipe_pose_landmarker_full",
            "device": "cpu",
            "category": category,
            "person_detected": True,
            "suitable_for_body_analysis": True,
            "suitable_for_category": suitable,
            "framing_classification": framing_classification,
            "rejection_reason": None,
            "summary": summary,
            "image_dimensions": {"width": width, "height": height},
            "landmarks": landmarks,
            "landmark_visibility": visibility_summary,
            "bounding_geometry": bounding_geometry,
            "inference_time_ms": inference_ms,
        }

    def _compute_bounding_geometry(
        self,
        raw_landmarks: list[Any],
        width: int,
        height: int,
        vis_threshold: float,
    ) -> dict[str, Any] | None:
        xs: list[float] = []
        ys: list[float] = []

        for idx in _BOUNDING_LANDMARK_INDICES:
            if idx >= len(raw_landmarks):
                continue
            lm = raw_landmarks[idx]
            vis = float(getattr(lm, "visibility", 0.0))
            pres = float(getattr(lm, "presence", 0.0))
            x = float(lm.x)
            y = float(lm.y)
            if vis >= vis_threshold and pres >= 0.45 and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                xs.append(x)
                ys.append(y)

        if not xs or not ys:
            return None

        x_min = max(0.0, min(xs))
        y_min = max(0.0, min(ys))
        x_max = min(1.0, max(xs))
        y_max = min(1.0, max(ys))

        norm_w = max(0.0, x_max - x_min)
        norm_h = max(0.0, y_max - y_min)

        return {
            "normalized": {
                "x_min": round(x_min, 4),
                "y_min": round(y_min, 4),
                "x_max": round(x_max, 4),
                "y_max": round(y_max, 4),
                "width": round(norm_w, 4),
                "height": round(norm_h, 4),
            },
            "pixels": {
                "x": int(round(x_min * width)),
                "y": int(round(y_min * height)),
                "width": int(round(norm_w * width)),
                "height": int(round(norm_h * height)),
            },
            "vertical_coverage": round(norm_h, 3),
            "horizontal_coverage": round(norm_w, 3),
            "top_margin": round(y_min, 3),
            "bottom_margin": round(1.0 - y_max, 3),
            "center_offset_x": round(((x_min + x_max) / 2.0) - 0.5, 3),
        }
