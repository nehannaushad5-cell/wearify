"""Experimental anatomical mask generator behind HumanParsingHook.

WARNING — NOT SEMANTIC HUMAN PARSING:
This module computes an approximate clothing replacement mask from CPU
MediaPipe Pose Landmarker landmarks and MediaPipe person foreground
segmentation. Because it does not classify semantic garment pixels (unlike
SCHP or DensePose), collars, sleeves, hemlines, hair/bag occlusion, and loose
silhouettes are geometric approximations that require visual validation and
should remain replaceable behind ``HumanParsingHook``.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import os
import threading
import time
from typing import Any

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np
from PIL import Image

from ai_engine.preprocessing.contracts import HumanParsingHook, PreprocessingArtifact
from ai_engine.preprocessing.pose_estimator import DEFAULT_MODEL_PATH

VALID_TRYON_REGIONS = ("upper_body", "lower_body", "dresses")


class PersonMaskerError(RuntimeError):
    """Raised when the experimental anatomical masker cannot inspect or mask an image."""


@dataclass(frozen=True, slots=True)
class PersonMaskerConfig:
    model_path: str = DEFAULT_MODEL_PATH
    min_pose_detection_confidence: float = 0.45
    min_pose_presence_confidence: float = 0.45
    min_visibility: float = 0.40
    segmentation_threshold: float = 0.45


class MediaPipeAgnosticMaskGenerator(HumanParsingHook):
    """Experimental geometric try-on mask generator implementing HumanParsingHook."""

    def __init__(self, config: PersonMaskerConfig | None = None) -> None:
        self.config = config or PersonMaskerConfig(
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
                raise PersonMaskerError(
                    f"MediaPipe pose model not found at '{model_path}'."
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
                output_segmentation_masks=True,
            )
            self._landmarker = vision.PoseLandmarker.create_from_options(options)
            return self._landmarker

    def close(self) -> None:
        with self._lock:
            if self._landmarker is not None:
                self._landmarker.close()
                self._landmarker = None

    def parse_human(self, artifact: PreprocessingArtifact) -> dict[str, Any]:
        """Implement HumanParsingHook for PreprocessingArtifact."""
        image_path = artifact.normalized_image_ref
        if not image_path or not os.path.isfile(image_path):
            raise PersonMaskerError(
                f"Person image file does not exist: '{image_path}'."
            )

        tryon_region = str(
            artifact.metadata.get("tryon_region") or "upper_body"
        ).strip().lower()
        with Image.open(image_path) as img:
            rgb_img = img.convert("RGB")
            result = self.generate_agnostic_mask(rgb_img, tryon_region=tryon_region)

        mask_ref = artifact.human_parse_mask_ref
        if mask_ref:
            os.makedirs(os.path.dirname(os.path.abspath(mask_ref)), exist_ok=True)
            result["mask_image"].save(mask_ref, format="PNG")

        artifact.metadata["human_parsing"] = {
            k: v for k, v in result.items() if k not in {"mask_image", "mask_png_bytes"}
        }
        return result

    def generate_agnostic_mask(
        self,
        image: Image.Image,
        tryon_region: str = "upper_body",
    ) -> dict[str, Any]:
        """Generate an experimental binary agnostic mask (255 = replace, 0 = keep)."""
        region = tryon_region.strip().lower()
        if region not in VALID_TRYON_REGIONS:
            raise PersonMaskerError(
                f"Unsupported tryon_region '{tryon_region}'. Expected one of {VALID_TRYON_REGIONS}."
            )

        start = time.perf_counter()
        rgb = np.ascontiguousarray(np.array(image.convert("RGB"), dtype=np.uint8))
        height, width = rgb.shape[:2]

        landmarker = self._get_landmarker()
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        with self._lock:
            detection = landmarker.detect(mp_image)

        if not detection.pose_landmarks:
            raise PersonMaskerError(
                "No human body landmarks detected; cannot build anatomical try-on mask."
            )

        raw_lms = detection.pose_landmarks[0]

        def pt(idx: int) -> tuple[int, int, float]:
            lm = raw_lms[idx]
            x = int(round(max(0.0, min(1.0, float(lm.x))) * width))
            y = int(round(max(0.0, min(1.0, float(lm.y))) * height))
            vis = float(getattr(lm, "visibility", 0.0))
            return x, y, vis

        ls_x, ls_y, ls_v = pt(11)
        rs_x, rs_y, rs_v = pt(12)
        le_x, le_y, le_v = pt(13)
        re_x, re_y, re_v = pt(14)
        lw_x, lw_y, lw_v = pt(15)
        rw_x, rw_y, rw_v = pt(16)
        lh_x, lh_y, lh_v = pt(23)
        rh_x, rh_y, rh_v = pt(24)
        lk_x, lk_y, lk_v = pt(25)
        rk_x, rk_y, rk_v = pt(26)
        la_x, la_y, la_v = pt(27)
        ra_x, ra_y, ra_v = pt(28)
        nose_x, nose_y, nose_v = pt(0)
        lmouth_x, lmouth_y, _ = pt(9)
        rmouth_x, rmouth_y, _ = pt(10)

        min_v = self.config.min_visibility
        has_shoulders = ls_v >= min_v and rs_v >= min_v
        has_hips = lh_v >= min_v and rh_v >= min_v
        has_lower = (lk_v >= min_v or rk_v >= min_v) and has_hips

        if not has_shoulders:
            raise PersonMaskerError(
                "Both shoulders must be clearly visible to align garments reliably."
            )
        if region in {"lower_body", "dresses"} and not has_lower:
            raise PersonMaskerError(
                f"Region '{region}' requires visible hips and legs; selected photo appears cropped."
            )

        shoulder_w = max(24.0, float(abs(ls_x - rs_x)))
        avg_shoulder_y = int(round((ls_y + rs_y) / 2.0))
        if has_hips:
            avg_hip_y = int(round((lh_y + rh_y) / 2.0))
        else:
            avg_hip_y = min(height - 1, avg_shoulder_y + int(round(shoulder_w * 1.45)))

        torso_h = max(48, avg_hip_y - avg_shoulder_y)
        collar_y = max(
            0,
            avg_shoulder_y - int(round(torso_h * 0.14)),
        )
        if nose_v >= min_v:
            mouth_y = max(lmouth_y, rmouth_y)
            chin_floor = max(mouth_y + int(round(shoulder_w * 0.14)), collar_y)
            collar_y = min(avg_shoulder_y, chin_floor)

        region_mask = np.zeros((height, width), dtype=np.uint8)

        if region in {"upper_body", "dresses"}:
            # Expanded torso quadrilateral
            pad_x = max(14, int(round(shoulder_w * 0.28)))
            hip_lx = lh_x if has_hips else ls_x
            hip_rx = rh_x if has_hips else rs_x
            waist_y = min(
                height - 1,
                avg_hip_y + int(round(torso_h * (0.12 if region == "upper_body" else 0.05))),
            )

            rs_top = (max(0, min(ls_x, rs_x) - pad_x), collar_y)
            ls_top = (min(width - 1, max(ls_x, rs_x) + pad_x), collar_y)
            ls_bot = (min(width - 1, max(hip_lx, hip_rx) + pad_x), waist_y)
            rs_bot = (max(0, min(hip_lx, hip_rx) - pad_x), waist_y)
            cv2.fillConvexPoly(
                region_mask,
                np.array([rs_top, ls_top, ls_bot, rs_bot], dtype=np.int32),
                255,
            )

            # Arms (shoulders -> elbows -> wrists)
            arm_thick = max(18, int(round(shoulder_w * 0.40)))
            if le_v >= min_v:
                cv2.line(region_mask, (ls_x, ls_y), (le_x, le_y), 255, thickness=arm_thick)
                if lw_v >= min_v:
                    cv2.line(
                        region_mask,
                        (le_x, le_y),
                        (lw_x, lw_y),
                        255,
                        thickness=max(14, int(round(arm_thick * 0.85))),
                    )
            if re_v >= min_v:
                cv2.line(region_mask, (rs_x, rs_y), (re_x, re_y), 255, thickness=arm_thick)
                if rw_v >= min_v:
                    cv2.line(
                        region_mask,
                        (re_x, re_y),
                        (rw_x, rw_y),
                        255,
                        thickness=max(14, int(round(arm_thick * 0.85))),
                    )

        if region in {"lower_body", "dresses"}:
            hip_pad = max(18, int(round(shoulder_w * 0.34)))
            waist_start_y = (
                max(0, avg_hip_y - int(round(torso_h * 0.14)))
                if region == "lower_body"
                else avg_hip_y - int(round(torso_h * 0.06))
            )
            min_hx, max_hx = min(lh_x, rh_x), max(lh_x, rh_x)

            # Determine lower hem / ankle cut-off
            ankle_ys = [y for y, v in ((la_y, la_v), (ra_y, ra_v)) if v >= min_v]
            knee_ys = [y for y, v in ((lk_y, lk_v), (rk_y, rk_v)) if v >= min_v]
            if region == "lower_body":
                bottom_y = (
                    max(ankle_ys) - max(6, int(round(torso_h * 0.04)))
                    if ankle_ys
                    else min(height - 1, (max(knee_ys) + torso_h) if knee_ys else height - 1)
                )
            else:
                # Dresses generally cover thigh -> mid-calf / ankle while keeping footwear
                bottom_y = (
                    max(ankle_ys) - max(10, int(round(torso_h * 0.08)))
                    if ankle_ys
                    else min(height - 1, (max(knee_ys) + int(round(torso_h * 0.45))) if knee_ys else avg_hip_y + torso_h)
                )

            bottom_y = max(waist_start_y + 24, min(height - 1, bottom_y))

            leg_xs = [min_hx - hip_pad, max_hx + hip_pad]
            for kx, kv in ((lk_x, lk_v), (rk_x, rk_v), (la_x, la_v), (ra_x, ra_v)):
                if kv >= min_v:
                    leg_xs.append(kx - hip_pad)
                    leg_xs.append(kx + hip_pad)

            x_left = max(0, min(leg_xs))
            x_right = min(width - 1, max(leg_xs))
            poly = np.array(
                [
                    (max(0, min_hx - hip_pad), waist_start_y),
                    (min(width - 1, max_hx + hip_pad), waist_start_y),
                    (x_right, bottom_y),
                    (x_left, bottom_y),
                ],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(region_mask, poly, 255)

        # Intersect with dilated human segmentation mask if available so background pixels stay untouched
        silhouette_used = False
        if detection.segmentation_masks:
            seg_raw = detection.segmentation_masks[0].numpy_view()
            seg_u8 = (
                (seg_raw >= self.config.segmentation_threshold).astype(np.uint8) * 255
            )
            if seg_u8.shape[:2] != (height, width):
                seg_u8 = cv2.resize(seg_u8, (width, height), interpolation=cv2.INTER_NEAREST)
            # Dilate slightly to include loose sleeves/hems near garment edges
            dil_k = max(9, (int(round(shoulder_w * 0.16)) | 1))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k))
            seg_dilated = cv2.dilate(seg_u8, kernel)
            region_mask = cv2.bitwise_and(region_mask, seg_dilated)
            silhouette_used = True

        # Protect face/head and hands from accidental overpainting
        protect_mask = np.zeros((height, width), dtype=np.uint8)
        if nose_v >= min_v:
            head_r = max(24, int(round(shoulder_w * 0.34)))
            cv2.circle(protect_mask, (nose_x, max(0, nose_y - int(head_r * 0.18))), head_r, 255, -1)
        hand_r = max(14, int(round(shoulder_w * 0.18)))
        for idx, (wx, wy, wv) in ((15, (lw_x, lw_y, lw_v)), (16, (rw_x, rw_y, rw_v))):
            if wv >= min_v:
                # Offset slightly outward from wrist toward fingers along forearm vector
                ex, ey, ev = (le_x, le_y, le_v) if idx == 15 else (re_x, re_y, re_v)
                hx, hy = wx, wy
                if ev >= min_v:
                    hx = int(round(wx + 0.18 * (wx - ex)))
                    hy = int(round(wy + 0.18 * (wy - ey)))
                cv2.circle(
                    protect_mask,
                    (max(0, min(width - 1, hx)), max(0, min(height - 1, hy))),
                    hand_r,
                    255,
                    -1,
                )

        # Protect footwear / feet below ankles
        for ax, ay, av in ((la_x, la_y, la_v), (ra_x, ra_y, ra_v)):
            if av >= min_v:
                foot_y = min(height - 1, ay + max(6, int(round(shoulder_w * 0.12))))
                cv2.ellipse(
                    protect_mask,
                    (ax, foot_y),
                    (max(18, int(round(shoulder_w * 0.24))), max(14, int(round(shoulder_w * 0.18)))),
                    0,
                    0,
                    360,
                    255,
                    -1,
                )

        final_mask = cv2.bitwise_and(region_mask, cv2.bitwise_not(protect_mask))

        # Smooth small morphological holes cleanly and binarize
        clean_k = max(5, (int(round(shoulder_w * 0.06)) | 1))
        clean_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (clean_k, clean_k))
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, clean_kernel)
        _, final_mask = cv2.threshold(final_mask, 127, 255, cv2.THRESH_BINARY)

        mask_coverage = round(float(np.mean(final_mask > 0)), 4)
        mask_image = Image.fromarray(final_mask)
        png_buf = BytesIO()
        mask_image.save(png_buf, format="PNG")
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        return {
            "mask_image": mask_image,
            "mask_png_bytes": png_buf.getvalue(),
            "method": "experimental_mediapipe_anatomical_mask",
            "experimental": True,
            "semantic_parsing": False,
            "tryon_region": region,
            "silhouette_used": silhouette_used,
            "mask_coverage": mask_coverage,
            "image_dimensions": {"width": width, "height": height},
            "processing_time_ms": elapsed_ms,
        }
