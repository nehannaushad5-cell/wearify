"""Semantic human parsing and CatVTON agnostic mask generation (Phase 5B).

Implements :class:`~ai_engine.preprocessing.contracts.HumanParsingHook` using
``fashn-ai/fashn-human-parser`` (SegFormer-B4, 18 clothing & body classes) paired
with optional CPU MediaPipe pose landmarks for waistline and garment-slack scaling.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
from io import BytesIO
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from ai_engine.preprocessing.contracts import (
    HumanParsingHook,
    PoseEstimationHook,
    PreprocessingArtifact,
)
from ai_engine.tryon.checkpoints import default_checkpoints_root

VALID_TRYON_REGIONS = ("upper_body", "lower_body", "dresses")

FASHN_ID_TO_LABEL: dict[int, str] = {
    0: "background",
    1: "face",
    2: "hair",
    3: "top",
    4: "dress",
    5: "skirt",
    6: "pants",
    7: "belt",
    8: "bag",
    9: "hat",
    10: "scarf",
    11: "glasses",
    12: "arms",
    13: "hands",
    14: "legs",
    15: "feet",
    16: "torso",
    17: "jewelry",
}

FASHN_LABEL_TO_ID: dict[str, int] = {
    label: idx for idx, label in FASHN_ID_TO_LABEL.items()
}

_STRICT_PROTECT_LABELS: tuple[str, ...] = (
    "face",
    "hair",
    "hat",
    "glasses",
    "hands",
    "feet",
    "jewelry",
    "bag",
)


class HumanParserError(RuntimeError):
    """Base error raised during semantic human parsing or mask composition."""


class HumanParserCheckpointMissingError(HumanParserError):
    """Raised when required local fashn-human-parser checkpoints are missing."""


def default_human_parser_dir() -> Path:
    configured = os.getenv("FASHN_HUMAN_PARSER_DIR", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    return (default_checkpoints_root() / "fashn-human-parser").resolve()


@dataclass(frozen=True, slots=True)
class HumanParserConfig:
    checkpoint_dir: str | None = None
    device: str = "cpu"
    use_pose_guidance: bool = True
    min_pose_visibility: float = 0.40


def _odd_kernel_size(size: float, minimum: int = 3, maximum: int = 51) -> int:
    k = max(minimum, min(maximum, int(round(size))))
    return k if k % 2 == 1 else k + 1


def _mask_for_labels(label_map: np.ndarray, labels: tuple[str, ...]) -> np.ndarray:
    mask = np.zeros(label_map.shape, dtype=bool)
    for name in labels:
        class_id = FASHN_LABEL_TO_ID[name]
        mask |= label_map == class_id
    return mask


def _build_waist_split_curve(
    width: int,
    height: int,
    *,
    waist_y: int,
    torso_h: int,
    shoulder_w: float,
    lh: tuple[int, int] | None,
    rh: tuple[int, int] | None,
) -> np.ndarray:
    """Compute a softly contoured waist hemline curve across x-coordinates.

    Replaces ruler-flat horizontal row cuts with a slight natural curve aligned
    to detected hip tilt so draped dresses or tunics blend without a hard shelf.
    """
    x_coords = np.arange(width, dtype=np.float32)
    if lh is not None and rh is not None:
        mid_x = 0.5 * float(lh[0] + rh[0])
        mid_y = 0.5 * float(lh[1] + rh[1])
        dx = float(rh[0] - lh[0])
        slope = float(np.clip((rh[1] - lh[1]) / dx, -0.18, 0.18)) if abs(dx) >= 16.0 else 0.0
        half_span = max(shoulder_w * 0.55, abs(dx) * 0.55, 24.0)
    else:
        mid_x = 0.5 * float(width)
        mid_y = float(waist_y)
        slope = 0.0
        half_span = max(shoulder_w * 0.65, width * 0.22, 24.0)

    t = np.clip((x_coords - mid_x) / half_span, -1.0, 1.0)
    cosine_blend = np.cos(0.5 * np.pi * t)
    curve = float(torso_h) * (0.035 * cosine_blend - 0.015 * (1.0 - cosine_blend))
    y_line = np.clip(np.rint(mid_y + slope * (x_coords - mid_x) + curve), 1, height - 1)
    return y_line.astype(np.int32)[None, :]


def _fill_enclosed_background_holes(
    label_map: np.ndarray,
    enclosing_mask: np.ndarray,
    *,
    max_area_ratio: float = 0.04,
) -> np.ndarray:
    """Fill small background islands enclosed strictly by torso/garment regions.

    Checks the 1-pixel boundary ring of each non-border background component and
    fills it only when every neighbor belongs to ``enclosing_mask`` (preserving
    real arm-to-torso armpit pockets adjacent to ``arms`` or ``hair``).
    """
    bg_u8 = (label_map == 0).astype(np.uint8)
    if not np.any(bg_u8):
        return np.zeros(label_map.shape, dtype=bool)

    height, width = label_map.shape
    max_hole_area = max(16, int(round(height * width * max_area_ratio)))
    num_labels, comp_map, stats, _ = cv2.connectedComponentsWithStats(bg_u8, connectivity=4)
    if num_labels <= 1:
        return np.zeros(label_map.shape, dtype=bool)

    filled = np.zeros(label_map.shape, dtype=bool)
    ring_kernel = np.ones((3, 3), dtype=np.uint8)

    for comp_id in range(1, num_labels):
        x, y, bw, bh, area = [int(v) for v in stats[comp_id]]
        if area <= 0 or area > max_hole_area:
            continue
        if x == 0 or y == 0 or (x + bw) >= width or (y + bh) >= height:
            continue

        # Inspect only the padded local bounding box to avoid full-frame morphology
        x0, y0 = max(0, x - 1), max(0, y - 1)
        x1, y1 = min(width, x + bw + 1), min(height, y + bh + 1)
        comp_patch = (comp_map[y0:y1, x0:x1] == comp_id).astype(np.uint8)
        ring_patch = (cv2.dilate(comp_patch, ring_kernel) > 0) & (comp_patch == 0)
        if not np.any(ring_patch):
            continue
        if bool(np.all(enclosing_mask[y0:y1, x0:x1][ring_patch])):
            filled[y0:y1, x0:x1] |= comp_patch > 0

    return filled


def _extract_raw_landmark_xy(
    pose_landmarks: dict[str, Any] | None,
    name: str,
    width: int,
    height: int,
) -> tuple[float, float, float, bool | None] | None:
    """Extract unclipped ``(px, py, visibility, explicit_in_frame)`` without border dropping."""
    if not pose_landmarks or name not in pose_landmarks:
        return None
    entry = pose_landmarks[name]
    if not isinstance(entry, dict):
        return None
    try:
        vis = float(entry.get("visibility", 0.0))
        if not math.isfinite(vis):
            return None
        if "px" in entry and "py" in entry:
            px = float(entry["px"])
            py = float(entry["py"])
        elif "x" in entry and "y" in entry:
            px = float(entry["x"]) * float(width)
            py = float(entry["y"]) * float(height)
        else:
            return None
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(px) and math.isfinite(py)):
        return None
    raw_in_frame = entry.get("in_frame")
    explicit_in_frame = raw_in_frame if isinstance(raw_in_frame, bool) else None
    return px, py, vis, explicit_in_frame


def _extract_landmark_px(
    pose_landmarks: dict[str, Any] | None,
    name: str,
    width: int,
    height: int,
    min_visibility: float = 0.40,
) -> tuple[int, int] | None:
    if not pose_landmarks or name not in pose_landmarks:
        return None
    entry = pose_landmarks[name]
    if not isinstance(entry, dict):
        return None
    if entry.get("visible") is False:
        return None
    raw = _extract_raw_landmark_xy(pose_landmarks, name, width, height)
    if raw is None:
        return None
    px_f, py_f, vis, explicit_in_frame = raw
    if vis < min_visibility:
        return None
    if explicit_in_frame is False:
        return None
    if px_f < 0.0 or px_f > float(width) or py_f < 0.0 or py_f > float(height):
        return None

    return (
        max(0, min(width - 1, int(round(px_f)))),
        max(0, min(height - 1, int(round(py_f)))),
    )


def _resolve_off_frame_wrist(
    pose_landmarks: dict[str, Any] | None,
    wrist_name: str,
    elbow_px: tuple[int, int] | None,
    width: int,
    height: int,
    shoulder_w: float,
) -> tuple[tuple[int, int], tuple[float, float]] | None:
    """Recover a slightly below-frame wrist and clip it cleanly to image bounds.

    Returns ``(clipped_exit_pt, raw_wrist_xy)`` when ``elbow_px`` is visible above
    the wrist, numerical wrist coordinates sit just below/at the bottom edge
    (<= 18% of height past ``height``), and the lateral angle stays anatomically
    coherent so masks never extend into unrelated background.
    """
    if elbow_px is None:
        return None
    raw = _extract_raw_landmark_xy(pose_landmarks, wrist_name, width, height)
    if raw is None:
        return None
    wx, wy, vis, explicit_in_frame = raw
    if vis < 0.10:
        return None

    is_below_frame = (wy >= float(height - 2)) or (
        explicit_in_frame is False and wy >= float(height) * 0.96
    )
    if not is_below_frame:
        return None
    if wy > float(height) * 1.18:
        return None
    if wy <= float(elbow_px[1]) + max(12.0, float(height) * 0.02):
        return None
    if wx < -0.18 * float(width) or wx > 1.18 * float(width):
        return None
    if abs(wx - float(elbow_px[0])) > max(float(width) * 0.45, shoulder_w * 1.2):
        return None

    raw_int = (int(round(wx)), int(round(wy)))
    ok, _, clipped_end = cv2.clipLine(
        (0, 0, max(1, width), max(1, height)),
        elbow_px,
        raw_int,
    )
    if not ok:
        return None
    return (int(clipped_end[0]), int(clipped_end[1])), (wx, wy)


def _reclassify_bottom_edge_forearm_hands(
    label_map: np.ndarray,
    *,
    arm_pairs: tuple[
        tuple[
            tuple[int, int] | None,
            tuple[int, int] | None,
            tuple[tuple[int, int], tuple[float, float]] | None,
        ],
        ...,
    ],
    shoulder_w: float,
    max_area_ratio: float = 0.01,
) -> tuple[np.ndarray, int]:
    """Reclassify tiny bottom-edge ``hands`` slivers as ``arms`` on wrist-cropped frames.

    Genuine in-frame hands, waist-level hands, components backed by a visible
    in-frame wrist, or components larger than ``max_area_ratio`` stay protected.
    """
    hands_id = FASHN_LABEL_TO_ID["hands"]
    arms_id = FASHN_LABEL_TO_ID["arms"]
    hands_u8 = (label_map == hands_id).astype(np.uint8)
    if not np.any(hands_u8):
        return label_map, 0

    off_frame_anchors: list[tuple[float, int]] = []
    visible_wrist_pts: list[tuple[int, int]] = []
    for el, in_wr, proj_wr in arm_pairs:
        if in_wr is not None:
            visible_wrist_pts.append(in_wr)
        elif el is not None and proj_wr is not None:
            exit_pt, _ = proj_wr
            off_frame_anchors.append((float(exit_pt[0]), int(el[1])))

    if not off_frame_anchors:
        return label_map, 0

    height, width = label_map.shape
    max_area = max(16, int(round(float(height * width) * max_area_ratio)))
    num_labels, comp_map, stats, centroids = cv2.connectedComponentsWithStats(
        hands_u8, connectivity=8
    )
    if num_labels <= 1:
        return label_map, 0

    horiz_tol = max(shoulder_w * 0.45, float(width) * 0.18, 24.0)
    wrist_guard_tol = max(shoulder_w * 0.35, float(width) * 0.15, 20.0)
    reclassify_mask = np.zeros((height, width), dtype=bool)
    reclassified_px = 0

    for comp_id in range(1, num_labels):
        _, y, _, bh, area = [int(v) for v in stats[comp_id]]
        if area <= 0 or area > max_area:
            continue
        if (y + bh) < height:
            continue

        cx = float(centroids[comp_id][0])
        cy = float(centroids[comp_id][1])

        if any(
            math.hypot(cx - float(wx), cy - float(wy)) <= wrist_guard_tol
            and wy <= (y + bh)
            for wx, wy in visible_wrist_pts
        ):
            continue

        if not any(abs(cx - ax) <= horiz_tol and el_y < y for ax, el_y in off_frame_anchors):
            continue

        reclassify_mask |= comp_map == comp_id
        reclassified_px += area

    if reclassified_px <= 0:
        return label_map, 0

    updated = label_map.copy()
    updated[reclassify_mask] = arms_id
    return updated, reclassified_px


def compose_vton_agnostic_mask(
    label_map: np.ndarray,
    *,
    tryon_region: str = "upper_body",
    garment_category: str = "",
    pose_landmarks: dict[str, Any] | None = None,
    min_pose_visibility: float = 0.40,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compose a CatVTON binary agnostic mask (255 = replace, 0 = keep).

    Combines pixel-level semantic classes from ``fashn-human-parser`` with
    optional anatomical landmarks from :class:`MediaPipePoseEstimator` to handle
    sleeves, collars, exposed torso skin, waist seams, and loose outerwear while
    strictly protecting face, hair, hands, footwear, eyewear, jewelry, bags,
    and non-target garments.
    """
    region = str(tryon_region or "upper_body").strip().lower()
    if region not in VALID_TRYON_REGIONS:
        raise HumanParserError(
            f"Unsupported tryon_region '{tryon_region}'. Expected one of {VALID_TRYON_REGIONS}."
        )

    if label_map.ndim != 2:
        raise HumanParserError(
            f"Expected 2D label map (H, W), got shape {label_map.shape}."
        )

    height, width = label_map.shape
    total_pixels = float(height * width)

    unique_ids, counts = np.unique(label_map, return_counts=True)
    label_pixel_ratios: dict[str, float] = {}
    detected_labels: list[str] = []
    for cid, cnt in zip(unique_ids.tolist(), counts.tolist()):
        name = FASHN_ID_TO_LABEL.get(int(cid), f"class_{cid}")
        detected_labels.append(name)
        label_pixel_ratios[name] = round(cnt / total_pixels, 4)

    # Pose landmarks used for waist bounds, sleeve corridors, and garment dilation scale
    ls = _extract_landmark_px(pose_landmarks, "left_shoulder", width, height, min_pose_visibility)
    rs = _extract_landmark_px(pose_landmarks, "right_shoulder", width, height, min_pose_visibility)
    le = _extract_landmark_px(pose_landmarks, "left_elbow", width, height, min_pose_visibility)
    re = _extract_landmark_px(pose_landmarks, "right_elbow", width, height, min_pose_visibility)
    lw = _extract_landmark_px(pose_landmarks, "left_wrist", width, height, min_pose_visibility)
    rw = _extract_landmark_px(pose_landmarks, "right_wrist", width, height, min_pose_visibility)
    lh = _extract_landmark_px(pose_landmarks, "left_hip", width, height, min_pose_visibility)
    rh = _extract_landmark_px(pose_landmarks, "right_hip", width, height, min_pose_visibility)

    shoulder_w = (
        max(24.0, float(abs(ls[0] - rs[0])))
        if (ls is not None and rs is not None)
        else max(24.0, width * 0.28)
    )
    l_proj_wr = (
        _resolve_off_frame_wrist(
            pose_landmarks, "left_wrist", le, width, height, shoulder_w
        )
        if lw is None
        else None
    )
    r_proj_wr = (
        _resolve_off_frame_wrist(
            pose_landmarks, "right_wrist", re, width, height, shoulder_w
        )
        if rw is None
        else None
    )
    effective_labels, bottom_forearm_reclassified_px = _reclassify_bottom_edge_forearm_hands(
        label_map,
        arm_pairs=((le, lw, l_proj_wr), (re, rw, r_proj_wr)),
        shoulder_w=shoulder_w,
    )
    projected_wrist_count = int(l_proj_wr is not None) + int(r_proj_wr is not None)

    if ls is not None and rs is not None and lh is not None and rh is not None:
        avg_shoulder_y = int(round((ls[1] + rs[1]) / 2.0))
        avg_hip_y = int(round((lh[1] + rh[1]) / 2.0))
        torso_h = max(48, avg_hip_y - avg_shoulder_y)
        waist_y = avg_hip_y
    else:
        avg_hip_y = int(round(height * 0.50))
        torso_h = int(round(height * 0.30))
        waist_y = avg_hip_y

    strict_protect = _mask_for_labels(effective_labels, _STRICT_PROTECT_LABELS)
    garment_cat_norm = str(garment_category or "").strip().lower().replace("-", "_")
    is_outerwear = garment_cat_norm in {"jackets", "coats", "outerwear"}
    is_long_sleeve = is_outerwear or garment_cat_norm in {"shirts", "dresses", ""}

    top_mask = _mask_for_labels(effective_labels, ("top",))
    dress_mask = _mask_for_labels(effective_labels, ("dress",))
    lower_garment_mask = _mask_for_labels(effective_labels, ("pants", "skirt", "belt"))
    arms_mask = _mask_for_labels(effective_labels, ("arms",))
    torso_mask = _mask_for_labels(effective_labels, ("torso",))
    legs_mask = _mask_for_labels(effective_labels, ("legs",))
    scarf_mask = _mask_for_labels(effective_labels, ("scarf",))
    jewelry_mask = _mask_for_labels(effective_labels, ("jewelry",))

    # Row-coordinate grid & anatomical curved waist hem boundary
    y_coords = np.arange(height, dtype=np.int32)[:, None]
    waist_curve = _build_waist_split_curve(
        width,
        height,
        waist_y=waist_y,
        torso_h=torso_h,
        shoulder_w=shoulder_w,
        lh=lh,
        rh=rh,
    )

    sleeve_corridor = np.zeros((height, width), dtype=np.uint8)
    arm_dilation_px = 0.0
    enclosed_holes = np.zeros_like(top_mask)

    if region == "upper_body":
        top_pixels = int(np.sum(top_mask))
        dress_pixels = int(np.sum(dress_mask))
        has_distinct_top = top_pixels > 0 and not (
            dress_pixels >= 5 * top_pixels and top_pixels < int(round(total_pixels * 0.005))
        )
        dress_upper = np.zeros_like(dress_mask)
        dress_lower = dress_mask
        if not has_distinct_top and np.any(dress_mask):
            dress_upper = dress_mask & (y_coords <= waist_curve)
            dress_lower = dress_mask & (y_coords > waist_curve)

        scarf_cutoff = np.minimum(height - 1, waist_curve + max(2, int(round(torso_h * 0.03))))
        scarf_upper = scarf_mask & (y_coords <= scarf_cutoff)
        scarf_lower = scarf_mask & (~scarf_upper)

        non_target_mask = lower_garment_mask | legs_mask | dress_lower | scarf_lower
        hole_envelope = top_mask | dress_upper | scarf_upper | torso_mask | jewelry_mask
        enclosed_holes = _fill_enclosed_background_holes(effective_labels, hole_envelope) & (~non_target_mask)

        clothing_core = top_mask | dress_upper | scarf_upper | enclosed_holes
        skin_replace = torso_mask
        arms_replace = arms_mask

        dilation_px = shoulder_w * (0.095 if is_outerwear else 0.065)
        skin_dilation_px = shoulder_w * (0.04 if is_outerwear else 0.025)
        arm_dilation_px = shoulder_w * (
            0.145 if is_outerwear else (0.115 if is_long_sleeve else 0.085)
        )
    elif region == "lower_body":
        dress_lower = np.zeros_like(dress_mask)
        dress_upper = dress_mask
        if not np.any(lower_garment_mask) and np.any(dress_mask):
            dress_split = np.maximum(1, waist_curve - int(round(torso_h * 0.10)))
            dress_lower = dress_mask & (y_coords >= dress_split)
            dress_upper = dress_mask & (y_coords < dress_split)

        clothing_core = lower_garment_mask | dress_lower
        skin_replace = legs_mask
        arms_replace = np.zeros_like(arms_mask)
        non_target_mask = top_mask | arms_mask | torso_mask | scarf_mask | dress_upper

        # Prevent leg-level dilation from creeping into upper torso
        if lh is not None and rh is not None:
            upper_bound = max(0, avg_hip_y - int(round(torso_h * 0.16)))
            skin_replace = skin_replace & (y_coords >= upper_bound)

        dilation_px = shoulder_w * 0.075
        skin_dilation_px = shoulder_w * 0.035
    else:
        # Dresses / full outfit replacement
        hole_envelope = (
            top_mask
            | dress_mask
            | lower_garment_mask
            | scarf_mask
            | torso_mask
            | legs_mask
            | jewelry_mask
        )
        enclosed_holes = _fill_enclosed_background_holes(effective_labels, hole_envelope)
        clothing_core = top_mask | dress_mask | lower_garment_mask | scarf_mask | enclosed_holes
        skin_replace = torso_mask | legs_mask
        arms_replace = arms_mask
        non_target_mask = np.zeros_like(clothing_core)

        dilation_px = shoulder_w * 0.08
        skin_dilation_px = shoulder_w * 0.035
        arm_dilation_px = shoulder_w * 0.125

    if region in {"upper_body", "dresses"}:
        upper_sleeve_w = max(12, int(round(shoulder_w * (0.42 if is_outerwear else 0.35 if is_long_sleeve else 0.28))))
        forearm_sleeve_w = max(10, int(round(shoulder_w * (0.40 if is_outerwear else 0.33 if is_long_sleeve else 0.25))))
        for sh, el, wr, proj_wr in ((ls, le, lw, l_proj_wr), (rs, re, rw, r_proj_wr)):
            arm_corridor = np.zeros((height, width), dtype=np.uint8)
            if el is not None and sh is not None:
                cv2.line(arm_corridor, sh, el, 255, thickness=upper_sleeve_w)
            if el is not None and wr is not None:
                cuff_x = int(round(el[0] + 0.90 * (wr[0] - el[0])))
                cuff_y = int(round(el[1] + 0.90 * (wr[1] - el[1])))
                cv2.line(
                    arm_corridor,
                    el,
                    (max(0, min(width - 1, cuff_x)), max(0, min(height - 1, cuff_y))),
                    255,
                    thickness=forearm_sleeve_w,
                )
                # Trim circular line-cap overshoot below the wrist joint so cuffs stay flush
                if wr[1] > el[1] and wr[1] < height - 1:
                    arm_corridor[wr[1] :, :] = 0
            elif el is not None and proj_wr is not None:
                clipped_exit, _ = proj_wr
                cv2.line(
                    arm_corridor,
                    el,
                    clipped_exit,
                    255,
                    thickness=forearm_sleeve_w,
                )
            sleeve_corridor = cv2.bitwise_or(sleeve_corridor, arm_corridor)

    core_u8 = clothing_core.astype(np.uint8) * 255
    skin_u8 = skin_replace.astype(np.uint8) * 255
    arms_u8 = arms_replace.astype(np.uint8) * 255

    k_core = _odd_kernel_size(dilation_px, minimum=5, maximum=41)
    k_skin = _odd_kernel_size(skin_dilation_px, minimum=3, maximum=21)

    dilated_core = cv2.dilate(
        core_u8,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_core, k_core)),
    )
    dilated_skin = cv2.dilate(
        skin_u8,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_skin, k_skin)),
    )

    combined = cv2.bitwise_or(dilated_core, dilated_skin)
    if np.any(arms_u8):
        k_arm = _odd_kernel_size(arm_dilation_px, minimum=5, maximum=49)
        dilated_arms = cv2.dilate(
            arms_u8,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_arm, k_arm)),
        )
        combined = cv2.bitwise_or(combined, dilated_arms)
    if np.any(sleeve_corridor):
        combined = cv2.bitwise_or(combined, sleeve_corridor)

    # Subtract protected face/hair/hands/feet/accessories and non-target clothes
    forbidden = (strict_protect | non_target_mask).astype(np.uint8) * 255
    cleaned = cv2.bitwise_and(combined, cv2.bitwise_not(forbidden))

    # Fill tiny morphological holes cleanly then re-enforce forbidden pixels
    close_k = _odd_kernel_size(shoulder_w * 0.035, minimum=3, maximum=15)
    cleaned = cv2.morphologyEx(
        cleaned,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)),
    )
    cleaned = cv2.bitwise_and(cleaned, cv2.bitwise_not(forbidden))
    _, binary_mask = cv2.threshold(cleaned, 127, 255, cv2.THRESH_BINARY)

    metadata = {
        "detected_labels": detected_labels,
        "label_pixel_ratios": label_pixel_ratios,
        "pose_guided": bool(ls is not None and rs is not None),
        "outerwear_expansion": is_outerwear,
        "enclosed_holes_filled_px": int(np.sum(enclosed_holes)),
        "bottom_forearm_reclassified_px": int(bottom_forearm_reclassified_px),
        "off_frame_wrists_projected": projected_wrist_count,
        "mask_coverage": round(float(np.mean(binary_mask > 0)), 4),
    }
    return binary_mask, metadata


class SegFormerHumanParser(HumanParsingHook):
    """Semantic human parser backed by ``fashn-ai/fashn-human-parser``."""

    model_name = "fashn-ai/fashn-human-parser"

    def __init__(
        self,
        config: HumanParserConfig | None = None,
        *,
        pose_estimator: PoseEstimationHook | None = None,
    ) -> None:
        self.config = config or HumanParserConfig(
            checkpoint_dir=str(default_human_parser_dir()),
            device=os.getenv("HUMAN_PARSER_DEVICE", "cpu").strip().lower() or "cpu",
        )
        self._pose_estimator = pose_estimator
        self._owns_pose_estimator = False
        self._lock = threading.Lock()
        self._model = None
        self._processor = None
        self._device: torch.device | None = None
        self._load_time_ms: float = 0.0

    def _checkpoint_dir(self) -> Path:
        raw = self.config.checkpoint_dir
        return Path(raw).expanduser().resolve() if raw else default_human_parser_dir()

    def _resolve_device(self) -> torch.device:
        req = (self.config.device or "cpu").strip().lower()
        if req == "cpu":
            return torch.device("cpu")
        if req == "mps":
            if not torch.backends.mps.is_available():
                raise HumanParserError(
                    "Apple MPS requested for SegFormerHumanParser, but MPS is unavailable."
                )
            return torch.device("mps")
        if req == "auto":
            return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        raise HumanParserError(f"Unsupported SegFormerHumanParser device: {req!r}")

    def is_loaded(self) -> bool:
        with self._lock:
            return self._model is not None and self._processor is not None

    def load(self) -> dict[str, Any]:
        """Load local ``fashn-human-parser`` config, processor, and weights offline."""
        with self._lock:
            if self._model is not None and self._processor is not None:
                return {
                    "model_name": self.model_name,
                    "device": str(self._device),
                    "load_time_ms": self._load_time_ms,
                }

            ckpt_dir = self._checkpoint_dir()
            required = ("config.json", "preprocessor_config.json", "model.safetensors")
            missing = [fn for fn in required if not (ckpt_dir / fn).is_file()]
            if missing:
                raise HumanParserCheckpointMissingError(
                    f"Missing fashn-human-parser files in '{ckpt_dir}': {missing}. "
                    "Run 'python -m ai_engine.tryon.checkpoints --component human-parser --download' first."
                )

            device = self._resolve_device()
            t0 = time.perf_counter()
            from transformers import SegformerForSemanticSegmentation

            try:
                from transformers import SegformerImageProcessorPil as _ProcessorCls
            except ImportError:
                from transformers import SegformerImageProcessor as _ProcessorCls

            processor = _ProcessorCls.from_pretrained(
                str(ckpt_dir),
                local_files_only=True,
            )
            model = SegformerForSemanticSegmentation.from_pretrained(
                str(ckpt_dir),
                local_files_only=True,
            )
            model.eval()
            model.to(device)

            self._processor = processor
            self._model = model
            self._device = device
            self._load_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "model_name": self.model_name,
                "device": str(device),
                "load_time_ms": self._load_time_ms,
            }

    def unload(self) -> None:
        """Release SegFormer model weights from RAM/MPS before diffusion inference."""
        with self._lock:
            model = self._model
            dev = self._device
            self._model = None
            self._processor = None
            self._device = None
            if model is not None:
                try:
                    model.to("cpu")
                except Exception:
                    pass
                del model
            gc.collect()
            if dev is not None and dev.type == "mps" and torch.backends.mps.is_available():
                torch.mps.synchronize()
                torch.mps.empty_cache()

    def close(self) -> None:
        self.unload()
        if self._owns_pose_estimator and self._pose_estimator is not None:
            close_fn = getattr(self._pose_estimator, "close", None)
            if callable(close_fn):
                close_fn()
            self._pose_estimator = None
            self._owns_pose_estimator = False

    def predict_label_map(self, image: Image.Image) -> tuple[np.ndarray, float]:
        """Run semantic segmentation and return (H, W) uint8 class ID map."""
        if not self.is_loaded():
            self.load()

        rgb = image.convert("RGB")
        width, height = rgb.size
        t0 = time.perf_counter()

        with self._lock:
            if self._model is None or self._processor is None or self._device is None:
                raise HumanParserError("SegFormerHumanParser failed to initialize.")

            inputs = self._processor(images=rgb, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(self._device)

            with torch.inference_mode():
                outputs = self._model(pixel_values=pixel_values)
                logits = outputs.logits  # (1, 18, h', w')
                upsampled = F.interpolate(
                    logits.float(),
                    size=(height, width),
                    mode="bilinear",
                    align_corners=False,
                )
                label_map = upsampled.argmax(dim=1).squeeze(0).to("cpu").numpy().astype(np.uint8)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return label_map, elapsed_ms

    def _resolve_pose_landmarks(
        self,
        rgb_image: Image.Image,
        artifact: PreprocessingArtifact | None = None,
    ) -> dict[str, Any] | None:
        if not self.config.use_pose_guidance:
            return None

        if artifact is not None:
            pose_meta = (artifact.metadata or {}).get("pose_analysis")
            if isinstance(pose_meta, dict) and isinstance(pose_meta.get("landmarks"), dict):
                return pose_meta["landmarks"]

        estimator = self._pose_estimator
        if estimator is None:
            from ai_engine.preprocessing.pose_estimator import MediaPipePoseEstimator

            estimator = MediaPipePoseEstimator()
            self._pose_estimator = estimator
            self._owns_pose_estimator = True

        try:
            if artifact is not None and artifact.normalized_image_ref:
                pose_res = estimator.estimate_pose(artifact)
            else:
                rgb_arr = np.ascontiguousarray(np.array(rgb_image.convert("RGB"), dtype=np.uint8))
                pose_res = estimator.estimate_pose_from_rgb(rgb_arr)
            if isinstance(pose_res, dict) and isinstance(pose_res.get("landmarks"), dict):
                return pose_res["landmarks"]
        except Exception:
            # Semantic parsing remains fully functional even if pose landmarks are unavailable
            return None
        return None

    def parse_human(self, artifact: PreprocessingArtifact) -> dict[str, Any]:
        """Implement HumanParsingHook for PreprocessingArtifact."""
        image_path = artifact.normalized_image_ref
        if not image_path or not os.path.isfile(image_path):
            raise HumanParserError(
                f"Person image file does not exist: '{image_path}'."
            )

        meta = artifact.metadata or {}
        tryon_region = str(meta.get("tryon_region") or "upper_body").strip().lower()
        garment_category = str(meta.get("garment_category") or "").strip().lower()

        with Image.open(image_path) as img:
            rgb_img = img.convert("RGB")
            landmarks = self._resolve_pose_landmarks(rgb_img, artifact=artifact)
            result = self.generate_agnostic_mask(
                rgb_img,
                tryon_region=tryon_region,
                garment_category=garment_category,
                pose_landmarks=landmarks,
            )

        if artifact.human_parse_mask_ref:
            os.makedirs(
                os.path.dirname(os.path.abspath(artifact.human_parse_mask_ref)),
                exist_ok=True,
            )
            result["mask_image"].save(artifact.human_parse_mask_ref, format="PNG")

        artifact.metadata["human_parsing"] = {
            k: v
            for k, v in result.items()
            if k not in {"mask_image", "mask_png_bytes", "label_map"}
        }
        return result

    def generate_agnostic_mask(
        self,
        image: Image.Image,
        *,
        tryon_region: str = "upper_body",
        garment_category: str = "",
        pose_landmarks: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Generate semantic label map + CatVTON binary agnostic mask."""
        t_total = time.perf_counter()
        rgb = image.convert("RGB")
        width, height = rgb.size

        if pose_landmarks is None and self.config.use_pose_guidance:
            pose_landmarks = self._resolve_pose_landmarks(rgb)

        label_map, infer_ms = self.predict_label_map(rgb)
        binary_mask, comp_meta = compose_vton_agnostic_mask(
            label_map,
            tryon_region=tryon_region,
            garment_category=garment_category,
            pose_landmarks=pose_landmarks,
            min_pose_visibility=self.config.min_pose_visibility,
        )

        mask_image = Image.fromarray(binary_mask)
        png_buf = BytesIO()
        mask_image.save(png_buf, format="PNG")
        total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)

        return {
            "mask_image": mask_image,
            "mask_png_bytes": png_buf.getvalue(),
            "label_map": label_map,
            "method": "segformer_fashn_human_parser",
            "model_name": self.model_name,
            "device": str(self._device or self.config.device),
            "experimental": False,
            "semantic_parsing": True,
            "tryon_region": str(tryon_region or "upper_body").strip().lower(),
            "garment_category": str(garment_category or "").strip().lower(),
            "image_dimensions": {"width": width, "height": height},
            "inference_time_ms": infer_ms,
            "processing_time_ms": total_ms,
            **comp_meta,
        }
