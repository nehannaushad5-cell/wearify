"""Garment-only photometric tone anchor for post-VTON colour fidelity refinement.

When diffusion adapters (such as SD 1.5-based CatVTON) compress extreme fabric
luminance (e.g., pure black pulled toward warm charcoal) or shift saturated tones
relative to the input garment cutout, this module calibrates colour bias strictly
inside SegFormer-parsed target clothing pixels intersected with the try-on agnostic
mask. Skin, face, hair, arms, hands, non-target clothing, and background pixels remain
bit-identical (`alpha == 0.0`).
"""

from __future__ import annotations

from io import BytesIO
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ai_engine.preprocessing.human_parser import FASHN_LABEL_TO_ID
from ai_engine.tryon.catvton_adapter import resize_and_crop

TARGET_CLOTH_LABELS_BY_REGION: dict[str, tuple[str, ...]] = {
    "upper_body": ("top", "dress", "scarf"),
    "lower_body": ("pants", "skirt", "dress"),
    "dresses": ("dress", "top", "pants", "skirt"),
}

_PROTECTED_LABELS: tuple[str, ...] = (
    "face",
    "hair",
    "hat",
    "glasses",
    "arms",
    "hands",
    "torso",
    "legs",
    "feet",
    "jewelry",
    "bag",
)


def _extract_garment_foreground_lab(garment_image: Image.Image) -> np.ndarray | None:
    """Extract LAB values `[N, 3]` from true garment foreground pixels only."""
    has_alpha = garment_image.mode in {"RGBA", "LA"} or (
        garment_image.mode == "P" and "transparency" in garment_image.info
    )
    if has_alpha:
        rgba = np.array(garment_image.convert("RGBA"), dtype=np.uint8)
        fg_mask = rgba[:, :, 3] >= 200
        if not np.any(fg_mask):
            fg_mask = rgba[:, :, 3] >= 128
        if not np.any(fg_mask):
            return None
        bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        return lab[fg_mask]

    # RGB fallback when segmented RGBA is absent: exclude outer flat studio border
    rgb = np.array(garment_image.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    border = max(2, int(round(min(h, w) * 0.04)))
    border_vals = np.concatenate(
        [
            lab[:border, :, :].reshape(-1, 3),
            lab[-border:, :, :].reshape(-1, 3),
            lab[:, :border, :].reshape(-1, 3),
            lab[:, -border:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_med = np.median(border_vals, axis=0)
    dist = np.linalg.norm(lab - bg_med, axis=2)
    fg_mask = dist > 14.0
    if int(np.sum(fg_mask)) >= max(64, int(0.03 * h * w)):
        return lab[fg_mask]

    # Predominantly white-on-white RGB shirt without alpha: sample central torso patch
    center_lab = lab[int(h * 0.30) : int(h * 0.72), int(w * 0.32) : int(w * 0.68)]
    return center_lab.reshape(-1, 3) if center_lab.size else None


def _resolve_target_clothing_mask(
    parsed_labels: np.ndarray,
    person_mask: Image.Image,
    *,
    tryon_region: str,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strict boolean cloth region and strictly inward-clamped feather alpha."""
    region_norm = (tryon_region or "upper_body").strip().lower()
    target_names = TARGET_CLOTH_LABELS_BY_REGION.get(region_norm, ("top",))

    cloth_mask = np.zeros((height, width), dtype=bool)
    for name in target_names:
        cloth_mask |= parsed_labels == FASHN_LABEL_TO_ID[name]

    protect_mask = np.zeros((height, width), dtype=bool)
    for name in _PROTECTED_LABELS:
        protect_mask |= parsed_labels == FASHN_LABEL_TO_ID[name]

    # Non-target clothing should never be adjusted when replacing upper or lower body alone
    if region_norm == "upper_body":
        for name in ("pants", "skirt", "belt"):
            protect_mask |= parsed_labels == FASHN_LABEL_TO_ID[name]
    elif region_norm == "lower_body":
        for name in ("top", "scarf"):
            protect_mask |= parsed_labels == FASHN_LABEL_TO_ID[name]

    mask_cropped = resize_and_crop(
        person_mask.convert("L"), (width, height), resample=Image.Resampling.NEAREST
    )
    in_tryon_mask = np.array(mask_cropped) >= 128

    strict_region = cloth_mask & in_tryon_mask & (~protect_mask)
    if not np.any(strict_region):
        return strict_region, np.zeros((height, width), dtype=np.float32)

    region_float = strict_region.astype(np.float32)
    blurred = cv2.GaussianBlur(region_float, (7, 7), sigmaX=1.8)
    alpha = np.where(strict_region, np.minimum(blurred, region_float), 0.0).astype(np.float32)
    return strict_region, alpha


def apply_garment_tone_anchor(
    generated_image: Image.Image,
    garment_image: Image.Image,
    person_mask: Image.Image,
    parser: Any,
    *,
    tryon_region: str = "upper_body",
) -> tuple[Image.Image, dict[str, Any]]:
    """Anchor garment colour/luminance strictly inside parsed target clothing pixels.

    Preserves natural folds, fabric grain, highlights, seams, white graphics, and
    multi-colour patterns while guaranteeing zero pixel modification outside the
    target garment mask.
    """
    t0 = time.perf_counter()
    rgb_img = generated_image.convert("RGB")
    gen_np = np.array(rgb_img, dtype=np.uint8)
    height, width = gen_np.shape[:2]

    parsed_labels, parse_ms = parser.predict_label_map(rgb_img)
    strict_region, alpha = _resolve_target_clothing_mask(
        parsed_labels,
        person_mask,
        tryon_region=tryon_region,
        width=width,
        height=height,
    )

    if int(np.sum(strict_region)) < 250:
        return rgb_img, {
            "applied": False,
            "reason": "insufficient_target_pixels",
            "parse_ms": parse_ms,
            "processing_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    fg_lab_vals = _extract_garment_foreground_lab(garment_image)
    if fg_lab_vals is None or fg_lab_vals.shape[0] < 32:
        return rgb_img, {
            "applied": False,
            "reason": "insufficient_garment_foreground",
            "parse_ms": parse_ms,
            "processing_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    l_in_med = float(np.median(fg_lab_vals[:, 0]))
    a_in_med = float(np.median(fg_lab_vals[:, 1]))
    b_in_med = float(np.median(fg_lab_vals[:, 2]))
    pixel_chromas = np.hypot(fg_lab_vals[:, 1] - 128.0, fg_lab_vals[:, 2] - 128.0)
    in_chroma = float(np.median(pixel_chromas))
    p80_chroma = float(np.percentile(pixel_chromas, 80))
    in_l_std = float(np.std(fg_lab_vals[:, 0]))

    is_monochrome = in_chroma < 10.0 and p80_chroma < 15.0
    is_patterned = (not is_monochrome) and (
        in_l_std > 28.0
        or float(np.std(fg_lab_vals[:, 1])) > 8.0
        or float(np.std(fg_lab_vals[:, 2])) > 10.0
    )

    gen_lab = cv2.cvtColor(cv2.cvtColor(gen_np, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2LAB).astype(
        np.float32
    )
    out_lab_vals = gen_lab[strict_region]

    l_out_med = float(np.median(out_lab_vals[:, 0]))
    a_out_med = float(np.median(out_lab_vals[:, 1]))
    b_out_med = float(np.median(out_lab_vals[:, 2]))

    l_diff = abs(l_in_med - l_out_med)
    a_diff = abs(a_in_med - a_out_med)
    b_diff = abs(b_in_med - b_out_med)

    if is_patterned and l_diff < 16.0:
        return rgb_img, {
            "applied": False,
            "reason": "patterned_already_faithful",
            "l_in": round(l_in_med, 1),
            "l_out": round(l_out_med, 1),
            "parse_ms": parse_ms,
            "processing_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    if l_diff < 5.0 and a_diff < 4.0 and b_diff < 4.0:
        return rgb_img, {
            "applied": False,
            "reason": "already_accurate",
            "l_in": round(l_in_med, 1),
            "l_out": round(l_out_med, 1),
            "parse_ms": parse_ms,
            "processing_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Blend gently toward reference luminance while retaining ambient lighting & shadows
    if is_monochrome:
        blend_strength = 0.84
        min_gamma = 0.25
        max_gamma = 2.05
    elif is_patterned:
        blend_strength = 0.50
        min_gamma = 0.65
        max_gamma = 1.35
    else:
        blend_strength = 0.62
        min_gamma = 0.65
        max_gamma = 1.30

    l_target = blend_strength * l_in_med + (1.0 - blend_strength) * l_out_med
    p_out = float(np.clip(l_out_med / 255.0, 0.04, 0.96))
    p_tgt = float(np.clip(l_target / 255.0, 0.04, 0.96))
    gamma = float(np.clip(np.log(p_tgt) / np.log(p_out), min_gamma, max_gamma))

    l_norm = np.clip(gen_lab[:, :, 0] / 255.0, 0.0, 1.0)
    l_gamma = (l_norm ** gamma) * 255.0

    # Protect contrasting printed logos/text on bright white or dark monochrome shirts
    has_high_contrast_prints = is_patterned or (
        l_in_med < 55.0 and float(np.percentile(out_lab_vals[:, 0], 95)) > 150.0
    ) or (
        l_in_med > 205.0 and float(np.percentile(out_lab_vals[:, 0], 5)) < 85.0
    )
    if has_high_contrast_prints:
        dist_from_base = np.abs(gen_lab[:, :, 0] - l_out_med)
        fabric_weight = np.exp(-0.5 * (dist_from_base / 48.0) ** 2).astype(np.float32)
    else:
        fabric_weight = np.ones_like(l_norm, dtype=np.float32)

    corrected_lab = gen_lab.copy()
    corrected_lab[:, :, 0] = (
        gen_lab[:, :, 0] + alpha * fabric_weight * (l_gamma - gen_lab[:, :, 0])
    )

    if is_monochrome:
        chroma_strength = 0.72 * alpha * fabric_weight
        corrected_lab[:, :, 1] = (
            gen_lab[:, :, 1] + chroma_strength * (a_in_med - gen_lab[:, :, 1])
        )
        corrected_lab[:, :, 2] = (
            gen_lab[:, :, 2] + chroma_strength * (b_in_med - gen_lab[:, :, 2])
        )
    elif not is_patterned:
        chroma_strength = 0.28 * alpha * fabric_weight
        corrected_lab[:, :, 1] = (
            gen_lab[:, :, 1] + chroma_strength * (a_in_med - a_out_med)
        )
        corrected_lab[:, :, 2] = (
            gen_lab[:, :, 2] + chroma_strength * (b_in_med - b_out_med)
        )

    corrected_u8 = np.clip(np.round(corrected_lab), 0, 255).astype(np.uint8)
    corrected_rgb = cv2.cvtColor(cv2.cvtColor(corrected_u8, cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2RGB)

    # Strict pixel-preservation invariant outside target garment mask
    zero_mask = alpha == 0.0
    corrected_rgb[zero_mask] = gen_np[zero_mask]

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return Image.fromarray(corrected_rgb), {
        "applied": True,
        "is_monochrome": is_monochrome,
        "is_patterned": is_patterned,
        "l_in": round(l_in_med, 1),
        "l_out": round(l_out_med, 1),
        "l_target": round(l_target, 1),
        "gamma": round(gamma, 3),
        "cloth_pixel_ratio": round(float(np.mean(strict_region)), 4),
        "parse_ms": parse_ms,
        "processing_time_ms": total_ms,
    }


def refine_tryon_output_bytes(
    output_image_bytes: bytes,
    *,
    garment_image_ref: str,
    person_mask_ref: str,
    parser: Any,
    tryon_region: str = "upper_body",
) -> tuple[bytes, dict[str, Any]]:
    """Apply ``apply_garment_tone_anchor`` to encoded PNG bytes and re-encode cleanly."""
    with Image.open(BytesIO(output_image_bytes)) as out_im:
        generated_rgb = out_im.convert("RGB")
    with Image.open(garment_image_ref) as g_im:
        garment_loaded = g_im.copy()
    with Image.open(person_mask_ref) as m_im:
        mask_loaded = m_im.convert("L")

    refined_img, meta = apply_garment_tone_anchor(
        generated_rgb,
        garment_loaded,
        mask_loaded,
        parser,
        tryon_region=tryon_region,
    )
    if not meta.get("applied"):
        return output_image_bytes, meta

    buf = BytesIO()
    refined_img.save(buf, format="PNG", optimize=True)
    return buf.getvalue(), meta
