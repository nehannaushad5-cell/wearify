"""Experiment B validated masked identity-preservation compositing for FASHN VTON v1.5.

Restores pixel-exact identity and unmodified regions (face, hair, background,
unoccluded hands, and non-target clothing) from the aligned person input while
strictly prioritizing generated garments, sleeves/cuffs overlapping hands, and
replaced garment boundaries (`interior_max_diff == 0`, `boundary_max_diff == 0`).
"""

from __future__ import annotations

from io import BytesIO
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ai_engine.preprocessing.human_parser import FASHN_LABEL_TO_ID
from ai_engine.tryon.fashn_vton.human_parser_compat import FashnHumanParser


_REGION_LABEL_SPECS: dict[str, dict[str, tuple[int, ...]]] = {
    "upper_body": {
        "out_garment": (
            FASHN_LABEL_TO_ID["top"],
            FASHN_LABEL_TO_ID["dress"],
            FASHN_LABEL_TO_ID["skirt"],
            FASHN_LABEL_TO_ID["belt"],
        ),
        "person_target": (
            FASHN_LABEL_TO_ID["top"],
            FASHN_LABEL_TO_ID["dress"],
            FASHN_LABEL_TO_ID["skirt"],
        ),
        "restore_clothes": (FASHN_LABEL_TO_ID["pants"],),
        "allow_in_restore_clothes_out": (
            FASHN_LABEL_TO_ID["background"],
            FASHN_LABEL_TO_ID["pants"],
        ),
        "limbs_and_skin": (
            FASHN_LABEL_TO_ID["arms"],
            FASHN_LABEL_TO_ID["torso"],
        ),
        "strict_protect_extremities": (FASHN_LABEL_TO_ID["hands"],),
    },
    "lower_body": {
        "out_garment": (
            FASHN_LABEL_TO_ID["skirt"],
            FASHN_LABEL_TO_ID["pants"],
            FASHN_LABEL_TO_ID["belt"],
        ),
        "person_target": (
            FASHN_LABEL_TO_ID["dress"],
            FASHN_LABEL_TO_ID["skirt"],
            FASHN_LABEL_TO_ID["pants"],
            FASHN_LABEL_TO_ID["belt"],
        ),
        "restore_clothes": (
            FASHN_LABEL_TO_ID["top"],
            FASHN_LABEL_TO_ID["scarf"],
        ),
        "allow_in_restore_clothes_out": (
            FASHN_LABEL_TO_ID["background"],
            FASHN_LABEL_TO_ID["top"],
            FASHN_LABEL_TO_ID["scarf"],
        ),
        "limbs_and_skin": (
            FASHN_LABEL_TO_ID["legs"],
            FASHN_LABEL_TO_ID["torso"],
        ),
        "strict_protect_extremities": (
            FASHN_LABEL_TO_ID["hands"],
            FASHN_LABEL_TO_ID["feet"],
        ),
    },
    "dresses": {
        "out_garment": (
            FASHN_LABEL_TO_ID["top"],
            FASHN_LABEL_TO_ID["dress"],
            FASHN_LABEL_TO_ID["skirt"],
            FASHN_LABEL_TO_ID["pants"],
            FASHN_LABEL_TO_ID["belt"],
        ),
        "person_target": (
            FASHN_LABEL_TO_ID["top"],
            FASHN_LABEL_TO_ID["dress"],
            FASHN_LABEL_TO_ID["skirt"],
            FASHN_LABEL_TO_ID["pants"],
            FASHN_LABEL_TO_ID["belt"],
        ),
        "restore_clothes": (),
        "allow_in_restore_clothes_out": (FASHN_LABEL_TO_ID["background"],),
        "limbs_and_skin": (
            FASHN_LABEL_TO_ID["arms"],
            FASHN_LABEL_TO_ID["legs"],
            FASHN_LABEL_TO_ID["torso"],
        ),
        "strict_protect_extremities": (
            FASHN_LABEL_TO_ID["hands"],
            FASHN_LABEL_TO_ID["feet"],
        ),
    },
}


def build_identity_alpha(
    seg_person: np.ndarray,
    seg_out: np.ndarray,
    *,
    tryon_region: str = "upper_body",
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Build smooth [0, 1] alpha mask restoring person identity without overwriting garments."""
    region_key = (tryon_region or "upper_body").strip().lower()
    spec = _REGION_LABEL_SPECS.get(region_key, _REGION_LABEL_SPECS["upper_body"])

    out_garment = np.isin(seg_out, spec["out_garment"])
    person_target = np.isin(seg_person, spec["person_target"])
    person_cloth_replaced = person_target & ~out_garment

    # Strictly protect generated garment boundary and replaced original garment footprint
    k_garm = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_garm_hard = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_old = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    garment_guard = cv2.dilate(out_garment.astype(np.uint8), k_garm).astype(bool)
    garment_hard_guard = cv2.dilate(out_garment.astype(np.uint8), k_garm_hard).astype(bool)
    old_cloth_guard = cv2.dilate(person_cloth_replaced.astype(np.uint8), k_old).astype(bool)

    out_limbs = np.isin(seg_out, spec["limbs_and_skin"])
    person_limbs = np.isin(seg_person, spec["limbs_and_skin"])

    face_id = FASHN_LABEL_TO_ID["face"]
    hair_id = FASHN_LABEL_TO_ID["hair"]
    bg_id = FASHN_LABEL_TO_ID["background"]

    m_face = (seg_person == face_id) & (seg_out == face_id) & ~garment_guard
    m_hair = (seg_person == hair_id) & (seg_out == hair_id) & ~garment_guard
    m_bg = (
        (seg_person == bg_id)
        & np.isin(seg_out, spec["allow_in_restore_clothes_out"])
        & ~garment_guard
        & ~old_cloth_guard
    )

    if spec["restore_clothes"]:
        m_non_target_cloth = (
            np.isin(seg_person, spec["restore_clothes"])
            & np.isin(seg_out, spec["allow_in_restore_clothes_out"])
            & ~garment_guard
            & ~old_cloth_guard
        )
    else:
        m_non_target_cloth = np.zeros_like(m_face, dtype=bool)

    m_extremities = (
        np.isin(seg_person, spec["strict_protect_extremities"])
        & np.isin(seg_out, spec["strict_protect_extremities"])
        & ~garment_guard
    )
    if region_key in {"lower_body", "dresses"}:
        m_extremities &= ~old_cloth_guard

    # Merge restored domains before closing so adjacent domains never show boundary seams
    combined = (m_face | m_hair | m_bg | m_non_target_cloth | m_extremities).astype(np.uint8)
    closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
    closed &= ~(
        garment_guard
        | old_cloth_guard
        | out_limbs
        | (person_limbs & ~(m_face | m_extremities))
    )

    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    deep_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    eroded = cv2.erode(closed.astype(np.uint8), k_erode).astype(np.float32)
    alpha = cv2.GaussianBlur(eroded, (9, 9), sigmaX=2.0, sigmaY=2.0)
    deep_core = cv2.erode(closed.astype(np.uint8), deep_k).astype(bool)
    alpha[deep_core] = 1.0

    # Absolute safety gates: never overwrite generated garment or newly exposed garment zone
    alpha[garment_hard_guard] = 0.0
    alpha[old_cloth_guard] = 0.0
    strict_limbs = out_limbs & ~cv2.dilate(
        (m_face | m_extremities).astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
    ).astype(bool)
    alpha[strict_limbs] = 0.0
    alpha = np.clip(alpha, 0.0, 1.0)

    parts = {
        "m_face": m_face,
        "m_hair": m_hair,
        "m_bg": m_bg,
        "m_non_target_cloth": m_non_target_cloth,
        "m_extremities": m_extremities,
        "out_garment": out_garment,
    }
    return alpha, parts


def apply_identity_preservation(
    person_aligned: Image.Image,
    generated_image: Image.Image,
    *,
    parser: Any | None = None,
    checkpoint_dir: str | None = None,
    tryon_region: str = "upper_body",
    seg_person: np.ndarray | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Composite aligned person identity regions onto FASHN try-on output."""
    t0 = time.perf_counter()
    p_rgb = person_aligned.convert("RGB")
    g_rgb = generated_image.convert("RGB")
    if p_rgb.size != g_rgb.size:
        p_rgb = p_rgb.resize(g_rgb.size, Image.Resampling.LANCZOS)

    p_np = np.array(p_rgb, dtype=np.uint8)
    g_np = np.array(g_rgb, dtype=np.uint8)

    owns_parser = False
    active_parser = parser
    if active_parser is None:
        active_parser = FashnHumanParser(model_id=checkpoint_dir, device="cpu")
        owns_parser = True

    try:
        if seg_person is None or seg_person.shape != p_np.shape[:2]:
            seg_person_arr = active_parser.predict(p_np)
        else:
            seg_person_arr = seg_person
        seg_out_arr = active_parser.predict(g_np)
    finally:
        if owns_parser and hasattr(active_parser, "close"):
            active_parser.close()

    alpha, parts = build_identity_alpha(
        seg_person_arr,
        seg_out_arr,
        tryon_region=tryon_region,
    )
    a3 = alpha[:, :, None]
    comp = np.clip(
        np.rint(p_np.astype(np.float32) * a3 + g_np.astype(np.float32) * (1.0 - a3)),
        0,
        255,
    ).astype(np.uint8)

    out_garm = parts["out_garment"]
    g_int = cv2.erode(out_garm.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    g_bdr = out_garm & ~g_int

    def _max_diff(mask: np.ndarray) -> int:
        if not np.any(mask):
            return 0
        return int(np.max(np.abs(comp.astype(np.int16) - g_np.astype(np.int16))[mask]))

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return Image.fromarray(comp), {
        "applied": True,
        "tryon_region": (tryon_region or "upper_body").strip().lower(),
        "restored_ratio": round(float(np.mean(alpha > 0.5)), 4),
        "face_pixels": int(np.sum(parts["m_face"])),
        "hair_pixels": int(np.sum(parts["m_hair"])),
        "extremities_pixels": int(np.sum(parts["m_extremities"])),
        "garment_interior_max_diff": _max_diff(g_int),
        "garment_boundary_max_diff": _max_diff(g_bdr),
        "processing_time_ms": elapsed_ms,
    }


def refine_fashn_identity_bytes(
    person_aligned_bytes_or_img: bytes | Image.Image,
    generated_image_bytes: bytes,
    *,
    parser: Any | None = None,
    checkpoint_dir: str | None = None,
    tryon_region: str = "upper_body",
    seg_person: np.ndarray | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Apply identity-preservation compositing to encoded PNG bytes and re-encode cleanly."""
    if isinstance(person_aligned_bytes_or_img, Image.Image):
        person_img = person_aligned_bytes_or_img.convert("RGB")
    else:
        with Image.open(BytesIO(person_aligned_bytes_or_img)) as pim:
            person_img = pim.convert("RGB")

    with Image.open(BytesIO(generated_image_bytes)) as gim:
        gen_img = gim.convert("RGB")

    comp_img, meta = apply_identity_preservation(
        person_img,
        gen_img,
        parser=parser,
        checkpoint_dir=checkpoint_dir,
        tryon_region=tryon_region,
        seg_person=seg_person,
    )

    buf = BytesIO()
    comp_img.save(buf, format="PNG", optimize=True)
    return buf.getvalue(), meta
