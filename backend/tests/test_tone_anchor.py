from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest

from ai_engine.preprocessing.human_parser import (
    FASHN_LABEL_TO_ID,
    default_human_parser_dir,
)
from ai_engine.tryon.tone_anchor import apply_garment_tone_anchor
from app.extensions import db
from app.models import Garment, User, UserPhoto
from app.services.storage_service import save_user_image
from app.services.tryon_service import wait_for_pending_tryon_jobs

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_PROFILE_PHOTO = REPO_ROOT / "frontend" / "src" / "assets" / "demo" / "profile-photo.jpg"


class _StubParser:
    def __init__(self, label_map: np.ndarray) -> None:
        self._label_map = label_map

    def predict_label_map(self, image: Image.Image) -> tuple[np.ndarray, float]:
        assert image.mode == "RGB"
        return self._label_map, 1.25


def _build_synthetic_tryon_scene(
    base_shirt_rgb: tuple[int, int, int],
    *,
    width: int = 240,
    height: int = 320,
    with_dark_logo: bool = False,
    with_stripes: bool = False,
) -> tuple[Image.Image, Image.Image, np.ndarray]:
    """Construct synthetic person output + tryon mask + exact SegFormer label map with folds."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    lbl = np.zeros((height, width), dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)

    # Studio tan wall background (protected)
    arr[:, :] = (218, 210, 192)

    # Face, hair, torso neck, arms, hands, pants (all protected in upper_body test)
    arr[18:56, 98:142] = (176, 128, 96)
    lbl[18:56, 98:142] = FASHN_LABEL_TO_ID["face"]

    arr[10:28, 94:146] = (24, 22, 22)
    lbl[10:28, 94:146] = FASHN_LABEL_TO_ID["hair"]

    arr[56:72, 106:134] = (170, 122, 92)
    lbl[56:72, 106:134] = FASHN_LABEL_TO_ID["torso"]

    arr[88:192, 48:74] = (172, 124, 94)
    lbl[88:192, 48:74] = FASHN_LABEL_TO_ID["arms"]
    arr[88:192, 166:192] = (172, 124, 94)
    lbl[88:192, 166:192] = FASHN_LABEL_TO_ID["arms"]

    arr[192:216, 48:74] = (168, 120, 90)
    lbl[192:216, 48:74] = FASHN_LABEL_TO_ID["hands"]
    arr[192:216, 166:192] = (168, 120, 90)
    lbl[192:216, 166:192] = FASHN_LABEL_TO_ID["hands"]

    arr[196:308, 82:158] = (54, 58, 66)
    lbl[196:308, 82:158] = FASHN_LABEL_TO_ID["pants"]

    # Upper-body try-on agnostic mask encloses neck + torso + upper arms/sleeves
    mask[56:196, 48:192] = 255

    # Target top shirt with realistic vertical fold shading (+12 highlights / -12 shadows)
    x_grid = np.arange(width, dtype=np.float32)[None, :]
    fold_delta = (12.0 * np.sin((x_grid - 74.0) * 0.16)).astype(np.int16)
    shirt_y0, shirt_y1, shirt_x0, shirt_x1 = 72, 196, 74, 166
    for ch in range(3):
        channel_patch = np.clip(
            int(base_shirt_rgb[ch]) + fold_delta[:, shirt_x0:shirt_x1],
            0,
            255,
        ).astype(np.uint8)
        arr[shirt_y0:shirt_y1, shirt_x0:shirt_x1, ch] = channel_patch
    lbl[shirt_y0:shirt_y1, shirt_x0:shirt_x1] = FASHN_LABEL_TO_ID["top"]

    if with_dark_logo:
        arr[102:130, 96:144] = (20, 20, 22)

    if with_stripes:
        for col in range(shirt_x0, shirt_x1, 14):
            arr[shirt_y0:shirt_y1, col : min(shirt_x1, col + 5)] = (22, 120, 118)
            if col + 7 < shirt_x1:
                arr[shirt_y0:shirt_y1, col + 7 : min(shirt_x1, col + 10)] = (196, 144, 48)

    return Image.fromarray(arr), Image.fromarray(mask), lbl


def _make_garment_rgba(
    fill_rgb: tuple[int, int, int],
    *,
    width: int = 160,
    height: int = 180,
    with_dark_logo: bool = False,
    with_stripes: bool = False,
) -> Image.Image:
    rgba = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(rgba)
    draw.rectangle([28, 22, 132, 160], fill=(*fill_rgb, 255))
    if with_dark_logo:
        draw.rectangle([50, 56, 110, 84], fill=(16, 16, 18, 255))
    if with_stripes:
        for col in range(32, 128, 14):
            draw.rectangle([col, 22, min(132, col + 5), 160], fill=(22, 120, 118, 255))
            if col + 7 < 132:
                draw.rectangle([col + 7, 22, min(132, col + 10), 160], fill=(196, 144, 48, 255))
    return rgba


def test_tone_anchor_five_garment_categories_and_strict_outside_pixel_isolation():
    # 1. White Graphic: skips unchanged when white already matches, protects black graphic if lifted
    g_white_logo = _make_garment_rgba((240, 240, 244), with_dark_logo=True)
    out_white_good, mask_w, lbl_w = _build_synthetic_tryon_scene((239, 238, 242), with_dark_logo=True)
    res_w_good, meta_w_good = apply_garment_tone_anchor(
        out_white_good, g_white_logo, mask_w, _StubParser(lbl_w), tryon_region="upper_body"
    )
    assert meta_w_good["applied"] is False
    assert np.array_equal(np.array(res_w_good), np.array(out_white_good))

    out_white_grey, mask_wg, lbl_wg = _build_synthetic_tryon_scene((165, 160, 155), with_dark_logo=True)
    res_w_lifted, meta_w_lifted = apply_garment_tone_anchor(
        out_white_grey, g_white_logo, mask_wg, _StubParser(lbl_wg), tryon_region="upper_body"
    )
    assert meta_w_lifted["applied"] is True
    lifted_arr = np.array(res_w_lifted)
    orig_wg_arr = np.array(out_white_grey)
    # Shirt fabric becomes clean bright white while dark chest logo stays dark and outside pixels stay identical
    assert float(np.median(lifted_arr[150:182, 95:145])) > 210.0
    assert float(np.median(lifted_arr[108:124, 102:138])) < 55.0
    assert np.array_equal(lifted_arr[lbl_wg != FASHN_LABEL_TO_ID["top"]], orig_wg_arr[lbl_wg != FASHN_LABEL_TO_ID["top"]])

    # 2. Pitch Black garment: restores natural black cotton (~22-34) without crushing folds, zero outside change
    g_black = _make_garment_rgba((20, 20, 20))
    out_black, mask_b, lbl_b = _build_synthetic_tryon_scene((74, 70, 66))
    res_black, meta_b = apply_garment_tone_anchor(
        out_black, g_black, mask_b, _StubParser(lbl_b), tryon_region="upper_body"
    )
    assert meta_b["applied"] is True
    b_arr = np.array(res_black)
    orig_b_arr = np.array(out_black)
    chest_patch = b_arr[100:170, 90:150]
    assert 18.0 <= float(np.median(chest_patch)) <= 36.0
    assert float(np.std(chest_patch)) > 2.0  # fabric fold shading preserved, not flat black
    assert np.array_equal(b_arr[lbl_b != FASHN_LABEL_TO_ID["top"]], orig_b_arr[lbl_b != FASHN_LABEL_TO_ID["top"]])

    # 3. Crimson Red garment: accurate red tone & zero outside diff
    g_red = _make_garment_rgba((162, 20, 28))
    out_red, mask_r, lbl_r = _build_synthetic_tryon_scene((176, 48, 52))
    res_red, meta_r = apply_garment_tone_anchor(
        out_red, g_red, mask_r, _StubParser(lbl_r), tryon_region="upper_body"
    )
    assert meta_r["applied"] is True
    r_arr = np.array(res_red)
    orig_r_arr = np.array(out_red)
    red_med = np.median(r_arr[100:170, 90:150], axis=(0, 1))
    assert red_med[0] > 145 and red_med[1] < 40 and red_med[2] < 45
    assert np.array_equal(r_arr[lbl_r != FASHN_LABEL_TO_ID["top"]], orig_r_arr[lbl_r != FASHN_LABEL_TO_ID["top"]])

    # 4. Royal Blue garment: deepens cobalt fidelity cleanly without muting blue or changing skin/wall
    g_blue = _make_garment_rgba((32, 79, 168))
    out_blue, mask_bl, lbl_bl = _build_synthetic_tryon_scene((64, 114, 184))
    res_blue, meta_bl = apply_garment_tone_anchor(
        out_blue, g_blue, mask_bl, _StubParser(lbl_bl), tryon_region="upper_body"
    )
    assert meta_bl["applied"] is True
    bl_arr = np.array(res_blue)
    orig_bl_arr = np.array(out_blue)
    blue_med = np.median(bl_arr[100:170, 90:150], axis=(0, 1))
    assert blue_med[0] < 50 and 70 <= blue_med[1] <= 102 and blue_med[2] >= 155
    assert np.array_equal(bl_arr[lbl_bl != FASHN_LABEL_TO_ID["top"]], orig_bl_arr[lbl_bl != FASHN_LABEL_TO_ID["top"]])

    # 5. Printed / Striped garment: preserves crisp multi-colour motif untouched
    g_printed = _make_garment_rgba((232, 230, 224), with_stripes=True)
    out_printed, mask_p, lbl_p = _build_synthetic_tryon_scene((228, 226, 220), with_stripes=True)
    res_printed, meta_p = apply_garment_tone_anchor(
        out_printed, g_printed, mask_p, _StubParser(lbl_p), tryon_region="upper_body"
    )
    assert meta_p["applied"] is False
    assert meta_p["reason"] == "patterned_already_faithful"
    assert np.array_equal(np.array(res_printed), np.array(out_printed))


def test_tone_anchor_lower_body_isolation_and_rgb_garment_fallback():
    out_scene, mask_im, lbl = _build_synthetic_tryon_scene((230, 230, 235))
    # Lower-body mask covers ONLY pants (y=196:308), leaving top & torso strictly untouched
    lower_mask = np.zeros_like(np.array(mask_im))
    lower_mask[196:308, 70:170] = 255

    # RGB-only dark black trousers photo on pure white studio border (no alpha channel)
    rgb_trousers = Image.new("RGB", (180, 200), (255, 255, 255))
    ImageDraw.Draw(rgb_trousers).rectangle([40, 24, 140, 176], fill=(18, 18, 20))

    res_lower, meta_lower = apply_garment_tone_anchor(
        out_scene,
        rgb_trousers,
        Image.fromarray(lower_mask),
        _StubParser(lbl),
        tryon_region="lower_body",
    )
    assert meta_lower["applied"] is True
    res_arr = np.array(res_lower)
    orig_arr = np.array(out_scene)
    # Pants darkened cleanly, while upper-body top shirt & face & wall stay exact
    assert float(np.median(res_arr[220:280, 95:145])) < 35.0
    assert np.array_equal(res_arr[lbl != FASHN_LABEL_TO_ID["pants"]], orig_arr[lbl != FASHN_LABEL_TO_ID["pants"]])


def test_tryon_service_integrates_real_segformer_tone_anchor_and_config_toggle(app, client):
    ckpt_dir = default_human_parser_dir()
    if not (ckpt_dir / "model.safetensors").is_file():
        pytest.skip("Local fashn-human-parser checkpoint not downloaded.")

    app.config["HUMAN_PARSER_PROVIDER"] = "segformer_fashn"
    app.config["VTON_ENABLE_GARMENT_TONE_ANCHOR"] = True
    app.config["VTON_TONE_ANCHOR_ON_MOCK"] = True

    reg = client.post(
        "/api/auth/register",
        json={
            "username": "tone_tester",
            "email": "tone@wearify.ai",
            "password": "StrongPassword123!",
        },
    )
    assert reg.status_code == 201
    token = reg.get_json()["data"]["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    with app.app_context():
        user = db.session.scalar(db.select(User).filter_by(email="tone@wearify.ai"))
        photo_rel = save_user_image(user.id, DEMO_PROFILE_PHOTO.read_bytes(), "jpg", "full_body_front")
        with Image.open(DEMO_PROFILE_PHOTO) as im:
            pw, ph = im.size
        photo = UserPhoto(
            user_id=user.id,
            category="full_body_front",
            storage_path=photo_rel,
            mime_type="image/jpeg",
            file_size_bytes=DEMO_PROFILE_PHOTO.stat().st_size,
            width=pw,
            height=ph,
            validation_status="passed",
            is_primary=True,
        )
        db.session.add(photo)

        # Black crewneck RGBA garment triggers visible tonal calibration over white shirt photo
        g_rgba = _make_garment_rgba((20, 20, 22), width=520, height=560)
        g_buf = BytesIO()
        g_rgba.save(g_buf, format="PNG")
        g_rel = save_user_image(user.id, g_buf.getvalue(), "png", "garment_seg", subdir="garments")
        garment = Garment(
            user_id=user.id,
            category="t_shirts",
            name="Pitch Black Tee",
            storage_path=g_rel,
            segmented_storage_path=g_rel,
            mime_type="image/png",
            file_size_bytes=len(g_buf.getvalue()),
            width=520,
            height=560,
            processing_status="completed",
        )
        db.session.add(garment)
        db.session.commit()
        photo_id, garment_id = photo.id, garment.id

    submit = client.post(
        "/api/tryon",
        headers=headers,
        json={"photo_id": photo_id, "garment_id": garment_id},
    )
    assert submit.status_code == 202
    job_id = submit.get_json()["data"]["job"]["id"]
    wait_for_pending_tryon_jobs(timeout=30.0)

    detail = client.get(f"/api/tryon/{job_id}", headers=headers)
    assert detail.status_code == 200
    job = detail.get_json()["data"]["job"]
    assert job["status"] == "completed"
    assert job["guidance_scale"] == pytest.approx(3.5)
    tone_meta = job["result_metadata"]["tone_anchor"]
    assert tone_meta["applied"] is True
    assert tone_meta["processing_time_ms"] > 0

    # Verify config toggle disables tone anchor cleanly
    app.config["VTON_ENABLE_GARMENT_TONE_ANCHOR"] = False
    submit_off = client.post(
        "/api/tryon",
        headers=headers,
        json={"photo_id": photo_id, "garment_id": garment_id},
    )
    assert submit_off.status_code == 202
    job_off_id = submit_off.get_json()["data"]["job"]["id"]
    wait_for_pending_tryon_jobs(timeout=30.0)
    job_off = client.get(f"/api/tryon/{job_off_id}", headers=headers).get_json()["data"]["job"]
    assert job_off["result_metadata"]["tone_anchor"]["applied"] is False
    assert job_off["result_metadata"]["tone_anchor"]["reason"] == "disabled_by_config"
