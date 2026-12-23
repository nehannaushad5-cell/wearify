from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from ai_engine.preprocessing.contracts import HumanParsingHook, PreprocessingArtifact
from ai_engine.preprocessing.human_parser import (
    FASHN_LABEL_TO_ID,
    HumanParserCheckpointMissingError,
    HumanParserConfig,
    SegFormerHumanParser,
    compose_vton_agnostic_mask,
    default_human_parser_dir,
)
from ai_engine.preprocessing.pose_estimator import MediaPipePoseEstimator
from ai_engine.tryon.checkpoints import (
    HUMAN_PARSER_SELECTIVE_MANIFEST,
    inspect_local_checkpoints,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_PROFILE_PHOTO = REPO_ROOT / "frontend" / "src" / "assets" / "demo" / "profile-photo.jpg"


def _synthetic_person_label_map(width: int = 120, height: int = 160) -> tuple[np.ndarray, dict]:
    """Construct a clean 18-class synthetic label map + matching pose landmarks."""
    lbl = np.zeros((height, width), dtype=np.uint8)
    lbl[12:30, 48:72] = FASHN_LABEL_TO_ID["face"]
    lbl[6:24, 44:76] = FASHN_LABEL_TO_ID["hair"]
    lbl[12:26, 50:70] = FASHN_LABEL_TO_ID["face"]
    lbl[34:80, 38:82] = FASHN_LABEL_TO_ID["top"]
    lbl[36:74, 28:38] = FASHN_LABEL_TO_ID["arms"]
    lbl[36:74, 82:92] = FASHN_LABEL_TO_ID["arms"]
    lbl[74:84, 28:37] = FASHN_LABEL_TO_ID["hands"]
    lbl[74:84, 83:92] = FASHN_LABEL_TO_ID["hands"]
    lbl[80:142, 40:80] = FASHN_LABEL_TO_ID["pants"]
    lbl[142:154, 40:56] = FASHN_LABEL_TO_ID["feet"]
    lbl[142:154, 64:80] = FASHN_LABEL_TO_ID["feet"]

    landmarks = {
        "left_shoulder": {"px": 80, "py": 36, "visibility": 0.99, "visible": True},
        "right_shoulder": {"px": 40, "py": 36, "visibility": 0.99, "visible": True},
        "left_hip": {"px": 74, "py": 80, "visibility": 0.99, "visible": True},
        "right_hip": {"px": 46, "py": 80, "visibility": 0.99, "visible": True},
    }
    return lbl, landmarks


def test_segformer_parser_implements_human_parsing_hook_and_manifest():
    parser = SegFormerHumanParser()
    assert isinstance(parser, HumanParsingHook)

    inventory = inspect_local_checkpoints(manifest=HUMAN_PARSER_SELECTIVE_MANIFEST)
    assert inventory["licenses_by_repo"]["fashn-ai/fashn-human-parser"] == "nvidia-segformer-noncommercial"
    assert len(inventory["files"]) == 3


def test_missing_checkpoint_dir_raises_clear_error(tmp_path):
    parser = SegFormerHumanParser(
        HumanParserConfig(checkpoint_dir=str(tmp_path / "missing_parser"), device="cpu")
    )
    with pytest.raises(HumanParserCheckpointMissingError, match="fashn-human-parser"):
        parser.load()


def test_compose_upper_lower_and_dress_masks_protect_identity_and_non_target():
    lbl, landmarks = _synthetic_person_label_map()

    # 1. Upper body: top & arms masked, face/hair/hands/pants/feet preserved
    upper_tshirt, meta_t = compose_vton_agnostic_mask(
        lbl,
        tryon_region="upper_body",
        garment_category="t-shirts",
        pose_landmarks=landmarks,
    )
    upper_jacket, _ = compose_vton_agnostic_mask(
        lbl,
        tryon_region="upper_body",
        garment_category="jackets",
        pose_landmarks=landmarks,
    )
    assert meta_t["pose_guided"] is True
    assert upper_tshirt[50, 60] == 255  # top center replaced
    assert upper_tshirt[18, 60] == 0    # face preserved
    assert upper_tshirt[8, 60] == 0     # hair preserved
    assert upper_tshirt[78, 32] == 0    # hands preserved
    assert upper_tshirt[110, 60] == 0   # pants preserved
    assert upper_tshirt[148, 48] == 0   # feet preserved
    assert int(np.sum(upper_jacket > 0)) >= int(np.sum(upper_tshirt > 0))

    # 2. Lower body: pants masked, upper top/face/hands/feet preserved
    lower_mask, _ = compose_vton_agnostic_mask(
        lbl,
        tryon_region="lower_body",
        garment_category="trousers",
        pose_landmarks=landmarks,
    )
    assert lower_mask[110, 60] == 255
    assert lower_mask[50, 60] == 0      # upper shirt preserved
    assert lower_mask[18, 60] == 0      # face preserved
    assert lower_mask[78, 32] == 0      # hands preserved
    assert lower_mask[148, 48] == 0     # feet preserved

    # 3. Dresses: both torso and lower garment replaced, head/hands/feet preserved
    dress_mask, _ = compose_vton_agnostic_mask(
        lbl,
        tryon_region="dresses",
        garment_category="dresses",
        pose_landmarks=landmarks,
    )
    assert dress_mask[50, 60] == 255
    assert dress_mask[110, 60] == 255
    assert dress_mask[18, 60] == 0
    assert dress_mask[78, 32] == 0
    assert dress_mask[148, 48] == 0


def test_compose_upper_body_splits_existing_dress_around_waist():
    lbl = np.zeros((160, 120), dtype=np.uint8)
    lbl[12:28, 50:70] = FASHN_LABEL_TO_ID["face"]
    lbl[34:136, 40:80] = FASHN_LABEL_TO_ID["dress"]
    landmarks = {
        "left_shoulder": {"px": 78, "py": 36, "visibility": 0.99, "visible": True},
        "right_shoulder": {"px": 42, "py": 36, "visibility": 0.99, "visible": True},
        "left_hip": {"px": 76, "py": 82, "visibility": 0.99, "visible": True},
        "right_hip": {"px": 44, "py": 82, "visibility": 0.99, "visible": True},
    }

    upper_over_dress, _ = compose_vton_agnostic_mask(
        lbl,
        tryon_region="upper_body",
        garment_category="jackets",
        pose_landmarks=landmarks,
    )
    assert upper_over_dress[52, 60] == 255
    assert upper_over_dress[120, 60] == 0
    assert upper_over_dress[18, 60] == 0


def test_compose_forearm_sleeve_corridor_expands_laterally_and_clips_at_wrist():
    lbl, landmarks = _synthetic_person_label_map()
    landmarks.update(
        {
            "left_elbow": {"px": 87, "py": 56, "visibility": 0.99, "visible": True},
            "right_elbow": {"px": 33, "py": 56, "visibility": 0.99, "visible": True},
            "left_wrist": {"px": 87, "py": 74, "visibility": 0.99, "visible": True},
            "right_wrist": {"px": 33, "py": 74, "visibility": 0.99, "visible": True},
        }
    )

    no_elbow_mask, _ = compose_vton_agnostic_mask(
        lbl,
        tryon_region="upper_body",
        garment_category="t-shirts",
        pose_landmarks={k: landmarks[k] for k in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")},
    )
    jacket_sleeve_mask, _ = compose_vton_agnostic_mask(
        lbl,
        tryon_region="upper_body",
        garment_category="jackets",
        pose_landmarks=landmarks,
    )

    # Outer lateral forearm slack expands for long sleeves while hands/pants remain strictly 0
    assert jacket_sleeve_mask[62, 26] == 255
    assert jacket_sleeve_mask[62, 94] == 255
    assert int(np.sum(jacket_sleeve_mask[54:74, :] > 0)) > int(np.sum(no_elbow_mask[54:74, :] > 0))
    assert np.all(jacket_sleeve_mask[lbl == FASHN_LABEL_TO_ID["hands"]] == 0)
    assert np.all(jacket_sleeve_mask[lbl == FASHN_LABEL_TO_ID["pants"]] == 0)
    # Wrist cap overshoot does not protrude past wrist line beside thumbs
    assert jacket_sleeve_mask[80, 26] == 0
    assert jacket_sleeve_mask[80, 94] == 0


def test_compose_fills_chest_background_hole_preserves_armpit_and_clips_lower_scarf():
    lbl = np.zeros((160, 120), dtype=np.uint8)
    lbl[10:26, 50:70] = FASHN_LABEL_TO_ID["face"]
    lbl[6:22, 46:74] = FASHN_LABEL_TO_ID["hair"]
    lbl[10:24, 52:68] = FASHN_LABEL_TO_ID["face"]
    # Torso chest skin + draped dress + hanging lower scarf tail down to ankles
    lbl[26:48, 42:78] = FASHN_LABEL_TO_ID["torso"]
    lbl[44:140, 38:82] = FASHN_LABEL_TO_ID["dress"]
    lbl[30:148, 76:86] = FASHN_LABEL_TO_ID["scarf"]
    # Enclosed misclassified background island at upper chest between torso and dress
    lbl[38:46, 54:66] = FASHN_LABEL_TO_ID["background"]

    # Left arm bent out so armpit (y=52..62, x=26..38) stays a real background triangle
    lbl[36:66, 20:26] = FASHN_LABEL_TO_ID["arms"]
    lbl[60:72, 20:38] = FASHN_LABEL_TO_ID["arms"]
    lbl[66:76, 32:40] = FASHN_LABEL_TO_ID["hands"]

    landmarks = {
        "left_shoulder": {"px": 78, "py": 34, "visibility": 0.99, "visible": True},
        "right_shoulder": {"px": 42, "py": 34, "visibility": 0.99, "visible": True},
        "left_hip": {"px": 74, "py": 82, "visibility": 0.99, "visible": True},
        "right_hip": {"px": 46, "py": 82, "visibility": 0.99, "visible": True},
    }

    mask, meta = compose_vton_agnostic_mask(
        lbl,
        tryon_region="upper_body",
        garment_category="t-shirts",
        pose_landmarks=landmarks,
    )

    # Chest hole is filled while armpit background gap & hands & face remain preserved
    assert meta["enclosed_holes_filled_px"] > 0
    assert mask[42, 60] == 255
    assert mask[54, 32] == 0
    assert mask[70, 36] == 0
    assert mask[16, 60] == 0
    # Lower dress and lower hanging scarf tail below waist stay protected
    assert mask[125, 60] == 0
    assert mask[130, 80] == 0
    # Upper-body dress split is contoured rather than ruler-flat across hips vs centerline
    mid_col_rows = np.where(mask[70:96, 60] > 0)[0]
    side_col_rows = np.where(mask[70:96, 40] > 0)[0]
    assert int(mid_col_rows[-1]) > int(side_col_rows[-1])


def test_real_fashn_human_parser_on_demo_profile_photo(tmp_path):
    ckpt_dir = default_human_parser_dir()
    if not (ckpt_dir / "model.safetensors").is_file():
        pytest.skip("Local fashn-human-parser checkpoint not downloaded.")
    assert DEMO_PROFILE_PHOTO.is_file()

    pose_est = MediaPipePoseEstimator()
    parser = SegFormerHumanParser(
        HumanParserConfig(checkpoint_dir=str(ckpt_dir), device="cpu"),
        pose_estimator=pose_est,
    )
    try:
        mask_out = tmp_path / "demo_upper_mask.png"
        with Image.open(DEMO_PROFILE_PHOTO) as im:
            w, h = im.size
        artifact = PreprocessingArtifact(
            photo_id="demo-photo",
            category="full_body_front",
            width=w,
            height=h,
            normalized_image_ref=str(DEMO_PROFILE_PHOTO),
            human_parse_mask_ref=str(mask_out),
            metadata={"tryon_region": "upper_body", "garment_category": "jackets"},
        )

        res = parser.parse_human(artifact)
        assert res["semantic_parsing"] is True
        assert res["experimental"] is False
        assert res["method"] == "segformer_fashn_human_parser"
        assert res["pose_guided"] is True
        assert "face" in res["detected_labels"]
        assert "top" in res["detected_labels"]
        assert 0.05 < res["mask_coverage"] < 0.65
        assert mask_out.is_file()

        # Verify face & hair pixels remain unmasked (0)
        lbl = res["label_map"]
        mask_arr = np.array(res["mask_image"])
        assert mask_arr.shape == (h, w)
        face_pixels = lbl == FASHN_LABEL_TO_ID["face"]
        hair_pixels = lbl == FASHN_LABEL_TO_ID["hair"]
        assert np.all(mask_arr[face_pixels] == 0)
        assert np.all(mask_arr[hair_pixels] == 0)

        # Also validate lower_body region on the same demo image
        lower_res = parser.generate_agnostic_mask(
            Image.open(DEMO_PROFILE_PHOTO).convert("RGB"),
            tryon_region="lower_body",
            garment_category="trousers",
            pose_landmarks=artifact.metadata["pose_analysis"]["landmarks"],
        )
        assert 0.05 < lower_res["mask_coverage"] < 0.65
        lower_arr = np.array(lower_res["mask_image"])
        assert np.all(lower_arr[face_pixels] == 0)
        assert np.all(lower_arr[lbl == FASHN_LABEL_TO_ID["top"]] == 0)
    finally:
        parser.close()
        assert parser.is_loaded() is False


def test_tryon_service_integrates_segformer_parser_and_records_metadata(app, client):
    from app.extensions import db
    from app.models import Garment, User, UserPhoto
    from app.services.storage_service import save_user_image
    from app.services.tryon_providers import MockVTONAdapter

    app.config["HUMAN_PARSER_PROVIDER"] = "segformer_fashn"

    reg = client.post(
        "/api/auth/register",
        json={
            "username": "parser_tester",
            "email": "parser@wearify.test",
            "password": "StrongPassword123!",
        },
    )
    assert reg.status_code == 201
    token = reg.get_json()["data"]["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    with app.app_context():
        user = db.session.scalar(db.select(User).filter_by(email="parser@wearify.test"))
        p_buf = BytesIO()
        Image.new("RGB", (384, 512), (210, 200, 195)).save(p_buf, format="JPEG")
        p_rel = save_user_image(user_id=user.id, image_bytes=p_buf.getvalue(), extension="jpg", prefix="p", subdir="photos")
        photo = UserPhoto(
            user_id=user.id,
            category="full_body_front",
            storage_path=p_rel,
            mime_type="image/jpeg",
            file_size_bytes=len(p_buf.getvalue()),
            width=384,
            height=512,
            validation_status="passed",
        )
        g_buf = BytesIO()
        Image.new("RGBA", (512, 512), (40, 80, 60, 255)).save(g_buf, format="PNG")
        g_rel = save_user_image(user_id=user.id, image_bytes=g_buf.getvalue(), extension="png", prefix="g", subdir="garments")
        garment = Garment(
            user_id=user.id,
            name="Test Shirt",
            category="shirts",
            storage_path=g_rel,
            segmented_storage_path=g_rel,
            mime_type="image/png",
            file_size_bytes=len(g_buf.getvalue()),
            width=512,
            height=512,
            processing_status="completed",
        )
        db.session.add_all([photo, garment])
        db.session.commit()
        photo_id, garment_id = photo.id, garment.id

    events: list[str] = []

    class FakeSemanticParser:
        def generate_agnostic_mask(self, image, *, tryon_region="upper_body", garment_category="", pose_landmarks=None):
            events.append("parse")
            mask = Image.new("L", image.size, 0)
            out = BytesIO()
            mask.save(out, format="PNG")
            return {
                "mask_image": mask,
                "mask_png_bytes": out.getvalue(),
                "method": "segformer_fashn_human_parser",
                "semantic_parsing": True,
                "mask_coverage": 0.22,
                "detected_labels": ["background", "face", "top"],
            }

        def unload(self):
            events.append("unload")

        def close(self):
            events.append("close")

    class TrackingMockAdapter(MockVTONAdapter):
        model_name = "catvton-tracking-mock"

        def generate(self, request, progress_callback=None):
            events.append("vton_generate")
            return super().generate(request, progress_callback=progress_callback)

    app.extensions["human_parser_factory"] = lambda provider, job: FakeSemanticParser()
    app.extensions["tryon_adapter_factory"] = lambda provider, job: TrackingMockAdapter()

    # Use local_catvton provider label so service runs the semantic human parser instead of mock-rectangular shortcut
    resp = client.post(
        "/api/tryon",
        headers=headers,
        json={"photo_id": photo_id, "garment_id": garment_id, "provider": "local_catvton"},
    )
    assert resp.status_code == 202, resp.get_json()
    job_id = resp.get_json()["data"]["job"]["id"]

    from app.services.tryon_service import wait_for_pending_tryon_jobs

    wait_for_pending_tryon_jobs(timeout=10.0)
    status_resp = client.get(f"/api/tryon/{job_id}", headers=headers)
    assert status_resp.status_code == 200
    job_data = status_resp.get_json()["data"]["job"]
    assert job_data["status"] == "completed"
    assert job_data["result_metadata"]["human_parsing"]["semantic_parsing"] is True
    assert job_data["result_metadata"]["human_parsing"]["method"] == "segformer_fashn_human_parser"
    # Critical 8 GB memory safety check: parser unloads BEFORE VTON inference starts
    assert events == ["parse", "unload", "close", "vton_generate"]


def _cropped_wrist_person_map(width: int = 120, height: int = 160) -> tuple[np.ndarray, dict]:
    """Build a bust/upper-body synthetic map whose wrists fall slightly past bottom."""
    lbl = np.zeros((height, width), dtype=np.uint8)
    lbl[12:34, 48:72] = FASHN_LABEL_TO_ID["face"]
    lbl[6:26, 44:76] = FASHN_LABEL_TO_ID["hair"]
    lbl[12:30, 50:70] = FASHN_LABEL_TO_ID["face"]
    lbl[38:148, 36:84] = FASHN_LABEL_TO_ID["top"]
    # Upper sleeves end slightly above bottom edge with narrow forearm skin reaching y=159
    lbl[42:142, 24:36] = FASHN_LABEL_TO_ID["top"]
    lbl[42:142, 84:96] = FASHN_LABEL_TO_ID["top"]
    lbl[142:154, 24:34] = FASHN_LABEL_TO_ID["arms"]
    lbl[142:154, 86:96] = FASHN_LABEL_TO_ID["arms"]
    # False SegFormer 'hands' slivers (<=1% each) touching bottom edge on BOTH forearms
    lbl[154:160, 24:34] = FASHN_LABEL_TO_ID["hands"]   # 60 px (~0.31%)
    lbl[152:160, 86:96] = FASHN_LABEL_TO_ID["hands"]   # 80 px (~0.42%)

    landmarks = {
        "left_shoulder": {"px": 82, "py": 42, "visibility": 0.99, "visible": True, "in_frame": True},
        "right_shoulder": {"px": 38, "py": 42, "visibility": 0.99, "visible": True, "in_frame": True},
        "left_elbow": {"px": 91, "py": 116, "visibility": 0.90, "visible": True, "in_frame": True},
        "right_elbow": {"px": 29, "py": 116, "visibility": 0.90, "visible": True, "in_frame": True},
        "left_wrist": {
            "x": 91 / width,
            "y": 1.035,
            "px": 91,
            "py": int(round(height * 1.035)),
            "visibility": 0.46,
            "in_frame": False,
            "visible": False,
        },
        "right_wrist": {
            "x": 29 / width,
            "y": 1.040,
            "px": 29,
            "py": int(round(height * 1.040)),
            "visibility": 0.45,
            "in_frame": False,
            "visible": False,
        },
    }
    return lbl, landmarks


def test_cropped_wrists_reclassify_both_bottom_forearms_and_project_sleeve_corridors():
    lbl, landmarks = _cropped_wrist_person_map()
    shirt_mask, meta = compose_vton_agnostic_mask(
        lbl,
        tryon_region="upper_body",
        garment_category="shirts",
        pose_landmarks=landmarks,
    )

    assert meta["off_frame_wrists_projected"] == 2
    assert meta["bottom_forearm_reclassified_px"] == 140  # 60 + 80
    # Caller's input label_map is not mutated in place
    assert np.all(lbl[154:160, 24:34] == FASHN_LABEL_TO_ID["hands"])
    assert np.all(lbl[152:160, 86:96] == FASHN_LABEL_TO_ID["hands"])

    # Both left and right forearm corridors reach bottom row cleanly (y == 159)
    assert np.all(shirt_mask[152:160, 26:33] == 255)
    assert np.all(shirt_mask[152:160, 87:95] == 255)
    # Face/hair/outer background remain protected
    assert shirt_mask[20, 60] == 0
    assert shirt_mask[8, 60] == 0
    assert shirt_mask[155, 4] == 0
    assert shirt_mask[155, 115] == 0

    # Long-sleeve categories expand further laterally along forearm than T-shirts
    tshirt_mask, _ = compose_vton_agnostic_mask(
        lbl,
        tryon_region="upper_body",
        garment_category="t_shirts",
        pose_landmarks=landmarks,
    )
    jacket_mask, _ = compose_vton_agnostic_mask(
        lbl,
        tryon_region="upper_body",
        garment_category="jackets",
        pose_landmarks=landmarks,
    )
    forearm_band = slice(120, 160)
    assert int(np.sum(shirt_mask[forearm_band, :] > 0)) > int(np.sum(tshirt_mask[forearm_band, :] > 0))
    assert int(np.sum(jacket_mask[forearm_band, :] > 0)) > int(np.sum(shirt_mask[forearm_band, :] > 0))


def test_genuine_in_frame_and_large_bottom_hands_plus_sari_waist_hands_stay_protected():
    # 1. Bottom-touching hands > 1% area stay protected even if wrists are slightly off-frame
    lbl, landmarks = _cropped_wrist_person_map()
    # Expand left-side hand component to >1% (240 px on 120x160 = 192 px threshold)
    lbl[140:160, 24:36] = FASHN_LABEL_TO_ID["hands"]
    mask_large, meta_large = compose_vton_agnostic_mask(
        lbl,
        tryon_region="upper_body",
        garment_category="shirts",
        pose_landmarks=landmarks,
    )
    assert meta_large["bottom_forearm_reclassified_px"] == 80  # only right-side small sliver
    assert np.any(mask_large[145:160, 26:34] == 0)

    # 2. Small bottom-touching fingers with a visible in-frame wrist right above stay protected
    lbl2, landmarks2 = _cropped_wrist_person_map()
    landmarks2["right_wrist"] = {
        "x": 29 / 120,
        "y": 146 / 160,
        "px": 29,
        "py": 146,
        "visibility": 0.92,
        "in_frame": True,
        "visible": True,
    }
    mask_inframe_wr, meta_inframe = compose_vton_agnostic_mask(
        lbl2,
        tryon_region="upper_body",
        garment_category="shirts",
        pose_landmarks=landmarks2,
    )
    assert meta_inframe["off_frame_wrists_projected"] == 1
    assert meta_inframe["bottom_forearm_reclassified_px"] == 80
    assert np.all(mask_inframe_wr[154:160, 24:34] == 0)
    assert np.all(mask_inframe_wr[152:160, 86:96] == 255)

    # 3. Sari / waist-level hands and jewelry (bangles) remain 100% protected in upper_body & dresses
    sari_lbl = np.zeros((160, 120), dtype=np.uint8)
    sari_lbl[10:28, 50:70] = FASHN_LABEL_TO_ID["face"]
    sari_lbl[36:146, 36:84] = FASHN_LABEL_TO_ID["dress"]
    sari_lbl[38:130, 74:86] = FASHN_LABEL_TO_ID["scarf"]
    sari_lbl[104:120, 44:62] = FASHN_LABEL_TO_ID["hands"]    # waist-level hand resting on sari
    sari_lbl[96:104, 46:58] = FASHN_LABEL_TO_ID["jewelry"]   # bangle above hand
    sari_lm = {
        "left_shoulder": {"px": 80, "py": 38, "visibility": 0.99, "visible": True, "in_frame": True},
        "right_shoulder": {"px": 40, "py": 38, "visibility": 0.99, "visible": True, "in_frame": True},
        "right_elbow": {"px": 28, "py": 78, "visibility": 0.95, "visible": True, "in_frame": True},
        "right_wrist": {"px": 48, "py": 100, "visibility": 0.94, "visible": True, "in_frame": True},
        "left_elbow": {"px": 92, "py": 84, "visibility": 0.92, "visible": True, "in_frame": True},
        "left_wrist": {"px": 92, "py": 166, "visibility": 0.45, "visible": False, "in_frame": False},
        "left_hip": {"px": 74, "py": 88, "visibility": 0.95, "visible": True, "in_frame": True},
        "right_hip": {"px": 46, "py": 88, "visibility": 0.95, "visible": True, "in_frame": True},
    }
    for region in ("upper_body", "dresses"):
        sari_mask, _ = compose_vton_agnostic_mask(
            sari_lbl,
            tryon_region=region,
            garment_category="shirts" if region == "upper_body" else "dresses",
            pose_landmarks=sari_lm,
        )
        assert np.all(sari_mask[sari_lbl == FASHN_LABEL_TO_ID["hands"]] == 0)
        assert np.all(sari_mask[sari_lbl == FASHN_LABEL_TO_ID["jewelry"]] == 0)


def test_substantially_off_frame_and_invalid_landmarks_do_not_bleed_or_crash():
    lbl, base_lm = _cropped_wrist_person_map()

    # Wrists way below frame (y=1.45) or wildly sideways (-0.5) must be ignored
    far_lm = {
        **base_lm,
        "left_wrist": {"x": 0.75, "y": 1.45, "px": 90, "py": 232, "visibility": 0.40, "in_frame": False, "visible": False},
        "right_wrist": {"x": -0.50, "y": 1.04, "px": -60, "py": 166, "visibility": 0.60, "in_frame": False, "visible": False},
    }
    far_mask, far_meta = compose_vton_agnostic_mask(
        lbl,
        tryon_region="upper_body",
        garment_category="shirts",
        pose_landmarks=far_lm,
    )
    assert far_meta["off_frame_wrists_projected"] == 0
    assert far_meta["bottom_forearm_reclassified_px"] == 0
    assert np.all(far_mask[:, :10] == 0)
    assert np.all(far_mask[:, -10:] == 0)
    assert np.all(far_mask[lbl == FASHN_LABEL_TO_ID["hands"]] == 0)

    # Missing, NaN, inf, non-dict, and missing-elbow landmark cases never raise
    bad_variants = [
        None,
        {},
        {"left_wrist": "not-a-dict", "right_elbow": None},
        {
            "left_shoulder": {"px": 82, "py": 42, "visibility": 0.99, "visible": True},
            "right_shoulder": {"px": 38, "py": 42, "visibility": 0.99, "visible": True},
            "left_elbow": {"px": 91, "py": 116, "visibility": 0.90, "visible": True},
            "left_wrist": {"px": float("nan"), "py": float("inf"), "visibility": 0.5, "in_frame": False, "visible": False},
            # Off-frame wrist without an elbow above it
            "right_wrist": {"x": 0.24, "y": 1.03, "visibility": 0.5, "in_frame": False, "visible": False},
        },
    ]
    for bad_lm in bad_variants:
        out_mask, out_meta = compose_vton_agnostic_mask(
            lbl,
            tryon_region="upper_body",
            garment_category="shirts",
            pose_landmarks=bad_lm,
        )
        assert out_mask.shape == lbl.shape
        assert out_meta["off_frame_wrists_projected"] == 0
        assert out_meta["bottom_forearm_reclassified_px"] == 0

