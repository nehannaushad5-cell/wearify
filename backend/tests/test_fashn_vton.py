"""Unit and API integration tests for FASHN VTON v1.5 backend integration."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from PIL import Image
import pytest
import torch

from ai_engine.postprocessing.identity_compositor import (
    apply_identity_preservation,
    build_identity_alpha,
)
from ai_engine.preprocessing.contracts import PreprocessingArtifact, VTONGenerationResult
from ai_engine.preprocessing.human_parser import FASHN_LABEL_TO_ID
from ai_engine.tryon.catvton_adapter import (
    VTONCheckpointMissingError,
    VTONDeviceError,
    VTONInferenceError,
)
from ai_engine.tryon.checkpoints import (
    FASHN_VTON_SELECTIVE_MANIFEST,
    default_checkpoints_root,
    inspect_local_checkpoints,
)
from ai_engine.tryon.fashn_adapter import (
    FashnVTONConfig,
    FashnVTONLocalAdapter,
    _composite_rgba_onto_white,
    classify_garment_photo_type_from_seg,
    make_cpu_pe_forward,
    mps_safe_rope,
)
from ai_engine.tryon.fashn_vton.tryon_mmdit import EmbedND
from app.extensions import db
from app.models import Garment, TryOnJob
from app.services import tryon_providers
from app.services.tryon_service import (
    _resolve_garment_source_rel_path,
    wait_for_pending_tryon_jobs,
)


def _create_user_and_headers(client, email: str = "fashn@wearify.ai", username: str = "fashnuser") -> dict[str, str]:
    res = client.post(
        "/api/auth/register",
        json={"username": username, "email": email, "password": "Password123!"},
    )
    assert res.status_code == 201
    token = res.get_json()["data"]["access_token"]
    return {"Authorization": f"Bearer {token}"}


def _png_bytes(width: int = 768, height: int = 1024, color=(200, 200, 200), mode: str = "RGB") -> bytes:
    img = Image.new(mode, (width, height), color)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_fashn_checkpoint_manifest_and_missing_error(tmp_path):
    root = default_checkpoints_root()
    inv = inspect_local_checkpoints(root, manifest=FASHN_VTON_SELECTIVE_MANIFEST)
    assert inv["all_ready"] is True
    assert inv["missing_bytes"] == 0
    assert inv["licenses_by_repo"]["fashn-ai/fashn-vton-1.5"] == "apache-2.0"

    empty_adapter = FashnVTONLocalAdapter(
        FashnVTONConfig(checkpoints_dir=str(tmp_path / "missing_vton"), device="cpu")
    )
    with pytest.raises(VTONCheckpointMissingError):
        empty_adapter.load()


def test_mps_safe_rope_matches_float64_reference_and_caches():
    pos = torch.tensor([[[0.0, 1.0, 2.0], [0.0, 5.0, 9.0]]], dtype=torch.float32)
    out = mps_safe_rope(pos[..., 1], dim=16, theta=10000)
    assert out.shape == (1, 2, 8, 2, 2)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()

    scale = torch.arange(0, 16, 2, dtype=torch.float64) / 16
    omega = 1.0 / (10000**scale)
    ref = torch.einsum("...n,d->...nd", pos[..., 1].to(torch.float64), omega)
    ref = torch.stack([torch.cos(ref), -torch.sin(ref), torch.sin(ref), torch.cos(ref)], dim=-1).reshape(1, 2, 8, 2, 2).float()
    assert torch.allclose(out, ref, atol=1e-6)

    with pytest.raises(ValueError):
        mps_safe_rope(pos[..., 1], dim=15, theta=10000)

    dummy_model = torch.nn.Module()
    dummy_model.input_shape = (864, 576)
    dummy_model.patch_size = 16
    dummy_model.pe_embedder = EmbedND(dim=128, theta=10000, axes_dim=[16, 56, 56])
    pe_fn = make_cpu_pe_forward(dummy_model)
    ids = torch.zeros(1, (864 // 16) * (576 // 16), 3, dtype=torch.float32)
    emb1 = pe_fn(ids)
    emb2 = pe_fn(ids)
    assert emb1 is emb2
    assert emb1.shape[1] == 1
    assert torch.isfinite(emb1).all()


def test_garment_photo_type_classification_and_rgba_white_composite():
    flat_seg = np.zeros((100, 100), dtype=np.uint8)
    flat_seg[20:80, 25:75] = FASHN_LABEL_TO_ID["top"]
    assert classify_garment_photo_type_from_seg(flat_seg) == "flat-lay"

    model_face_seg = flat_seg.copy()
    model_face_seg[2:12, 40:55] = FASHN_LABEL_TO_ID["face"]
    assert classify_garment_photo_type_from_seg(model_face_seg) == "model"

    model_arms_seg = flat_seg.copy()
    model_arms_seg[25:75, 10:25] = FASHN_LABEL_TO_ID["arms"]
    assert classify_garment_photo_type_from_seg(model_arms_seg) == "model"

    # Headless cropped lookbook model wearing shirt + trousers + shoes
    headless_trousers_seg = np.zeros((100, 100), dtype=np.uint8)
    headless_trousers_seg[5:25, 30:70] = FASHN_LABEL_TO_ID["top"]
    headless_trousers_seg[25:88, 30:70] = FASHN_LABEL_TO_ID["pants"]
    headless_trousers_seg[88:96, 30:45] = FASHN_LABEL_TO_ID["feet"]
    assert (
        classify_garment_photo_type_from_seg(
            headless_trousers_seg, fashn_category="bottoms"
        )
        == "model"
    )

    rgba = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    rgba.putpixel((5, 5), (20, 40, 60, 255))
    comp = _composite_rgba_onto_white(rgba)
    assert comp.mode == "RGB"
    assert comp.getpixel((0, 0)) == (255, 255, 255)
    assert comp.getpixel((5, 5)) == (20, 40, 60)


def test_identity_compositor_all_three_regions_and_cuff_priority():
    H, W = 96, 72
    seg_p = np.zeros((H, W), dtype=np.uint8)
    seg_p[5:18, 28:44] = FASHN_LABEL_TO_ID["face"]
    seg_p[2:7, 28:44] = FASHN_LABEL_TO_ID["hair"]
    seg_p[24:52, 22:50] = FASHN_LABEL_TO_ID["top"]
    seg_p[52:90, 24:48] = FASHN_LABEL_TO_ID["pants"]
    seg_p[48:58, 14:20] = FASHN_LABEL_TO_ID["hands"]

    # Upper body with long cuff extending onto hand (y=48..52): cuff must NOT be overwritten
    seg_out_upper = seg_p.copy()
    seg_out_upper[24:53, 14:21] = FASHN_LABEL_TO_ID["top"]

    p_arr = np.full((H, W, 3), 220, dtype=np.uint8)
    p_arr[5:18, 28:44] = [190, 140, 120]  # face
    p_arr[52:90, 24:48] = [60, 60, 70]  # pants
    p_arr[48:58, 14:20] = [205, 160, 130]  # original hand

    g_arr = p_arr.copy()
    g_arr[5:18, 28:44] = [150, 100, 90]  # face drift in generated image
    g_arr[24:53, 14:50] = [30, 80, 160]  # new blue long-sleeve sweater overlapping hand
    g_arr[52:90, 24:48] = [85, 85, 95]  # pants tone drift

    fake_parser = MagicMock()
    fake_parser.predict.side_effect = [seg_out_upper]
    comp_img, meta = apply_identity_preservation(
        Image.fromarray(p_arr),
        Image.fromarray(g_arr),
        parser=fake_parser,
        seg_person=seg_p,
        tryon_region="upper_body",
    )
    comp_np = np.array(comp_img)
    assert meta["applied"] is True
    assert meta["garment_interior_max_diff"] == 0
    assert meta["garment_boundary_max_diff"] == 0
    # Face interior restored to original p_arr
    assert tuple(comp_np[11, 36]) == (190, 140, 120)
    # Cuff overlap on hand keeps generated sweater pixel instead of bare hand
    assert tuple(comp_np[50, 17]) == (30, 80, 160)
    # Lower pants restored safely away from garment
    assert tuple(comp_np[75, 36]) == (60, 60, 70)

    # Lower body: top must be restored while pants stay untouched
    alpha_lower, parts_lower = build_identity_alpha(seg_p, seg_p, tryon_region="lower_body")
    assert alpha_lower[36, 36] > 0.99  # top chest preserved
    assert alpha_lower[75, 36] == 0.0   # pants never overwritten
    assert bool(parts_lower["out_garment"][75, 36]) is True

    # Dresses: neither top nor pants restored when covered by dress
    seg_out_dress = seg_p.copy()
    seg_out_dress[24:82, 22:50] = FASHN_LABEL_TO_ID["dress"]
    alpha_dress, _ = build_identity_alpha(seg_p, seg_out_dress, tryon_region="dresses")
    assert alpha_dress[11, 36] == 1.0  # face interior preserved
    assert alpha_dress[40, 36] == 0.0  # upper dress untouched
    assert alpha_dress[70, 36] == 0.0  # skirt area untouched


def test_fashn_adapter_no_silent_cpu_fallback_and_prepare_inputs(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    mps_adapter = FashnVTONLocalAdapter(FashnVTONConfig(device="mps"))
    with pytest.raises(VTONDeviceError):
        mps_adapter.load()

    person_p = tmp_path / "p.png"
    garment_p = tmp_path / "g.png"
    Image.new("RGB", (576, 768), (210, 210, 210)).save(person_p)
    Image.new("RGB", (512, 512), (40, 90, 180)).save(garment_p)

    art = PreprocessingArtifact(
        photo_id="p1",
        category="full_body_front",
        width=576,
        height=768,
        normalized_image_ref=str(person_p),
        human_parse_mask_ref=None,
    )
    cpu_adapter = FashnVTONLocalAdapter(FashnVTONConfig(device="cpu"))
    prep = cpu_adapter.prepare_inputs(
        art,
        str(garment_p),
        tryon_region="lower_body",
        garment_category="jeans",
        garment_photo_type="flat-lay",
    )
    req = prep["request"]
    assert req.num_inference_steps == 20
    assert req.guidance_scale == 1.5
    assert req.garment_photo_type == "flat-lay"

    with pytest.raises(ValueError):
        cpu_adapter.prepare_inputs(art, str(garment_p), garment_photo_type="invalid")


def test_fashn_adapter_failure_cleanup_and_explicit_seed(monkeypatch, tmp_path):
    person_p = tmp_path / "p.png"
    garment_p = tmp_path / "g.png"
    Image.new("RGB", (576, 768), (200, 200, 200)).save(person_p)
    Image.new("RGB", (512, 512), (20, 40, 120)).save(garment_p)

    # Lightweight stub TryOnModel + preprocessors verifying explicit seed & unload on failure
    class _StubModel(torch.nn.Module):
        channels_in = 3
        input_shape = (864, 576)

        def forward(self, images, t_vec, **kwargs):
            # Validate exact 4D concatenation tensor ranks expected by TryOnModel
            _ = torch.cat([images, kwargs["ca_images"], kwargs["person_poses"]], dim=1)
            _ = torch.cat([images, kwargs["garment_images"], kwargs["garment_poses"]], dim=1)
            return {"x": torch.zeros_like(images)}

    class _ExplodingModel(_StubModel):
        def forward(self, images, t_vec, **kwargs):
            return {"x": torch.full_like(images, float("nan"))}

    class _StubParser:
        def __init__(self, *args, **kwargs):
            pass

        def predict(self, img):
            h, w = np.array(img).shape[:2]
            seg = np.zeros((h, w), dtype=np.uint8)
            seg[10:20, 10:20] = FASHN_LABEL_TO_ID["top"]
            return seg

        def close(self):
            pass

    class _StubDWpose:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, img):
            cand = np.zeros((1, 18, 2), dtype=np.float32)
            sub = np.full((1, 18), -1.0, dtype=np.float32)
            return {"bodies": {"candidate": cand, "subset": sub}}

    monkeypatch.setattr("ai_engine.tryon.fashn_adapter.FashnHumanParser", _StubParser)
    monkeypatch.setattr("ai_engine.postprocessing.identity_compositor.FashnHumanParser", _StubParser)
    monkeypatch.setattr("ai_engine.tryon.fashn_adapter.DWposeDetector", _StubDWpose)

    adapter = FashnVTONLocalAdapter(
        FashnVTONConfig(device="cpu", enable_identity_compositing=False)
    )
    adapter.tryon_model = _StubModel()
    adapter._loaded = True
    adapter._loaded_info = {"model_load_time_ms": 1.0}

    art = PreprocessingArtifact(
        photo_id="p1",
        category="full_body_front",
        width=576,
        height=768,
        normalized_image_ref=str(person_p),
    )
    req = adapter.prepare_inputs(art, str(garment_p), garment_photo_type="auto")["request"]
    req.num_inference_steps = 2
    req.seed = None
    out = adapter.generate(req)
    assert out.width == 576 and out.height == 768
    assert isinstance(out.metadata["seed"], int)
    assert out.metadata["garment_photo_type"] == "flat-lay"
    assert adapter.is_loaded() is True

    # Non-finite sample should raise VTONInferenceError and evict model weights cleanly
    adapter.tryon_model = _ExplodingModel()
    req.seed = 42
    with pytest.raises(VTONInferenceError, match="non-finite"):
        adapter.generate(req)
    assert adapter.is_loaded() is False


def test_api_local_fashn_routing_defaults_and_garment_photo_type(client, app, monkeypatch):
    headers = _create_user_and_headers(client)

    # Mock heavy validation calls while exercising real routes/services/DB
    monkeypatch.setattr(
        "app.services.profile_service.validate_uploaded_image",
        lambda file_bytes, filename, category: (
            file_bytes,
            {
                "width": 768,
                "height": 1024,
                "file_size_bytes": len(file_bytes),
                "mime_type": "image/png",
                "extension": "png",
                "preprocessing_metadata": {
                    "pose_analysis": {"framing_classification": "full_body", "landmarks": {}}
                },
            },
            {"status": "passed", "feedback": []},
        ),
    )

    p_res = client.post(
        "/api/profile/photos",
        headers=headers,
        data={"category": "full_body_front", "image": (BytesIO(_png_bytes(768, 1024)), "p.png")},
        content_type="multipart/form-data",
    )
    assert p_res.status_code == 201
    photo_id = p_res.get_json()["data"]["photo"]["id"]

    # Reject invalid garment_photo_type
    bad_g = client.post(
        "/api/garments",
        headers=headers,
        data={
            "category": "shirts",
            "garment_photo_type": "mannequin_unknown",
            "image": (BytesIO(_png_bytes(512, 512)), "bad.png"),
        },
        content_type="multipart/form-data",
    )
    assert bad_g.status_code == 400

    # Upload RGB model-worn garment
    rgb_bytes = _png_bytes(512, 512, color=(40, 50, 90), mode="RGB")
    g_model_res = client.post(
        "/api/garments",
        headers=headers,
        data={
            "category": "shirts",
            "garment_photo_type": "model",
            "image": (BytesIO(rgb_bytes), "worn_shirt.png"),
        },
        content_type="multipart/form-data",
    )
    assert g_model_res.status_code == 201
    model_garment = g_model_res.get_json()["data"]["garment"]
    assert model_garment["garment_photo_type"] == "model"

    # Upload transparent RGBA cutout garment
    rgba_im = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    rgba_im.paste((180, 30, 30, 255), (100, 100, 412, 412))
    rgba_buf = BytesIO()
    rgba_im.save(rgba_buf, format="PNG")
    g_rgba_res = client.post(
        "/api/garments",
        headers=headers,
        data={
            "category": "t_shirts",
            "garment_photo_type": "flat-lay",
            "image": (BytesIO(rgba_buf.getvalue()), "cutout.png"),
        },
        content_type="multipart/form-data",
    )
    assert g_rgba_res.status_code == 201
    rgba_garment_id = g_rgba_res.get_json()["data"]["garment"]["id"]

    with app.app_context():
        g_model_row = db.session.get(Garment, model_garment["id"])
        g_rgba_row = db.session.get(Garment, rgba_garment_id)
        # Model-worn RGB garment must route original storage_path to local_fashn (not GrabCut)
        assert _resolve_garment_source_rel_path("local_fashn", g_model_row) == g_model_row.storage_path
        # Uploaded RGBA cutout preserves alpha cleanly
        assert _resolve_garment_source_rel_path("local_fashn", g_rgba_row) == g_rgba_row.segmented_storage_path
        # CatVTON retains segmented_storage_path
        assert _resolve_garment_source_rel_path("local_catvton", g_model_row) == g_model_row.segmented_storage_path

    captured: dict = {}

    class _StubFashnProviderAdapter:
        model_name = "fashn-vton-1.5-local"

        def prepare_inputs(self, person_artifact, garment_image_ref, **kwargs):
            from ai_engine.preprocessing.contracts import VTONGenerationRequest

            captured["garment_image_ref"] = garment_image_ref
            captured["person_mask_ref"] = person_artifact.human_parse_mask_ref
            captured["photo_type_kwarg"] = kwargs.get("garment_photo_type")
            return {
                "request": VTONGenerationRequest(
                    person_image_ref=person_artifact.normalized_image_ref,
                    person_mask_ref=None,
                    garment_image_ref=garment_image_ref,
                    tryon_region=kwargs.get("tryon_region", "upper_body"),
                    garment_category=kwargs.get("garment_category", ""),
                    garment_photo_type=kwargs.get("garment_photo_type", "auto"),
                    num_inference_steps=20,
                    guidance_scale=1.5,
                )
            }

        def generate(self, req, progress_callback=None):
            captured["steps"] = req.num_inference_steps
            captured["guidance_scale"] = req.guidance_scale
            captured["seed"] = req.seed
            if progress_callback:
                progress_callback(1, 1)
            return VTONGenerationResult(
                output_image_bytes=_png_bytes(576, 768, (120, 140, 180)),
                width=576,
                height=768,
                mime_type="image/png",
                model_name=self.model_name,
                device="mps",
                inference_time_ms=10.5,
                model_load_time_ms=2.0,
                metadata={
                    "seed": 987654,
                    "garment_photo_type": "model",
                    "identity_compositing": {"applied": True, "garment_interior_max_diff": 0},
                },
            )

    app.extensions["tryon_adapter_factory"] = lambda prov, _job: _StubFashnProviderAdapter()
    try:
        sub = client.post(
            "/api/tryon",
            headers=headers,
            json={
                "photo_id": photo_id,
                "garment_id": model_garment["id"],
                "provider": "local_fashn",
            },
        )
        assert sub.status_code == 202
        job_data = sub.get_json()["data"]["job"]
        assert job_data["num_inference_steps"] == 20
        assert job_data["guidance_scale"] == pytest.approx(1.5)
        wait_for_pending_tryon_jobs(timeout=10.0)
    finally:
        app.extensions.pop("tryon_adapter_factory", None)

    assert captured["person_mask_ref"] is None
    assert Path(captured["garment_image_ref"]).name == Path(g_model_row.storage_path).name
    assert captured["photo_type_kwarg"] == "model"
    assert captured["steps"] == 20
    assert captured["guidance_scale"] == pytest.approx(1.5)

    hist = client.get("/api/tryon/history", headers=headers)
    assert hist.status_code == 200
    hdata = hist.get_json()["data"]
    assert hdata["summary"]["provider_defaults"]["local_fashn"]["guidance_scale"] == pytest.approx(1.5)
    assert hdata["summary"]["provider_defaults"]["local_fashn"]["num_inference_steps"] == 20
    completed_job = hdata["jobs"][0]
    assert completed_job["status"] == "completed"
    assert completed_job["seed"] == 987654
    assert completed_job["garment_photo_type"] == "model"
    assert completed_job["result_metadata"]["tone_anchor"]["reason"] == "skipped_for_fashn_native_color"
    assert completed_job["result_metadata"]["model_load_time_ms"] == pytest.approx(2.0)
    assert completed_job["result_metadata"]["device"] == "mps"
    assert "peak_memory_mb" in completed_job["result_metadata"]
    assert "mps_allocated_mb" in completed_job["result_metadata"]

    # Switching singleton provider unloads previous adapter cleanly
    cat = tryon_providers.resolve_vton_adapter("local_catvton", app.config)
    cat.unload = MagicMock()
    fashn = tryon_providers.resolve_vton_adapter("local_fashn", app.config)
    assert cat is not fashn
    assert cat.unload.called
    tryon_providers.unload_cached_local_adapter()


def test_config_defaults_select_local_fashn_outside_testing(monkeypatch):
    from config import build_config

    monkeypatch.delenv("VTON_PROVIDER", raising=False)
    monkeypatch.setenv("SECRET_KEY", "x" * 32)
    monkeypatch.setenv("JWT_SECRET_KEY", "y" * 32)

    test_cfg = build_config("testing")
    dev_cfg = build_config("development")
    assert test_cfg["VTON_PROVIDER"] == "mock"
    assert dev_cfg["VTON_PROVIDER"] == "local_fashn"
    assert dev_cfg["FASHN_DEFAULT_STEPS"] == 20
    assert dev_cfg["FASHN_DEFAULT_GUIDANCE_SCALE"] == pytest.approx(1.5)


def test_fashn_adapter_reuses_person_seg_and_tracks_warm_reuse(monkeypatch, tmp_path):
    person_p = tmp_path / "p.png"
    garment_p = tmp_path / "g.png"
    Image.new("RGB", (576, 768), (200, 200, 200)).save(person_p)
    Image.new("RGB", (512, 512), (40, 80, 160)).save(garment_p)

    predict_calls: list[tuple[int, int]] = []

    class _StubParser:
        def __init__(self, *args, **kwargs):
            pass

        def predict(self, img):
            h, w = np.array(img).shape[:2]
            predict_calls.append((h, w))
            seg = np.zeros((h, w), dtype=np.uint8)
            seg[10:20, 10:20] = FASHN_LABEL_TO_ID["top"]
            return seg

        def close(self):
            pass

    class _StubDWpose:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, img):
            cand = np.zeros((1, 18, 2), dtype=np.float32)
            sub = np.full((1, 18), -1.0, dtype=np.float32)
            return {"bodies": {"candidate": cand, "subset": sub}}

    class _StubModel(torch.nn.Module):
        channels_in = 3
        input_shape = (864, 576)

        def forward(self, images, t_vec, **kwargs):
            return {"x": torch.zeros_like(images)}

    monkeypatch.setattr("ai_engine.tryon.fashn_adapter.FashnHumanParser", _StubParser)
    monkeypatch.setattr("ai_engine.tryon.fashn_adapter.DWposeDetector", _StubDWpose)

    adapter = FashnVTONLocalAdapter(
        FashnVTONConfig(device="cpu", enable_identity_compositing=True)
    )
    adapter.tryon_model = _StubModel()
    adapter._loaded = True
    adapter._loaded_info = {"model_load_time_ms": 1234.5}

    art = PreprocessingArtifact(
        photo_id="p1",
        category="full_body_front",
        width=576,
        height=768,
        normalized_image_ref=str(person_p),
    )
    req = adapter.prepare_inputs(art, str(garment_p), garment_photo_type="flat-lay")["request"]
    req.num_inference_steps = 1
    req.seed = 42
    out = adapter.generate(req)

    # Only 2 parser calls total: 1 in preprocessing (person), 1 in compositing (output)
    assert len(predict_calls) == 2
    assert out.metadata["identity_compositing"]["seg_person_reuse"] == "exact"
    assert out.metadata["model_reused"] is True
    assert out.model_load_time_ms == 0.0
    assert out.metadata["model_load_time_ms"] == 0.0

    # Larger input triggers nearest_resized reuse instead of recomputing person seg
    predict_calls.clear()
    person_big = tmp_path / "p_big.png"
    Image.new("RGB", (896, 1200), (200, 200, 200)).save(person_big)
    art_big = PreprocessingArtifact(
        photo_id="p2",
        category="full_body_front",
        width=896,
        height=1200,
        normalized_image_ref=str(person_big),
    )
    req_big = adapter.prepare_inputs(art_big, str(garment_p), garment_photo_type="flat-lay")["request"]
    req_big.num_inference_steps = 1
    req_big.seed = 42
    out_big = adapter.generate(req_big)
    assert len(predict_calls) == 2
    assert out_big.metadata["identity_compositing"]["seg_person_reuse"] == "nearest_resized"


def test_fast_rmsnorm_complex_rope_and_dtype_resolution(monkeypatch):
    from ai_engine.tryon.fashn_adapter import _resolve_target_dtype
    from ai_engine.tryon.fashn_vton.tryon_mmdit import RMSNorm, apply_rope, rope
    from config import build_config

    torch.manual_seed(0)
    norm = RMSNorm(16)
    x = torch.randn(2, 4, 16, dtype=torch.float32)
    ref_norm = (x * torch.rsqrt(torch.mean(x**2, dim=-1, keepdim=True) + 1e-6)) * norm.scale
    assert torch.allclose(norm(x), ref_norm, atol=1e-5)

    pos = torch.arange(8, dtype=torch.float32).unsqueeze(0)
    pe_mat = rope(pos, 16, 10000).unsqueeze(1)
    pe_complex = torch.complex(pe_mat[..., 0, 0], pe_mat[..., 1, 0]).contiguous()
    q = torch.randn(1, 2, 8, 16, dtype=torch.float32)
    k = torch.randn(1, 2, 8, 16, dtype=torch.float32)
    qr_mat, kr_mat = apply_rope(q, k, pe_mat)
    qr_c, kr_c = apply_rope(q, k, pe_complex)
    assert torch.allclose(qr_mat, qr_c, atol=1e-6)
    assert torch.allclose(kr_mat, kr_c, atol=1e-6)

    assert _resolve_target_dtype(torch.device("cpu"), "float16") is torch.float32
    assert _resolve_target_dtype(torch.device("mps"), "bfloat16") is torch.bfloat16
    assert _resolve_target_dtype(torch.device("mps"), "fp16") is torch.float16
    with pytest.raises(VTONInferenceError):
        _resolve_target_dtype(torch.device("mps"), "int8")

    monkeypatch.setenv("SECRET_KEY", "x" * 32)
    monkeypatch.setenv("JWT_SECRET_KEY", "y" * 32)
    monkeypatch.delenv("FASHN_DTYPE", raising=False)
    assert build_config("development")["FASHN_DTYPE"] == "float16"
    monkeypatch.setenv("FASHN_DTYPE", "bfloat16")
    assert build_config("development")["FASHN_DTYPE"] == "bfloat16"
    assert FashnVTONConfig().dtype == "float16"
