from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch
from diffusers import DDIMScheduler
from diffusers.models.attention_processor import Attention

from ai_engine.preprocessing.contracts import (
    HumanParsingHook,
    PreprocessingArtifact,
    VTONGenerationRequest,
    VTONModelAdapter,
)
from ai_engine.preprocessing.person_masker import (
    MediaPipeAgnosticMaskGenerator,
    PersonMaskerError,
)
from ai_engine.tryon.attention import (
    AttnProcessor2_0,
    QueryChunkedSelfAttnProcessor,
    SkipAttnProcessor,
    chunked_scaled_dot_product_attention,
)
from ai_engine.tryon.catvton_adapter import (
    CatVTONConfig,
    CatVTONLocalAdapter,
    VTONCheckpointMissingError,
    VTONDeviceError,
    composite_rgba_onto_white,
    resize_and_padding,
)

DEMO_DIR = (
    Path(__file__).resolve().parents[2] / "frontend" / "src" / "assets" / "demo"
)
DEMO_PROFILE_IMAGE = DEMO_DIR / "profile-photo.jpg"
DEMO_GARMENT_IMAGE = DEMO_DIR / "garment-photo.jpg"


def test_query_chunked_attention_matches_official_sdpa_and_attention_block():
    torch.manual_seed(42)

    for dtype, atol in ((torch.float32, 1e-5), (torch.float16, 2e-3)):
        q = torch.randn(1, 8, 512, 40, dtype=dtype)
        k = torch.randn(1, 8, 512, 40, dtype=dtype)
        v = torch.randn(1, 8, 512, 40, dtype=dtype)

        ref = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, dropout_p=0.0, is_causal=False
        )
        chunked_heads = chunked_scaled_dot_product_attention(
            q, k, v, query_chunk_size=128, slice_heads=True
        )
        chunked_q_only = chunked_scaled_dot_product_attention(
            q, k, v, query_chunk_size=128, slice_heads=False
        )

        assert torch.allclose(ref, chunked_heads, atol=atol, rtol=atol)
        assert torch.allclose(ref, chunked_q_only, atol=atol, rtol=atol)

    # Verify full Attention module equivalence between AttnProcessor2_0 and QueryChunkedSelfAttnProcessor
    attn = Attention(query_dim=320, heads=8, dim_head=40, bias=False)
    hidden = torch.randn(1, 256, 320, dtype=torch.float32)

    ref_proc = AttnProcessor2_0()
    chunk_proc = QueryChunkedSelfAttnProcessor(query_chunk_size=64, slice_heads=True)
    skip_proc = SkipAttnProcessor()

    out_ref = ref_proc(attn, hidden)
    out_chunk = chunk_proc(attn, hidden)
    out_skip = skip_proc(attn, hidden, encoder_hidden_states=torch.randn(1, 77, 768))

    assert torch.allclose(out_ref, out_chunk, atol=1e-5, rtol=1e-5)
    assert torch.equal(out_skip, hidden)


def test_rgba_garment_white_compositing_prevents_background_bleed():
    # Red background RGB behind transparent alpha must become pure white (#FFFFFF)
    rgba = Image.new("RGBA", (120, 120), (220, 20, 20, 0))
    for y in range(20, 100):
        for x in range(30, 90):
            rgba.putpixel((x, y), (30, 80, 110, 255))

    composited = composite_rgba_onto_white(rgba)
    assert composited.mode == "RGB"
    assert composited.getpixel((5, 5)) == (255, 255, 255)
    assert composited.getpixel((60, 60)) == (30, 80, 110)

    padded = resize_and_padding(rgba, (192, 256))
    assert padded.size == (192, 256)
    assert padded.getpixel((0, 0)) == (255, 255, 255)

    # Pure-white foreground garment preserves pure-white CatVTON studio padding
    white_rgba = Image.new("RGBA", (120, 120), (0, 0, 0, 0))
    for y in range(20, 100):
        for x in range(30, 90):
            white_rgba.putpixel((x, y), (250, 250, 252, 255))
    padded_white = resize_and_padding(white_rgba, (192, 256))
    assert padded_white.getpixel((0, 0)) == (255, 255, 255)
    assert padded_white.getpixel((96, 128)) == (250, 250, 252)


def test_repaint_result_feathering_strictly_preserves_unmasked_pixels():
    from ai_engine.tryon.catvton_adapter import repaint_result

    person = Image.new("RGB", (64, 64), (10, 40, 90))
    generated = Image.new("RGB", (64, 64), (240, 220, 180))
    mask = Image.new("L", (64, 64), 0)
    for y in range(16, 48):
        for x in range(16, 48):
            mask.putpixel((x, y), 255)

    feathered = repaint_result(generated, person, mask, feather_px=3.5)
    assert feathered.getpixel((8, 8)) == (10, 40, 90)
    assert feathered.getpixel((15, 32)) == (10, 40, 90)
    assert feathered.getpixel((32, 32)) == (240, 220, 180)


def test_adapter_contracts_no_silent_cpu_fallback_and_sequential_cfg_parity(
    tmp_path, monkeypatch
):
    adapter_mps = CatVTONLocalAdapter(CatVTONConfig(device="mps"))
    assert isinstance(adapter_mps, VTONModelAdapter)

    # Must raise VTONDeviceError rather than silently falling back to CPU when MPS unavailable
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(VTONDeviceError, match="refusing silent CPU fallback"):
        adapter_mps.load()

    # Missing checkpoints must fail explicitly on CPU device too
    adapter_missing = CatVTONLocalAdapter(
        CatVTONConfig(checkpoints_dir=str(tmp_path / "empty"), device="cpu")
    )
    with pytest.raises(VTONCheckpointMissingError, match="missing or incomplete"):
        adapter_missing.load()

    # Deterministic toy UNet + VAE wiring comparing sequential_cfg=True vs False
    class _ToyVAE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(scaling_factor=0.18215)
            self.dtype = torch.float32
            self.device = torch.device("cpu")

        def to(self, *args, **kwargs):
            return self

        def encode(self, x):
            z = x[:, :3, ::8, ::8].mean(dim=1, keepdim=True).repeat(1, 4, 1, 1)
            return SimpleNamespace(latent_dist=SimpleNamespace(sample=lambda: z))

        def decode(self, z):
            rgb = torch.nn.functional.interpolate(
                z[:, :3], scale_factor=8, mode="nearest"
            ).clamp(-1.0, 1.0)
            return SimpleNamespace(sample=rgb)

    class _ToyUNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(9, 4, kernel_size=1, bias=True)
            with torch.no_grad():
                self.conv.weight.fill_(0.02)
                self.conv.bias.zero_()

        def to(self, *args, **kwargs):
            if "dtype" in kwargs and kwargs["dtype"] is not None:
                return super().to(dtype=kwargs["dtype"])
            return super().to(*args, **kwargs)

        def forward(self, sample, timestep, encoder_hidden_states=None, return_dict=False):
            assert encoder_hidden_states is None
            assert sample.shape[1] == 9
            out = self.conv(sample)
            return (out,) if not return_dict else SimpleNamespace(sample=out)

    person_path = tmp_path / "person.png"
    mask_path = tmp_path / "mask.png"
    garment_path = tmp_path / "garment.png"

    person_img = Image.new("RGB", (64, 96), (120, 140, 160))
    mask_img = Image.new("L", (64, 96), 0)
    for y in range(24, 72):
        for x in range(16, 48):
            mask_img.putpixel((x, y), 255)
    garment_img = Image.new("RGB", (64, 96), (30, 90, 60))

    person_img.save(person_path)
    mask_img.save(mask_path)
    garment_img.save(garment_path)

    artifact = PreprocessingArtifact(
        photo_id="p1",
        category="full_body_front",
        width=64,
        height=96,
        normalized_image_ref=str(person_path),
        human_parse_mask_ref=str(mask_path),
    )

    def _run_toy(sequential_cfg: bool) -> bytes:
        adapter = CatVTONLocalAdapter(
            CatVTONConfig(
                device="cpu",
                unet_dtype="float32",
                vae_dtype="float32",
                sequential_cfg=sequential_cfg,
                staged_offload=False,
            )
        )
        adapter.vae = _ToyVAE()
        adapter.unet = _ToyUNet()
        adapter.noise_scheduler = DDIMScheduler(num_train_timesteps=1000)
        adapter._loaded = True
        adapter._loaded_info = {"model_load_time_ms": 1.0}

        prepared = adapter.prepare_inputs(
            artifact,
            str(garment_path),
            tryon_region="upper_body",
            target_canvas=(64, 96),
        )
        req: VTONGenerationRequest = prepared["request"]
        assert req.guidance_scale == 3.5
        req.num_inference_steps = 4
        req.guidance_scale = 2.5
        req.seed = 123
        res = adapter.generate(req)
        adapter.unload()
        assert adapter.is_loaded() is False
        return res.output_image_bytes

    out_seq = _run_toy(sequential_cfg=True)
    out_batch = _run_toy(sequential_cfg=False)
    assert out_seq == out_batch


def test_experimental_mediapipe_masker_implements_human_parsing_hook(tmp_path):
    assert DEMO_PROFILE_IMAGE.exists()
    assert DEMO_GARMENT_IMAGE.exists()

    masker = MediaPipeAgnosticMaskGenerator()
    assert isinstance(masker, HumanParsingHook)

    try:
        with Image.open(DEMO_PROFILE_IMAGE) as img:
            w, h = img.size

        for region in ("upper_body", "lower_body", "dresses"):
            mask_out = tmp_path / f"mask_{region}.png"
            artifact = PreprocessingArtifact(
                photo_id="demo-p",
                category="full_body_front",
                width=w,
                height=h,
                normalized_image_ref=str(DEMO_PROFILE_IMAGE),
                human_parse_mask_ref=str(mask_out),
                metadata={"tryon_region": region},
            )
            res = masker.parse_human(artifact)
            assert res["experimental"] is True
            assert res["semantic_parsing"] is False
            assert res["method"] == "experimental_mediapipe_anatomical_mask"
            assert 0.04 <= res["mask_coverage"] <= 0.60
            assert mask_out.is_file()

            arr = np.array(Image.open(mask_out))
            assert arr.shape == (h, w)
            assert set(np.unique(arr)).issubset({0, 255})

        # Garment-only image must be rejected cleanly instead of inventing a mask
        with Image.open(DEMO_GARMENT_IMAGE) as garment_img:
            with pytest.raises(PersonMaskerError, match="No human body landmarks"):
                masker.generate_agnostic_mask(garment_img, tryon_region="upper_body")
    finally:
        masker.close()
