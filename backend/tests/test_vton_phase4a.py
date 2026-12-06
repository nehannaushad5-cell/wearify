from collections import namedtuple
import os
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel

from ai_engine.tryon.checkpoints import (
    CATVTON_SELECTIVE_MANIFEST,
    DEFAULT_SAFETY_BUFFER_BYTES,
    GIB_BYTES,
    MIN_SAFETY_FREE_GIB,
    CheckpointArtifactSpec,
    CheckpointDownloadError,
    InsufficientDiskSpaceError,
    download_selective_checkpoints,
    inspect_local_checkpoints,
    validate_disk_space,
)

DiskUsage = namedtuple("DiskUsage", ["total", "used", "free"])


def test_vton_dependencies_and_numpy_interop_intact():
    import accelerate
    import cv2
    import diffusers
    import huggingface_hub
    import mediapipe as mp
    from PIL import Image
    import safetensors

    assert torch.backends.mps.is_built() is True
    assert hasattr(diffusers, "UNet2DConditionModel")
    assert hasattr(diffusers, "AutoencoderKL")
    assert hasattr(diffusers, "DDIMScheduler")
    assert hasattr(accelerate, "load_checkpoint_in_model")
    assert hasattr(huggingface_hub, "hf_hub_download")
    assert hasattr(safetensors, "__version__")
    assert Image.__name__ == "PIL.Image"
    assert cv2.__version__
    assert mp.__version__ == "0.10.21"

    arr = np.linspace(-1.0, 1.0, num=4 * 16 * 12, dtype=np.float32).reshape(1, 4, 16, 12)
    tensor = torch.from_numpy(arr)
    roundtrip = tensor.numpy()
    assert np.allclose(arr, roundtrip)


def test_catvton_unet_vae_scheduler_structural_compatibility():
    unet_cfg = {
        "_class_name": "UNet2DConditionModel",
        "act_fn": "silu",
        "attention_head_dim": 8,
        "block_out_channels": [320, 640, 1280, 1280],
        "center_input_sample": False,
        "cross_attention_dim": 768,
        "down_block_types": [
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
            "DownBlock2D",
        ],
        "downsample_padding": 1,
        "flip_sin_to_cos": True,
        "freq_shift": 0,
        "in_channels": 9,
        "layers_per_block": 2,
        "mid_block_scale_factor": 1,
        "norm_eps": 1e-05,
        "norm_num_groups": 32,
        "out_channels": 4,
        "sample_size": 64,
        "up_block_types": [
            "UpBlock2D",
            "CrossAttnUpBlock2D",
            "CrossAttnUpBlock2D",
            "CrossAttnUpBlock2D",
        ],
    }
    scheduler_cfg = {
        "_class_name": "DDIMScheduler",
        "beta_end": 0.012,
        "beta_schedule": "scaled_linear",
        "beta_start": 0.00085,
        "clip_sample": False,
        "num_train_timesteps": 1000,
        "set_alpha_to_one": False,
        "steps_offset": 1,
        "skip_prk_steps": True,
    }
    vae_cfg = {
        "_class_name": "AutoencoderKL",
        "act_fn": "silu",
        "block_out_channels": [128, 256, 512, 512],
        "down_block_types": [
            "DownEncoderBlock2D",
            "DownEncoderBlock2D",
            "DownEncoderBlock2D",
            "DownEncoderBlock2D",
        ],
        "in_channels": 3,
        "latent_channels": 4,
        "layers_per_block": 2,
        "norm_num_groups": 32,
        "out_channels": 3,
        "sample_size": 256,
        "up_block_types": [
            "UpDecoderBlock2D",
            "UpDecoderBlock2D",
            "UpDecoderBlock2D",
            "UpDecoderBlock2D",
        ],
    }

    with torch.device("meta"):
        unet = UNet2DConditionModel.from_config(unet_cfg)
        vae = AutoencoderKL.from_config(vae_cfg)
    scheduler = DDIMScheduler.from_config(scheduler_cfg)

    assert unet.config.in_channels == 9
    assert unet.config.out_channels == 4
    attn1_mods = [m for n, m in unet.named_modules() if n.endswith(".attn1")]
    attn1_params = sum(p.numel() for m in attn1_mods for p in m.parameters())
    assert len(attn1_mods) == 16
    assert 49_500_000 <= attn1_params <= 49_700_000
    assert vae.config.latent_channels == 4
    assert scheduler.config.steps_offset == 1
    assert scheduler.config.clip_sample is False

    # Verify CatVTON spatial concatenation (dim=-2) and mask polarity semantics
    # Mask >= 0.5 marks region to replace (erased in masked_image = image * (mask < 0.5))
    h, w = 64, 48  # 512x384 equivalent latent divisibility check
    person_img = torch.ones((1, 3, h, w), dtype=torch.float32)
    mask_tensor = torch.zeros((1, 1, h, w), dtype=torch.float32)
    mask_tensor[:, :, 16:48, 12:36] = 1.0  # inpaint target region
    masked_image = person_img * (mask_tensor < 0.5)
    assert torch.all(masked_image[:, :, 16:48, 12:36] == 0.0)
    assert torch.all(masked_image[:, :, :16, :] == 1.0)

    masked_latent = torch.zeros((1, 4, h // 8, w // 8), dtype=torch.float16)
    garment_latent = torch.zeros((1, 4, h // 8, w // 8), dtype=torch.float16)
    mask_latent = torch.nn.functional.interpolate(
        mask_tensor.to(torch.float16), size=masked_latent.shape[-2:], mode="nearest"
    )
    masked_latent_concat = torch.cat([masked_latent, garment_latent], dim=-2)
    mask_latent_concat = torch.cat([mask_latent, torch.zeros_like(mask_latent)], dim=-2)
    noisy_latents = torch.zeros_like(masked_latent_concat)
    unet_input = torch.cat([noisy_latents, mask_latent_concat, masked_latent_concat], dim=1)
    assert unet_input.shape == (1, 9, (2 * h) // 8, w // 8)
    decoded_half = noisy_latents.split(noisy_latents.shape[-2] // 2, dim=-2)[0]
    assert decoded_half.shape == masked_latent.shape


def test_selective_manifest_excludes_heavy_aux_files_and_tracks_licenses():
    filenames = [spec.filename for spec in CATVTON_SELECTIVE_MANIFEST]
    assert "mix-48k-1024/attention/model.safetensors" in filenames
    assert "unet/diffusion_pytorch_model.fp16.safetensors" in filenames
    assert "diffusion_pytorch_model.safetensors" in filenames

    forbidden = (
        "safety_checker",
        "text_encoder",
        "DensePose",
        "SCHP",
        "sd-v1-5-inpainting.ckpt",
        "diffusion_pytorch_model.bin",
    )
    for item in filenames:
        for bad in forbidden:
            assert bad not in item

    inventory = inspect_local_checkpoints(Path("/tmp/nonexistent-wearify-ckpts"))
    assert inventory["licenses_by_repo"] == {
        "zhengchong/CatVTON": "cc-by-nc-sa-4.0",
        "stable-diffusion-v1-5/stable-diffusion-inpainting": "creativeml-openrail-m",
        "stabilityai/sd-vae-ft-mse": "mit",
    }
    assert inventory["total_expected_bytes"] == 2_252_102_904


def test_artifact_spec_blocks_path_traversal(tmp_path):
    unsafe = CheckpointArtifactSpec(
        component="bad",
        repo_id="org/repo",
        revision="main",
        filename="../../etc/passwd",
        local_subdir="catvton",
        expected_bytes=10,
        license_id="mit",
    )
    with pytest.raises(ValueError, match="Unsafe checkpoint path"):
        unsafe.target_path(tmp_path)


def test_disk_space_guard_enforces_10_gib_minimum_threshold(tmp_path, monkeypatch):
    tiny_manifest = (
        CheckpointArtifactSpec(
            component="weights",
            repo_id="org/repo",
            revision="main",
            filename="weights.safetensors",
            local_subdir="sub",
            expected_bytes=2 * GIB_BYTES,
            license_id="mit",
        ),
    )

    # Reject attempting to bypass the 10 GiB floor
    with pytest.raises(ValueError, match="10.0 GiB"):
        validate_disk_space(tmp_path, min_free_gib=8.0, manifest=tiny_manifest)

    # Reject if current free disk is already < 10 GiB
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: DiskUsage(100 * GIB_BYTES, 90 * GIB_BYTES + 1, int(9.5 * GIB_BYTES)),
    )
    with pytest.raises(InsufficientDiskSpaceError) as exc_low_now:
        validate_disk_space(tmp_path, manifest=tiny_manifest)
    assert exc_low_now.value.report is not None
    assert exc_low_now.value.report.passed is False

    # Reject if current free disk is > 10 GiB (11.5 GiB), but download would leave < 10 GiB
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: DiskUsage(100 * GIB_BYTES, 88 * GIB_BYTES, int(11.5 * GIB_BYTES)),
    )
    with pytest.raises(InsufficientDiskSpaceError) as exc_projected:
        validate_disk_space(tmp_path, manifest=tiny_manifest)
    assert exc_projected.value.report.projected_free_gib < MIN_SAFETY_FREE_GIB

    # Pass cleanly when free disk leaves >= 10 GiB after weights + safety buffer
    enough_bytes = int(12.5 * GIB_BYTES) + DEFAULT_SAFETY_BUFFER_BYTES
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: DiskUsage(100 * GIB_BYTES, 80 * GIB_BYTES, enough_bytes),
    )
    report = validate_disk_space(tmp_path, manifest=tiny_manifest)
    assert report.passed is True
    assert report.projected_free_gib >= MIN_SAFETY_FREE_GIB


def test_selective_downloader_dry_run_and_mocked_download_and_skip_cached(
    tmp_path, monkeypatch
):
    small_manifest = (
        CheckpointArtifactSpec(
            component="cfg",
            repo_id="org/repo",
            revision="main",
            filename="config.json",
            local_subdir="part",
            expected_bytes=16,
            license_id="mit",
        ),
        CheckpointArtifactSpec(
            component="weights",
            repo_id="org/repo",
            revision="main",
            filename="sub/model.safetensors",
            local_subdir="part",
            expected_bytes=64,
            license_id="mit",
        ),
    )

    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: DiskUsage(100 * GIB_BYTES, 80 * GIB_BYTES, 15 * GIB_BYTES),
    )

    calls: list[tuple[str, str]] = []

    def _fake_download(*, repo_id, filename, revision, local_dir, dry_run=False):
        calls.append((repo_id, filename))
        dest = Path(local_dir) / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Create fake .cache folder to confirm cleanup
        (Path(local_dir) / ".cache" / "huggingface").mkdir(parents=True, exist_ok=True)
        payload_size = 16 if filename.endswith(".json") else 64
        dest.write_bytes(b"x" * payload_size)
        return str(dest)

    # Dry-run without remote check performs zero network downloader calls
    dry_result = download_selective_checkpoints(
        tmp_path,
        manifest=small_manifest,
        dry_run=True,
        verify_remote_sizes=False,
        downloader=_fake_download,
    )
    assert dry_result["mode"] == "dry_run"
    assert calls == []
    assert dry_result["inventory"]["all_ready"] is False

    # Actual download populates files, verifies exact byte counts, and removes .cache
    dl_result = download_selective_checkpoints(
        tmp_path,
        manifest=small_manifest,
        dry_run=False,
        downloader=_fake_download,
    )
    assert dl_result["mode"] == "download"
    assert len(calls) == 2
    assert dl_result["inventory"]["all_ready"] is True
    assert not (tmp_path / "part" / ".cache").exists()

    # Re-running skips cached files with 0 downloader calls
    calls.clear()
    second_run = download_selective_checkpoints(
        tmp_path,
        manifest=small_manifest,
        dry_run=False,
        downloader=_fake_download,
    )
    assert calls == []
    assert all(item["action"] == "cached_ready" for item in second_run["files"])

    # Corrupt byte size raises CheckpointDownloadError
    def _bad_size_download(*, repo_id, filename, revision, local_dir, dry_run=False):
        dest = Path(local_dir) / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"corrupt")
        return str(dest)

    (tmp_path / "part" / "config.json").unlink()
    with pytest.raises(CheckpointDownloadError, match="Integrity check failed"):
        download_selective_checkpoints(
            tmp_path,
            manifest=small_manifest,
            dry_run=False,
            downloader=_bad_size_download,
        )
