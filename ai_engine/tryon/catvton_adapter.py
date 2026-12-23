"""Official-reference CatVTON local pipeline & VTONModelAdapter implementation.

Closely follows ``Zheng-Chong/CatVTON`` (``CatVTONPipeline``, ``init_adapter``,
``SkipAttnProcessor``, height-axis ``dim=-2`` latent concatenation, and
``mask < 0.5`` masking semantics) with targeted Apple Silicon 8 GB protections:
- Query-chunked + per-head self-attention (``QueryChunkedSelfAttnProcessor``)
- Optional UNet GEGLU forward chunking
- Sequential classifier-free guidance (``batch_size=1`` per pass)
- FP16 UNet paired strictly with FP32 ``sd-vae-ft-mse`` decoding
- Staged MPS residency (never holding FP16 UNet and FP32 VAE decode buffers simultaneously)
- Explicit load/unload lifecycle and zero silent CPU fallback on MPS failure
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import inspect
from io import BytesIO
import os
from pathlib import Path
import resource
import threading
import time
from typing import Any, Callable

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from ai_engine.preprocessing.contracts import (
    PreprocessingArtifact,
    VTONGenerationRequest,
    VTONGenerationResult,
    VTONModelAdapter,
)
from ai_engine.tryon.attention import (
    AttnProcessor2_0,
    QueryChunkedSelfAttnProcessor,
    SkipAttnProcessor,
    get_catvton_trainable_attention_modules,
    init_catvton_adapter,
    load_catvton_attention_weights,
)
from ai_engine.tryon.checkpoints import (
    default_checkpoints_root,
    inspect_local_checkpoints,
)


class VTONAdapterError(RuntimeError):
    """Base error raised by the local CatVTON adapter."""


class VTONCheckpointMissingError(VTONAdapterError):
    """Raised when required local checkpoint files have not been downloaded."""


class VTONDeviceError(VTONAdapterError):
    """Raised when the requested accelerator (e.g., Apple MPS) is unavailable or fails."""


class VTONInferenceError(VTONAdapterError):
    """Raised when CatVTON preprocessing, denoising, or VAE decoding fails."""


@dataclass(frozen=True, slots=True)
class CatVTONConfig:
    checkpoints_dir: str | None = None
    device: str = "mps"
    unet_dtype: str = "float16"
    vae_dtype: str = "float32"
    use_query_chunked_attention: bool = True
    query_chunk_size: int = 512
    slice_attention_heads: bool = True
    enable_unet_forward_chunking: bool = False
    unet_forward_chunk_size: int = 1024
    sequential_cfg: bool = True
    staged_offload: bool = True
    enable_vae_slicing: bool = True


def _resolve_dtype(name: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    key = name.strip().lower()
    if key not in mapping:
        raise ValueError(f"Unsupported torch dtype string: {name!r}")
    return mapping[key]


def _get_peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS ru_maxrss is reported in bytes; Linux reports kilobytes
    if os.uname().sysname.lower() == "darwin":
        return round(rss / (1024 * 1024), 2)
    return round(rss / 1024, 2)


def _get_mps_memory_mb() -> tuple[float | None, float | None]:
    if not torch.backends.mps.is_available():
        return None, None
    alloc = round(torch.mps.current_allocated_memory() / (1024 * 1024), 2)
    driver = round(torch.mps.driver_allocated_memory() / (1024 * 1024), 2)
    return alloc, driver


def _flush_device_cache(device: torch.device | str) -> None:
    gc.collect()
    if str(device).startswith("mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()


def composite_rgba_onto_white(image: Image.Image) -> Image.Image:
    """Composite transparent cutouts onto solid white so hidden RGB never leaks."""
    if image.mode in {"RGBA", "LA"} or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(canvas, rgba).convert("RGB")
    return image.convert("RGB")


def resize_and_crop(
    image: Image.Image,
    size: tuple[int, int],
    resample: int = Image.Resampling.LANCZOS,
) -> Image.Image:
    """Match official CatVTON center-crop to target aspect ratio followed by resize."""
    w, h = image.size
    target_w, target_h = size
    if w / float(h) < target_w / float(target_h):
        new_w = w
        new_h = max(1, (w * target_h) // target_w)
    else:
        new_h = h
        new_w = max(1, (h * target_w) // target_h)
    cropped = image.crop(
        ((w - new_w) // 2, (h - new_h) // 2, (w + new_w) // 2, (h + new_h) // 2)
    )
    return cropped.resize((target_w, target_h), resample)


def resize_and_padding(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Match official CatVTON proportional garment resize centered on pure white."""
    rgb = composite_rgba_onto_white(image)
    w, h = rgb.size
    target_w, target_h = size
    if w / float(h) < target_w / float(target_h):
        new_h = target_h
        new_w = max(1, (w * target_h) // h)
    else:
        new_w = target_w
        new_h = max(1, (h * target_w) // w)
    resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_w, target_h), (255, 255, 255))
    canvas.paste(resized, ((target_w - new_w) // 2, (target_h - new_h) // 2))
    return canvas


def prepare_image_tensor(image: Image.Image) -> torch.Tensor:
    """Convert PIL RGB image to float32 [1, 3, H, W] scaled to [-1.0, 1.0]."""
    arr = np.array(image.convert("RGB"), dtype=np.float32)[None, ...]
    arr = arr.transpose(0, 3, 1, 2)
    return torch.from_numpy(arr) / 127.5 - 1.0


def prepare_mask_tensor(mask_image: Image.Image) -> torch.Tensor:
    """Convert grayscale PIL mask to binary float32 [1, 1, H, W] in {0.0, 1.0}."""
    arr = np.array(mask_image.convert("L"), dtype=np.float32)[None, None, ...] / 255.0
    arr[arr < 0.5] = 0.0
    arr[arr >= 0.5] = 1.0
    return torch.from_numpy(arr)


def repaint_result(
    generated: Image.Image,
    person_image: Image.Image,
    mask_image: Image.Image,
    *,
    feather_px: float = 0.0,
) -> Image.Image:
    """Blend generated pixels inside the agnostic mask while strictly preserving outside pixels.

    When ``feather_px > 0``, softening is constrained inside the binary mask perimeter
    (``min(blurred, binary_mask)``) so non-target body/clothing pixels never bleed outward.
    """
    gen_np = np.array(generated.convert("RGB"), dtype=np.float32)
    per_np = np.array(person_image.convert("RGB"), dtype=np.float32)
    mask_np = np.array(mask_image.convert("L"), dtype=np.float32) / 255.0
    if feather_px > 0.0:
        import cv2

        k = max(3, int(round(feather_px * 2.0)) | 1)
        blurred = cv2.GaussianBlur(mask_np, (k, k), sigmaX=max(0.5, feather_px * 0.5))
        mask_np = np.minimum(blurred, mask_np)
    alpha = mask_np[..., None]
    blended = gen_np * alpha + per_np * (1.0 - alpha)
    return Image.fromarray(np.clip(np.round(blended), 0, 255).astype(np.uint8))


def _compute_vae_encodings(
    image: torch.Tensor,
    vae: torch.nn.Module,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Encode pixel tensor in [-1, 1] into scaled VAE latents matching official utils.py."""
    pixel_values = image.to(memory_format=torch.contiguous_format).to(
        device=vae.device, dtype=vae.dtype
    )
    with torch.no_grad():
        dist = vae.encode(pixel_values).latent_dist
        sample_params = inspect.signature(dist.sample).parameters
        if generator is not None and "generator" in sample_params:
            latents = dist.sample(generator=generator)
        else:
            latents = dist.sample()
    return latents * float(vae.config.scaling_factor)


class CatVTONLocalAdapter(VTONModelAdapter):
    """VTONModelAdapter backed by local selective CatVTON weights (MPS or explicit CPU)."""

    model_name = "catvton-mix-48k-1024-local"

    def __init__(self, config: CatVTONConfig | None = None) -> None:
        self.config = config or CatVTONConfig()
        self._lock = threading.RLock()
        self._loaded = False
        self.unet = None
        self.vae = None
        self.noise_scheduler = None
        self.attn_modules = None
        self._loaded_info: dict[str, Any] = {}

    def _checkpoints_root(self) -> Path:
        if self.config.checkpoints_dir:
            return Path(self.config.checkpoints_dir).expanduser().resolve()
        return default_checkpoints_root()

    def _validate_target_device(self) -> torch.device:
        requested = self.config.device.strip().lower()
        if requested == "mps":
            if not torch.backends.mps.is_built():
                raise VTONDeviceError(
                    "PyTorch was not built with Apple MPS support; refusing silent CPU fallback."
                )
            if not torch.backends.mps.is_available():
                raise VTONDeviceError(
                    "Apple MPS device is not available (torch.backends.mps.is_available() == False); "
                    "refusing silent CPU fallback."
                )
            return torch.device("mps")
        if requested == "cpu":
            return torch.device("cpu")
        raise VTONDeviceError(f"Unsupported CatVTON execution device: {self.config.device!r}")

    def is_loaded(self) -> bool:
        with self._lock:
            return self._loaded and self.unet is not None and self.vae is not None

    def get_runtime_info(self) -> dict[str, Any]:
        alloc_mb, driver_mb = _get_mps_memory_mb()
        return {
            "model_name": self.model_name,
            "loaded": self.is_loaded(),
            "device": self.config.device,
            "unet_dtype": self.config.unet_dtype,
            "vae_dtype": self.config.vae_dtype,
            "use_query_chunked_attention": self.config.use_query_chunked_attention,
            "query_chunk_size": self.config.query_chunk_size,
            "slice_attention_heads": self.config.slice_attention_heads,
            "sequential_cfg": self.config.sequential_cfg,
            "staged_offload": self.config.staged_offload,
            "peak_rss_mb": _get_peak_rss_mb(),
            "mps_allocated_mb": alloc_mb,
            "mps_driver_mb": driver_mb,
            **self._loaded_info,
        }

    def load(self) -> dict[str, Any]:
        """Explicitly load selective FP16 UNet, CatVTON attn1 weights, FP32 VAE, and DDIM."""
        with self._lock:
            if self.is_loaded():
                return dict(self._loaded_info)

            device = self._validate_target_device()
            ckpt_root = self._checkpoints_root()
            inventory = inspect_local_checkpoints(ckpt_root)
            if not inventory["all_ready"]:
                missing = [
                    f["filename"] for f in inventory["files"] if not f["ready"]
                ]
                raise VTONCheckpointMissingError(
                    "Required CatVTON checkpoints are missing or incomplete: "
                    f"{missing}. Run 'python -m ai_engine.tryon.checkpoints --download' first."
                )

            from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
            from safetensors.torch import load_file

            unet_dtype = _resolve_dtype(self.config.unet_dtype)
            vae_dtype = _resolve_dtype(self.config.vae_dtype)

            sd15_dir = ckpt_root / "sd15-inpainting"
            vae_dir = ckpt_root / "sd-vae-ft-mse"
            attn_dir = ckpt_root / "catvton" / "mix-48k-1024" / "attention"

            t0 = time.perf_counter()
            noise_scheduler = None
            vae = None
            unet = None
            try:
                noise_scheduler = DDIMScheduler.from_pretrained(
                    str(sd15_dir),
                    subfolder="scheduler",
                    local_files_only=True,
                )

                vae = AutoencoderKL.from_pretrained(
                    str(vae_dir),
                    torch_dtype=vae_dtype,
                    use_safetensors=True,
                    local_files_only=True,
                )
                if self.config.enable_vae_slicing:
                    vae.enable_slicing()
                vae.eval()

                unet = UNet2DConditionModel.from_pretrained(
                    str(sd15_dir),
                    subfolder="unet",
                    torch_dtype=unet_dtype,
                    variant="fp16" if unet_dtype == torch.float16 else None,
                    use_safetensors=True,
                    local_files_only=True,
                )

                if self.config.use_query_chunked_attention:
                    self_attn_cls = QueryChunkedSelfAttnProcessor
                    attn_kwargs = {
                        "query_chunk_size": self.config.query_chunk_size,
                        "slice_heads": self.config.slice_attention_heads,
                    }
                else:
                    self_attn_cls = AttnProcessor2_0
                    attn_kwargs = {}

                init_catvton_adapter(
                    unet,
                    cross_attn_cls=SkipAttnProcessor,
                    self_attn_cls=self_attn_cls,
                    **attn_kwargs,
                )
                attn_modules = get_catvton_trainable_attention_modules(unet)

                # Load 16 CatVTON attn1 blocks strictly by ordered module match (no index drift)
                attn_weights_path = attn_dir / "model.safetensors"
                ckpt_sd = load_file(str(attn_weights_path), device="cpu")
                attn_load_stats = load_catvton_attention_weights(
                    unet, ckpt_sd, dtype=unet_dtype
                )
                del ckpt_sd
                unet.to(dtype=unet_dtype)
                if self.config.enable_unet_forward_chunking and hasattr(
                    unet, "enable_forward_chunking"
                ):
                    unet.enable_forward_chunking(
                        chunk_size=self.config.unet_forward_chunk_size,
                        dim=1,
                    )
                unet.eval()

                if self.config.staged_offload:
                    vae.to("cpu", dtype=vae_dtype)
                    unet.to("cpu", dtype=unet_dtype)
                else:
                    vae.to(device, dtype=vae_dtype)
                    unet.to(device, dtype=unet_dtype)

                if device.type == "mps":
                    torch.mps.synchronize()

            except Exception as exc:
                del noise_scheduler, vae, unet
                _flush_device_cache(device)
                if isinstance(exc, VTONAdapterError):
                    raise
                raise VTONInferenceError(
                    f"Failed to initialize CatVTON on {device}: {exc}"
                ) from exc

            load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            alloc_mb, driver_mb = _get_mps_memory_mb()

            self.noise_scheduler = noise_scheduler
            self.vae = vae
            self.unet = unet
            self.attn_modules = attn_modules
            self._loaded = True
            self._loaded_info = {
                "model_load_time_ms": load_ms,
                "device_resolved": str(device),
                "attn1_weight_keys": attn_load_stats["loaded_tensors"],
                "attn1_blocks_loaded": attn_load_stats["attn1_blocks"],
                "load_peak_rss_mb": _get_peak_rss_mb(),
                "load_mps_allocated_mb": alloc_mb,
                "load_mps_driver_mb": driver_mb,
            }
            return dict(self._loaded_info)

    def unload(self) -> None:
        """Release UNet, VAE, and scheduler tensors and flush MPS allocator caches."""
        with self._lock:
            target_dev = self.config.device
            self.attn_modules = None
            self.noise_scheduler = None
            if self.unet is not None:
                try:
                    self.unet.to("cpu")
                except Exception:
                    pass
                self.unet = None
            if self.vae is not None:
                try:
                    self.vae.to("cpu")
                except Exception:
                    pass
                self.vae = None
            self._loaded = False
            self._loaded_info = {}
            _flush_device_cache(target_dev)

    def prepare_inputs(
        self,
        person_artifact: PreprocessingArtifact,
        garment_image_ref: str,
        *,
        garment_mask_ref: str | None = None,
        garment_category: str = "",
        tryon_region: str = "upper_body",
        target_canvas: tuple[int, int] = (576, 768),
    ) -> dict[str, Any]:
        """Adapt PreprocessingArtifact + Garment asset paths into a VTONGenerationRequest."""
        if not person_artifact.human_parse_mask_ref:
            raise ValueError(
                "PreprocessingArtifact.human_parse_mask_ref is required before CatVTON inference."
            )
        width, height = target_canvas
        return {
            "request": VTONGenerationRequest(
                person_image_ref=person_artifact.normalized_image_ref,
                person_mask_ref=person_artifact.human_parse_mask_ref,
                garment_image_ref=garment_image_ref,
                tryon_region=tryon_region,
                garment_category=garment_category,
                width=width,
                height=height,
            ),
            "garment_mask_ref": garment_mask_ref,
        }

    def generate(
        self,
        request: VTONGenerationRequest,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> VTONGenerationResult:
        """Run official-reference CatVTON denoising with MPS-safe chunking & FP32 VAE."""
        if request.width % 8 != 0 or request.height % 8 != 0:
            raise ValueError(
                f"Canvas size ({request.width}x{request.height}) must be divisible by 8."
            )

        with self._lock:
            device = self._validate_target_device()
            load_info = self.load() if not self.is_loaded() else dict(self._loaded_info)
            load_time_ms = float(load_info.get("model_load_time_ms", 0.0))

            unet_dtype = _resolve_dtype(self.config.unet_dtype)
            vae_dtype = _resolve_dtype(self.config.vae_dtype)
            concat_dim = -2  # Official CatVTON y-axis spatial concatenation

            t_start = time.perf_counter()
            peak_mps_alloc = 0.0
            peak_mps_driver = 0.0

            def _track_mps_peak() -> None:
                nonlocal peak_mps_alloc, peak_mps_driver
                alloc, drv = _get_mps_memory_mb()
                if alloc is not None:
                    peak_mps_alloc = max(peak_mps_alloc, alloc)
                if drv is not None:
                    peak_mps_driver = max(peak_mps_driver, drv)

            try:
                with Image.open(request.person_image_ref) as p_img:
                    person_raw = p_img.convert("RGB")
                with Image.open(request.person_mask_ref) as m_img:
                    mask_raw = m_img.convert("L")
                with Image.open(request.garment_image_ref) as g_img:
                    garment_raw = g_img.copy()

                if person_raw.size != mask_raw.size:
                    raise VTONInferenceError(
                        f"Person image size {person_raw.size} does not match mask size {mask_raw.size}."
                    )

                person_cropped = resize_and_crop(person_raw, (request.width, request.height))
                mask_cropped = resize_and_crop(
                    mask_raw,
                    (request.width, request.height),
                    resample=Image.Resampling.NEAREST,
                )
                garment_padded = resize_and_padding(
                    garment_raw, (request.width, request.height)
                )

                person_t = prepare_image_tensor(person_cropped)
                garment_t = prepare_image_tensor(garment_padded)
                mask_t = prepare_mask_tensor(mask_cropped)

                # Official masking semantics: erase pixels where mask >= 0.5
                masked_person_t = person_t * (mask_t < 0.5)

                # --- Stage A: VAE Encode (FP32) ---
                vae_generator = (
                    torch.Generator(device=device.type).manual_seed(int(request.seed))
                    if request.seed is not None
                    else None
                )
                t_vae_enc = time.perf_counter()
                self.vae.to(device, dtype=vae_dtype)
                with torch.inference_mode():
                    masked_latent = _compute_vae_encodings(
                        masked_person_t, self.vae, generator=vae_generator
                    ).to(dtype=unet_dtype)
                    condition_latent = _compute_vae_encodings(
                        garment_t, self.vae, generator=vae_generator
                    ).to(dtype=unet_dtype)
                if device.type == "mps":
                    torch.mps.synchronize()
                _track_mps_peak()
                vae_encode_ms = round((time.perf_counter() - t_vae_enc) * 1000.0, 2)

                if self.config.staged_offload:
                    self.vae.to("cpu")
                    _flush_device_cache(device)

                mask_latent = F.interpolate(
                    mask_t.to(device=device, dtype=unet_dtype),
                    size=masked_latent.shape[-2:],
                    mode="nearest",
                )

                del person_t, garment_t, masked_person_t, mask_t

                masked_latent_concat = torch.cat(
                    [masked_latent, condition_latent], dim=concat_dim
                )
                mask_latent_concat = torch.cat(
                    [mask_latent, torch.zeros_like(mask_latent)], dim=concat_dim
                )
                uncond_latent_concat = torch.cat(
                    [masked_latent, torch.zeros_like(condition_latent)], dim=concat_dim
                )

                # Seed generator cleanly (on CPU/device consistently)
                generator = None
                if request.seed is not None:
                    generator = torch.Generator(device="cpu").manual_seed(int(request.seed))

                noise = torch.randn(
                    masked_latent_concat.shape,
                    generator=generator,
                    device="cpu",
                    dtype=torch.float32,
                ).to(device=device, dtype=unet_dtype)

                self.noise_scheduler.set_timesteps(
                    request.num_inference_steps, device=device
                )
                timesteps = self.noise_scheduler.timesteps
                latents = noise * self.noise_scheduler.init_noise_sigma

                # Prepare extra step kwargs matching official pipeline.py
                sched_params = set(
                    inspect.signature(self.noise_scheduler.step).parameters.keys()
                )
                extra_step_kwargs: dict[str, Any] = {}
                if "eta" in sched_params:
                    extra_step_kwargs["eta"] = request.eta
                if "generator" in sched_params and generator is not None:
                    extra_step_kwargs["generator"] = generator

                do_cfg = request.guidance_scale > 1.0

                # --- Stage B: UNet Denoising (FP16) ---
                t_denoise = time.perf_counter()
                self.unet.to(device, dtype=unet_dtype)

                if not self.config.sequential_cfg and do_cfg:
                    batched_masked_concat = torch.cat(
                        [uncond_latent_concat, masked_latent_concat], dim=0
                    )
                    batched_mask_concat = torch.cat(
                        [mask_latent_concat, mask_latent_concat], dim=0
                    )

                with torch.inference_mode():
                    total_steps = len(timesteps)
                    for step_idx, t in enumerate(timesteps):
                        t_dev = t.to(device)
                        if not do_cfg:
                            scaled_latents = self.noise_scheduler.scale_model_input(
                                latents, t
                            )
                            unet_in = torch.cat(
                                [scaled_latents, mask_latent_concat, masked_latent_concat],
                                dim=1,
                            )
                            noise_pred = self.unet(
                                unet_in,
                                t_dev,
                                encoder_hidden_states=None,
                                return_dict=False,
                            )[0]
                        elif self.config.sequential_cfg:
                            scaled_latents = self.noise_scheduler.scale_model_input(
                                latents, t
                            )
                            uncond_in = torch.cat(
                                [scaled_latents, mask_latent_concat, uncond_latent_concat],
                                dim=1,
                            )
                            noise_pred_uncond = self.unet(
                                uncond_in,
                                t_dev,
                                encoder_hidden_states=None,
                                return_dict=False,
                            )[0]
                            del uncond_in

                            cond_in = torch.cat(
                                [scaled_latents, mask_latent_concat, masked_latent_concat],
                                dim=1,
                            )
                            noise_pred_cond = self.unet(
                                cond_in,
                                t_dev,
                                encoder_hidden_states=None,
                                return_dict=False,
                            )[0]
                            del cond_in

                            noise_pred = noise_pred_uncond + request.guidance_scale * (
                                noise_pred_cond - noise_pred_uncond
                            )
                        else:
                            scaled_latents = self.noise_scheduler.scale_model_input(
                                torch.cat([latents] * 2, dim=0), t
                            )
                            unet_in = torch.cat(
                                [scaled_latents, batched_mask_concat, batched_masked_concat],
                                dim=1,
                            )
                            noise_both = self.unet(
                                unet_in,
                                t_dev,
                                encoder_hidden_states=None,
                                return_dict=False,
                            )[0]
                            noise_pred_uncond, noise_pred_cond = noise_both.chunk(2)
                            noise_pred = noise_pred_uncond + request.guidance_scale * (
                                noise_pred_cond - noise_pred_uncond
                            )

                        latents = self.noise_scheduler.step(
                            noise_pred, t, latents, **extra_step_kwargs
                        ).prev_sample

                        if device.type == "mps":
                            torch.mps.synchronize()
                        if step_idx == 0 or step_idx == total_steps - 1:
                            _track_mps_peak()
                        if progress_callback is not None:
                            progress_callback(step_idx + 1, total_steps)

                denoise_ms = round((time.perf_counter() - t_denoise) * 1000.0, 2)

                del masked_latent, condition_latent, mask_latent
                del masked_latent_concat, mask_latent_concat, uncond_latent_concat

                if self.config.staged_offload:
                    self.unet.to("cpu")
                    _flush_device_cache(device)

                # --- Stage C: VAE Decode (Strictly FP32) ---
                t_vae_dec = time.perf_counter()
                person_latents = latents.split(latents.shape[concat_dim] // 2, dim=concat_dim)[0]
                person_latents = (
                    1.0 / float(self.vae.config.scaling_factor)
                ) * person_latents.to(device=device, dtype=vae_dtype)

                self.vae.to(device, dtype=vae_dtype)
                with torch.inference_mode():
                    decoded = self.vae.decode(person_latents).sample

                if device.type == "mps":
                    torch.mps.synchronize()
                _track_mps_peak()

                if not bool(torch.isfinite(decoded).all()):
                    raise VTONInferenceError(
                        "VAE decode produced NaN/Inf values even in FP32 precision."
                    )

                decoded_norm = (decoded / 2.0 + 0.5).clamp(0.0, 1.0)
                img_np = (
                    decoded_norm.cpu().permute(0, 2, 3, 1).float().numpy()[0] * 255.0
                )
                img_uint8 = np.clip(np.round(img_np), 0, 255).astype(np.uint8)
                generated_pil = Image.fromarray(img_uint8)

                # Check degenerate completely-uniform / black failure frame
                if float(img_np.std()) < 1.0:
                    raise VTONInferenceError(
                        f"VAE decoded a near-constant degenerate output frame (std={img_np.std():.3f})."
                    )

                vae_decode_ms = round((time.perf_counter() - t_vae_dec) * 1000.0, 2)

                if request.repaint:
                    final_pil = repaint_result(
                        generated_pil, person_cropped, mask_cropped, feather_px=3.5
                    )
                else:
                    final_pil = generated_pil

                out_buf = BytesIO()
                final_pil.save(out_buf, format="PNG", optimize=True)
                out_bytes = out_buf.getvalue()

                if request.output_image_ref:
                    out_path = Path(request.output_image_ref)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    out_path.write_bytes(out_bytes)

            except Exception as exc:
                _flush_device_cache(device)
                if isinstance(exc, VTONAdapterError):
                    raise
                raise VTONInferenceError(
                    f"CatVTON inference failed on {device}: {exc}"
                ) from exc
            finally:
                if self.config.staged_offload:
                    if self.vae is not None:
                        self.vae.to("cpu")
                    if self.unet is not None:
                        self.unet.to("cpu")
                _flush_device_cache(device)

            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            return VTONGenerationResult(
                output_image_bytes=out_bytes,
                width=request.width,
                height=request.height,
                mime_type="image/png",
                model_name=self.model_name,
                device=str(device),
                inference_time_ms=total_ms,
                model_load_time_ms=load_time_ms,
                peak_memory_mb=_get_peak_rss_mb(),
                mps_allocated_mb=peak_mps_alloc if device.type == "mps" else None,
                metadata={
                    "tryon_region": request.tryon_region,
                    "garment_category": request.garment_category,
                    "num_inference_steps": request.num_inference_steps,
                    "guidance_scale": request.guidance_scale,
                    "eta": request.eta,
                    "seed": request.seed,
                    "repaint_feather_px": 3.5 if request.repaint else 0.0,
                    "sequential_cfg": self.config.sequential_cfg,
                    "query_chunked_attention": self.config.use_query_chunked_attention,
                    "query_chunk_size": self.config.query_chunk_size,
                    "staged_offload": self.config.staged_offload,
                    "unet_dtype": str(unet_dtype),
                    "vae_dtype": str(vae_dtype),
                    "vae_encode_ms": vae_encode_ms,
                    "denoise_ms": denoise_ms,
                    "vae_decode_ms": vae_decode_ms,
                    "mps_driver_peak_mb": peak_mps_driver if device.type == "mps" else None,
                    "repaint": request.repaint,
                },
            )
