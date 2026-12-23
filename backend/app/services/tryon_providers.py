"""Swappable VTONModelAdapter provider implementations for Phase 4C.

Supports:
1. ``mock``: Fast deterministic Pillow-based adapter for automated tests and local UI development.
2. ``local_catvton``: Delegates directly to the untouched Phase 4B ``CatVTONLocalAdapter``.
3. ``hosted``: Explicit stub preserving the interface for future external GPU providers.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai_engine.preprocessing.contracts import (  # noqa: E402
    PreprocessingArtifact,
    VTONGenerationRequest,
    VTONGenerationResult,
    VTONModelAdapter,
)


class TryOnProviderError(RuntimeError):
    """Base error raised by a try-on inference provider."""

    def __init__(self, message: str, code: str = "provider_error") -> None:
        super().__init__(message)
        self.code = code


class HostedProviderNotConfiguredError(TryOnProviderError):
    """Raised when the hosted GPU provider is selected before configuration."""

    def __init__(self, message: str | None = None) -> None:
        super().__init__(
            message
            or "Hosted GPU virtual try-on provider is not configured yet. Use 'local_catvton' or 'mock'.",
            code="hosted_provider_not_configured",
        )


def _composite_rgba_white(image: Image.Image) -> Image.Image:
    if image.mode in {"RGBA", "LA"} or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(canvas, rgba).convert("RGB")
    return image.convert("RGB")


class MockVTONAdapter(VTONModelAdapter):
    """Deterministic lightweight VTONModelAdapter for fast backend and integration tests."""

    model_name = "wearify-mock-vton-v1"

    def __init__(
        self,
        *,
        step_delay_seconds: float = 0.0,
        fail_message: str | None = None,
    ) -> None:
        self._loaded = False
        self.step_delay_seconds = max(0.0, float(step_delay_seconds))
        self.fail_message = fail_message

    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> dict[str, Any]:
        self._loaded = True
        return {"model_load_time_ms": 0.5, "device_resolved": "mock"}

    def unload(self) -> None:
        self._loaded = False

    def get_runtime_info(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "loaded": self._loaded,
            "device": "mock",
        }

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
        if not person_artifact.human_parse_mask_ref:
            raise ValueError("PreprocessingArtifact.human_parse_mask_ref is required.")
        return {
            "request": VTONGenerationRequest(
                person_image_ref=person_artifact.normalized_image_ref,
                person_mask_ref=person_artifact.human_parse_mask_ref,
                garment_image_ref=garment_image_ref,
                tryon_region=tryon_region,
                garment_category=garment_category,
                width=target_canvas[0],
                height=target_canvas[1],
            ),
            "garment_mask_ref": garment_mask_ref,
        }

    def generate(
        self,
        request: VTONGenerationRequest,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> VTONGenerationResult:
        t0 = time.perf_counter()
        if not self._loaded:
            self.load()

        if self.fail_message:
            raise TryOnProviderError(self.fail_message, code="mock_inference_failure")

        steps = max(1, min(int(request.num_inference_steps or 4), 4))
        for idx in range(1, steps + 1):
            if self.step_delay_seconds > 0:
                time.sleep(self.step_delay_seconds)
            if progress_callback is not None:
                progress_callback(idx, steps)

        with Image.open(request.person_image_ref) as p_im:
            person_rgb = ImageOps.fit(
                p_im.convert("RGB"),
                (request.width, request.height),
                method=Image.Resampling.LANCZOS,
            )
        with Image.open(request.person_mask_ref) as m_im:
            mask_l = ImageOps.fit(
                m_im.convert("L"),
                (request.width, request.height),
                method=Image.Resampling.NEAREST,
            )
        with Image.open(request.garment_image_ref) as g_im:
            garment_rgb = ImageOps.fit(
                _composite_rgba_white(g_im),
                (request.width, request.height),
                method=Image.Resampling.LANCZOS,
            )

        p_arr = np.array(person_rgb, dtype=np.float32)
        g_arr = np.array(garment_rgb, dtype=np.float32)
        m_arr = (np.array(mask_l, dtype=np.float32) / 255.0)[..., None]

        # Blend garment colors inside masked clothing zone while preserving face/background
        blended = p_arr * (1.0 - m_arr) + (0.75 * g_arr + 0.25 * p_arr) * m_arr
        out_img = Image.fromarray(np.clip(np.round(blended), 0, 255).astype(np.uint8))

        buf = BytesIO()
        out_img.save(buf, format="PNG", optimize=True)
        out_bytes = buf.getvalue()

        if request.output_image_ref:
            out_path = Path(request.output_image_ref)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(out_bytes)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return VTONGenerationResult(
            output_image_bytes=out_bytes,
            width=request.width,
            height=request.height,
            mime_type="image/png",
            model_name=self.model_name,
            device="mock",
            inference_time_ms=elapsed_ms,
            model_load_time_ms=0.5,
            peak_memory_mb=None,
            mps_allocated_mb=None,
            metadata={
                "provider": "mock",
                "tryon_region": request.tryon_region,
                "garment_category": request.garment_category,
                "num_inference_steps": request.num_inference_steps,
                "guidance_scale": request.guidance_scale,
                "seed": request.seed,
            },
        )


class HostedVTONAdapter(VTONModelAdapter):
    """Placeholder VTONModelAdapter contract for future remote GPU try-on providers."""

    def __init__(
        self,
        *,
        provider_name: str = "",
        api_url: str = "",
    ) -> None:
        self.provider_name = provider_name.strip()
        self.api_url = api_url.strip()
        self.model_name = self.provider_name or "hosted-vton-unconfigured"

    def is_loaded(self) -> bool:
        return False

    def load(self) -> dict[str, Any]:
        raise HostedProviderNotConfiguredError()

    def unload(self) -> None:
        return None

    def get_runtime_info(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "loaded": False,
            "configured": bool(self.api_url),
            "device": "remote",
        }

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
        raise HostedProviderNotConfiguredError()

    def generate(
        self,
        request: VTONGenerationRequest,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> VTONGenerationResult:
        raise HostedProviderNotConfiguredError()


_LOCAL_ADAPTER_LOCK = threading.Lock()
_LOCAL_ADAPTER_INSTANCE: VTONModelAdapter | None = None
_LOCAL_ADAPTER_SIGNATURE: tuple[Any, ...] | None = None


def resolve_vton_adapter(provider: str, config: dict[str, Any]) -> VTONModelAdapter:
    """Instantiate or reuse the configured VTONModelAdapter by provider name."""
    global _LOCAL_ADAPTER_INSTANCE, _LOCAL_ADAPTER_SIGNATURE

    normalized = provider.strip().lower()
    if normalized == "mock":
        return MockVTONAdapter()

    if normalized == "hosted":
        return HostedVTONAdapter(
            provider_name=str(config.get("VTON_HOSTED_PROVIDER_NAME", "")),
            api_url=str(config.get("VTON_HOSTED_API_URL", "")),
        )

    if normalized == "local_catvton":
        from ai_engine.tryon.catvton_adapter import CatVTONConfig, CatVTONLocalAdapter

        device = str(config.get("VTON_DEVICE", "mps"))
        checkpoints_dir = str(config.get("CATVTON_CHECKPOINTS_DIR", ""))
        query_chunk_size = int(config.get("VTON_QUERY_CHUNK_SIZE", 512))
        sig = ("local_catvton", checkpoints_dir, device, query_chunk_size)

        with _LOCAL_ADAPTER_LOCK:
            if _LOCAL_ADAPTER_INSTANCE is None or _LOCAL_ADAPTER_SIGNATURE != sig:
                if _LOCAL_ADAPTER_INSTANCE is not None:
                    try:
                        _LOCAL_ADAPTER_INSTANCE.unload()
                    except Exception:
                        pass
                _LOCAL_ADAPTER_INSTANCE = CatVTONLocalAdapter(
                    CatVTONConfig(
                        checkpoints_dir=checkpoints_dir or None,
                        device=device,
                        query_chunk_size=query_chunk_size,
                    )
                )
                _LOCAL_ADAPTER_SIGNATURE = sig
            return _LOCAL_ADAPTER_INSTANCE

    if normalized == "local_fashn":
        from ai_engine.tryon.fashn_adapter import FashnVTONConfig, FashnVTONLocalAdapter

        device = str(config.get("VTON_DEVICE", "mps"))
        checkpoints_dir = str(config.get("FASHN_CHECKPOINTS_DIR", ""))
        human_parser_dir = str(config.get("FASHN_HUMAN_PARSER_DIR", ""))
        time_shift_mu = float(config.get("FASHN_TIME_SHIFT_MU", 1.5))
        skip_last = int(config.get("FASHN_SKIP_CFG_LAST_N_STEPS", 1))
        seg_free = bool(config.get("FASHN_SEGMENTATION_FREE", True))
        enable_id_comp = bool(config.get("FASHN_ENABLE_IDENTITY_COMPOSITING", True))
        dtype = str(config.get("FASHN_DTYPE", "float16")).strip().lower()
        sig = (
            "local_fashn",
            checkpoints_dir,
            human_parser_dir,
            device,
            dtype,
            time_shift_mu,
            skip_last,
            seg_free,
            enable_id_comp,
        )

        with _LOCAL_ADAPTER_LOCK:
            if _LOCAL_ADAPTER_INSTANCE is None or _LOCAL_ADAPTER_SIGNATURE != sig:
                if _LOCAL_ADAPTER_INSTANCE is not None:
                    try:
                        _LOCAL_ADAPTER_INSTANCE.unload()
                    except Exception:
                        pass
                _LOCAL_ADAPTER_INSTANCE = FashnVTONLocalAdapter(
                    FashnVTONConfig(
                        checkpoints_dir=checkpoints_dir or None,
                        human_parser_dir=human_parser_dir or None,
                        device=device,
                        dtype=dtype,
                        time_shift_mu=time_shift_mu,
                        skip_cfg_last_n_steps=skip_last,
                        segmentation_free=seg_free,
                        enable_identity_compositing=enable_id_comp,
                    )
                )
                _LOCAL_ADAPTER_SIGNATURE = sig
            return _LOCAL_ADAPTER_INSTANCE

    raise TryOnProviderError(
        f"Unsupported VTON provider '{provider}'.",
        code="invalid_provider",
    )


def unload_cached_local_adapter() -> None:
    """Explicitly release cached local CatVTON adapter weights during shutdown."""
    global _LOCAL_ADAPTER_INSTANCE, _LOCAL_ADAPTER_SIGNATURE
    with _LOCAL_ADAPTER_LOCK:
        if _LOCAL_ADAPTER_INSTANCE is not None:
            try:
                _LOCAL_ADAPTER_INSTANCE.unload()
            finally:
                _LOCAL_ADAPTER_INSTANCE = None
                _LOCAL_ADAPTER_SIGNATURE = None
