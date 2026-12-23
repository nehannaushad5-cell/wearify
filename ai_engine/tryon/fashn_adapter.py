"""Official-reference FASHN VTON v1.5 local adapter for Apple Silicon MPS & explicit CPU.

Integrates the Apache-2.0 ``fashn_vton`` pixel-space MMDiT engine cleanly behind
Wearify's ``VTONModelAdapter`` contract with verified Apple Silicon 8 GB protections:
- Float64 CPU RoPE computation (`mps_safe_rope`) + cached `EmbedND` projection
- Meta-device initialization + direct `assign=True` safetensors load into BF16 MPS
- Sequential CFG (`batch_size=1`) with official 20-step fast preset
  (`num_timesteps=20`, `guidance_scale=1.5`, `time_shift_mu=1.5`,
   `skip_cfg_last_n_steps=1`, `segmentation_free=True`)
- Automatic or explicit ``flat-lay`` vs ``model`` garment preprocessing on CPU
- Experiment B validated region-aware identity-preservation compositing on CPU
- MPS driver-memory flushing (`> 82%`) and clean safety abort (`> 98.5%`)
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
from io import BytesIO
import os
from pathlib import Path
import resource
import secrets
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageOps
from safetensors import safe_open
from safetensors.torch import load_file
import torch

from ai_engine.postprocessing.identity_compositor import apply_identity_preservation
from ai_engine.preprocessing.contracts import (
    PreprocessingArtifact,
    VTONGenerationRequest,
    VTONGenerationResult,
    VTONModelAdapter,
)
from ai_engine.preprocessing.human_parser import (
    HumanParserCheckpointMissingError,
    default_human_parser_dir,
)
from ai_engine.tryon.catvton_adapter import (
    VTONAdapterError,
    VTONCheckpointMissingError,
    VTONDeviceError,
    VTONInferenceError,
)
from ai_engine.tryon.checkpoints import (
    FASHN_VTON_SELECTIVE_MANIFEST,
    HUMAN_PARSER_SELECTIVE_MANIFEST,
    default_checkpoints_root,
    inspect_local_checkpoints,
)
from ai_engine.tryon.fashn_vton import tryon_mmdit as tryon_mmdit_mod
from ai_engine.tryon.fashn_vton.dwpose import DWposeDetector, draw_pose
from ai_engine.tryon.fashn_vton.human_parser_compat import (
    CATEGORY_TO_BODY_COVERAGE,
    FashnHumanParser,
)
from ai_engine.tryon.fashn_vton.preprocessing import (
    BODY_COVERAGE_TO_FASHN_LABELS,
    FASHN_LABELS_TO_IDS,
    AspectPreserveResize,
    ResizePad,
    create_clothing_agnostic_image,
    create_garment_image,
)
from ai_engine.tryon.fashn_vton.tryon_mmdit import TryOnModel
from ai_engine.tryon.fashn_vton.utils import (
    get_dummy_dw_keypoints,
    get_rf_schedule,
    normalize_uint8_to_neg1_1,
    numpy_to_torch,
    tensor_to_pil,
)

VALID_GARMENT_PHOTO_TYPES = ("auto", "flat-lay", "model")

_REGION_TO_FASHN_CATEGORY: dict[str, str] = {
    "upper_body": "tops",
    "lower_body": "bottoms",
    "dresses": "one-pieces",
}


def mps_safe_rope(pos: torch.Tensor, dim: int, theta: int) -> torch.Tensor:
    """Compute RoPE rotary frequencies on CPU float64 from contiguous positions."""
    if dim % 2 != 0:
        raise ValueError(f"RoPE dimension must be even, got {dim}.")
    orig_device = pos.device
    pos_cpu = pos.detach().contiguous().to(device="cpu", dtype=torch.float64)
    scale = torch.arange(0, dim, 2, dtype=torch.float64, device="cpu") / dim
    omega = 1.0 / (theta**scale)
    out = torch.einsum("...n,d->...nd", pos_cpu, omega)
    out = torch.stack(
        [torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)],
        dim=-1,
    )
    b, n, d = out.shape[0], out.shape[1], out.shape[2]
    out = out.reshape(b, n, d, 2, 2).float()
    return out.to(device=orig_device)


def make_cpu_pe_forward(model: torch.nn.Module):
    """Precompute and cache EmbedND RoPE on CPU float64 for Apple MPS stability."""
    pe_embedder = model.pe_embedder
    axes_dim = pe_embedder.axes_dim
    theta = pe_embedder.theta
    grid_h = model.input_shape[0] // model.patch_size
    grid_w = model.input_shape[1] // model.patch_size
    cache: dict[tuple[int, int, str], torch.Tensor] = {}

    def _compute_parts(ids_cpu: torch.Tensor) -> torch.Tensor:
        parts = []
        for idx in range(ids_cpu.shape[-1]):
            dim = axes_dim[idx]
            scale = torch.arange(0, dim, 2, dtype=torch.float64, device="cpu") / dim
            omega = 1.0 / (theta**scale)
            out = torch.einsum("...n,d->...nd", ids_cpu[..., idx], omega)
            out = torch.stack(
                [torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)],
                dim=-1,
            )
            b, n, d = out.shape[0], out.shape[1], out.shape[2]
            parts.append(out.reshape(b, n, d, 2, 2).float())
        return torch.cat(parts, dim=-3).unsqueeze(1).contiguous()

    def _forward(ids: torch.Tensor) -> torch.Tensor:
        key = (ids.shape[0], ids.shape[1], str(ids.device))
        if key in cache:
            return cache[key]
        if ids.shape[1] == grid_h * grid_w:
            ids_cpu = torch.zeros(
                ids.shape[0], grid_h, grid_w, 3, dtype=torch.float64, device="cpu"
            )
            ids_cpu[..., 1] = torch.arange(grid_h, dtype=torch.float64)[:, None]
            ids_cpu[..., 2] = torch.arange(grid_w, dtype=torch.float64)[None, :]
            ids_cpu = ids_cpu.reshape(ids.shape[0], grid_h * grid_w, 3)
        else:
            if ids.device.type == "mps":
                torch.mps.synchronize()
            ids_cpu = ids.detach().contiguous().to(device="cpu", dtype=torch.float64)

        emb_cpu = _compute_parts(ids_cpu)
        if not bool(torch.isfinite(emb_cpu).all()):
            raise VTONInferenceError("EmbedND RoPE computation produced non-finite values.")
        emb_complex = torch.complex(
            emb_cpu[..., 0, 0], emb_cpu[..., 1, 0]
        ).contiguous()
        emb_target = emb_complex.to(device=ids.device)
        if ids.device.type == "mps":
            torch.mps.synchronize()
        cache[key] = emb_target
        return emb_target

    return _forward


def classify_garment_photo_type_from_seg(
    seg_map: np.ndarray,
    *,
    fashn_category: str = "",
) -> str:
    """Classify garment photo as 'model' or 'flat-lay' from FashnHumanParser labels."""
    face_hair = np.isin(
        seg_map, (FASHN_LABELS_TO_IDS["face"], FASHN_LABELS_TO_IDS["hair"])
    )
    limbs = np.isin(
        seg_map,
        (
            FASHN_LABELS_TO_IDS["arms"],
            FASHN_LABELS_TO_IDS["hands"],
            FASHN_LABELS_TO_IDS["legs"],
        ),
    )
    feet = seg_map == FASHN_LABELS_TO_IDS["feet"]
    torso = seg_map == FASHN_LABELS_TO_IDS["torso"]
    if (
        float(np.mean(face_hair)) >= 0.004
        or float(np.mean(limbs)) >= 0.015
        or float(np.mean(feet)) >= 0.004
        or float(np.mean(torso)) >= 0.005
    ):
        return "model"

    has_top = float(np.mean(seg_map == FASHN_LABELS_TO_IDS["top"])) >= 0.025
    has_bottom = float(
        np.mean(
            np.isin(
                seg_map, (FASHN_LABELS_TO_IDS["pants"], FASHN_LABELS_TO_IDS["skirt"])
            )
        )
    ) >= 0.025
    if (has_top and has_bottom) or (fashn_category == "bottoms" and has_top):
        return "model"
    return "flat-lay"


def detect_garment_photo_type(
    garment_image: Image.Image | str,
    *,
    human_parser_dir: str | None = None,
) -> tuple[str, np.ndarray]:
    """Detect whether a garment photo shows a human model or a flat-lay product shot."""
    parser = FashnHumanParser(model_id=human_parser_dir, device="cpu")
    try:
        seg = parser.predict(garment_image)
        return classify_garment_photo_type_from_seg(seg), seg
    finally:
        parser.close()


def _composite_rgba_onto_white(image: Image.Image) -> Image.Image:
    normalized = ImageOps.exif_transpose(image)
    has_alpha = normalized.mode in {"RGBA", "LA"} or (
        normalized.mode == "P" and "transparency" in normalized.info
    )
    if has_alpha:
        rgba = normalized.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(canvas, rgba).convert("RGB")
    return normalized.convert("RGB")


def _get_peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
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


def _resolve_target_dtype(device: torch.device, requested: str) -> torch.dtype:
    if device.type == "cpu":
        return torch.float32
    norm = (requested or "float16").strip().lower()
    if norm in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if norm in {"float16", "fp16"}:
        return torch.float16
    raise VTONInferenceError(
        f"Unsupported FASHN VTON dtype {requested!r}; allowed: 'bfloat16', 'float16'."
    )


def _resolve_fashn_category(tryon_region: str, garment_category: str = "") -> str:
    region = (tryon_region or "").strip().lower()
    if region in _REGION_TO_FASHN_CATEGORY:
        return _REGION_TO_FASHN_CATEGORY[region]
    cat = (garment_category or "").strip().lower()
    if cat in {"trousers", "jeans"}:
        return "bottoms"
    if cat == "dresses":
        return "one-pieces"
    return "tops"


@dataclass(frozen=True, slots=True)
class FashnVTONConfig:
    checkpoints_dir: str | None = None
    human_parser_dir: str | None = None
    device: str = "mps"
    dtype: str = "float16"
    time_shift_mu: float = 1.5
    skip_cfg_last_n_steps: int = 1
    segmentation_free: bool = True
    sequential_cfg: bool = True
    enable_identity_compositing: bool = True
    max_mps_empty_cache_fraction: float = 0.82
    max_mps_abort_fraction: float = 0.985


class FashnVTONLocalAdapter(VTONModelAdapter):
    """Local Apple Silicon / explicit-CPU adapter for FASHN VTON v1.5."""

    model_name = "fashn-vton-1.5-local"

    def __init__(self, config: FashnVTONConfig | None = None) -> None:
        self.config = config or FashnVTONConfig()
        self._lock = threading.RLock()
        self._loaded = False
        self.tryon_model: TryOnModel | None = None
        self._loaded_info: dict[str, Any] = {}

    def _checkpoints_root(self) -> Path:
        if self.config.checkpoints_dir:
            return Path(self.config.checkpoints_dir).expanduser().resolve()
        return default_checkpoints_root()

    def _fashn_weights_dir(self) -> Path:
        root = self._checkpoints_root()
        if (root / "model.safetensors").is_file() and (root / "dwpose").is_dir():
            return root
        return (root / "fashn-vton").resolve()

    def _human_parser_root(self) -> Path:
        if self.config.human_parser_dir:
            return Path(self.config.human_parser_dir).expanduser().resolve()
        return default_human_parser_dir()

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
        raise VTONDeviceError(f"Unsupported FASHN VTON execution device: {self.config.device!r}")

    def _inspect_checkpoints(self) -> tuple[Path, Path]:
        weights_dir = self._fashn_weights_dir()
        ckpt_parent = (
            weights_dir.parent
            if weights_dir.name == "fashn-vton"
            else self._checkpoints_root()
        )
        # Validate FASHN weights inside local subdir (supports both root checkpoints dir and direct fashn-vton dir)
        if weights_dir.name == "fashn-vton":
            inv = inspect_local_checkpoints(ckpt_parent, manifest=FASHN_VTON_SELECTIVE_MANIFEST)
            missing = [f["filename"] for f in inv["files"] if not f["ready"]]
        else:
            missing = []
            for spec in FASHN_VTON_SELECTIVE_MANIFEST:
                p = (weights_dir / spec.filename).resolve()
                if not p.is_file() or p.stat().st_size != spec.expected_bytes:
                    missing.append(spec.filename)

        if missing:
            raise VTONCheckpointMissingError(
                f"Required FASHN VTON checkpoints missing or incomplete in '{weights_dir}': {missing}."
            )

        hp_dir = self._human_parser_root()
        hp_missing = [
            Path(spec.filename).name
            for spec in HUMAN_PARSER_SELECTIVE_MANIFEST
            if not (hp_dir / Path(spec.filename).name).is_file()
        ]
        if hp_missing:
            raise VTONCheckpointMissingError(
                f"Required fashn-human-parser files missing in '{hp_dir}': {hp_missing}."
            )
        return weights_dir, hp_dir

    def is_loaded(self) -> bool:
        with self._lock:
            return self._loaded and self.tryon_model is not None

    def get_runtime_info(self) -> dict[str, Any]:
        alloc_mb, driver_mb = _get_mps_memory_mb()
        return {
            "model_name": self.model_name,
            "loaded": self.is_loaded(),
            "device": self.config.device,
            "dtype": self.config.dtype,
            "sequential_cfg": self.config.sequential_cfg,
            "segmentation_free": self.config.segmentation_free,
            "enable_identity_compositing": self.config.enable_identity_compositing,
            "peak_rss_mb": _get_peak_rss_mb(),
            "mps_allocated_mb": alloc_mb,
            "mps_driver_mb": driver_mb,
            **self._loaded_info,
        }

    def load(self) -> dict[str, Any]:
        """Load FASHN TryOnModel weights once using meta-init -> direct MPS assign."""
        with self._lock:
            if self.is_loaded():
                return dict(self._loaded_info)

            device = self._validate_target_device()
            weights_dir, _hp_dir = self._inspect_checkpoints()

            tryon_mmdit_mod.rope = mps_safe_rope
            target_dtype = _resolve_target_dtype(device, self.config.dtype)

            t0 = time.perf_counter()
            model = None
            state_dict = None
            try:
                weights_path = str(weights_dir / "model.safetensors")
                if device.type == "mps":
                    with torch.device("meta"):
                        model = TryOnModel()
                    if target_dtype == torch.float16:
                        # Stream key-by-key to avoid holding BF16 and FP16 copies simultaneously
                        state_dict = {}
                        with safe_open(weights_path, framework="pt", device="cpu") as sf:
                            for key in sf.keys():
                                tensor = sf.get_tensor(key)
                                if tensor.is_floating_point():
                                    tensor = tensor.to(dtype=torch.float16)
                                state_dict[key] = tensor.to(device="mps", non_blocking=False)
                                del tensor
                    else:
                        state_dict = load_file(weights_path, device="mps")
                    model.load_state_dict(state_dict, strict=True, assign=True)
                    del state_dict
                    state_dict = None
                    gc.collect()

                    meta_items = [
                        n
                        for n, t in list(model.named_parameters()) + list(model.named_buffers())
                        if t.is_meta
                    ]
                    if meta_items:
                        raise VTONInferenceError(
                            f"FASHN TryOnModel left uninitialized meta tensors: {meta_items[:5]}"
                        )

                    model.pe_embedder.forward = make_cpu_pe_forward(model)
                    model = model.eval()
                    # Pre-warm static image grid positional embeddings once cleanly on MPS
                    grid_tokens = (model.input_shape[0] // model.patch_size) * (
                        model.input_shape[1] // model.patch_size
                    )
                    _ = model.pe_embedder(
                        torch.zeros(1, grid_tokens, 3, device=device)
                    )
                    non_matching = [
                        n
                        for n, t in list(model.named_parameters()) + list(model.named_buffers())
                        if t.dtype != target_dtype or t.device.type != "mps"
                    ]
                    if non_matching:
                        raise VTONInferenceError(
                            f"Unexpected device/dtype tensors on MPS load: {non_matching[:5]}"
                        )
                    torch.mps.synchronize()
                else:
                    model = TryOnModel()
                    state_dict = load_file(weights_path, device="cpu")
                    model.load_state_dict(state_dict, strict=True)
                    del state_dict
                    state_dict = None
                    model.pe_embedder.forward = make_cpu_pe_forward(model)
                    model = model.to(device=device, dtype=target_dtype).eval()
            except Exception as exc:
                del model, state_dict
                _flush_device_cache(device)
                if isinstance(exc, (VTONAdapterError, HumanParserCheckpointMissingError)):
                    raise
                raise VTONInferenceError(
                    f"Failed to initialize FASHN VTON on {device}: {exc}"
                ) from exc

            load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            alloc_mb, driver_mb = _get_mps_memory_mb()
            self.tryon_model = model
            self._loaded = True
            self._loaded_info = {
                "model_load_time_ms": load_ms,
                "device_resolved": str(device),
                "dtype_resolved": str(target_dtype),
                "load_peak_rss_mb": _get_peak_rss_mb(),
                "load_mps_allocated_mb": alloc_mb,
                "load_mps_driver_mb": driver_mb,
            }
            return dict(self._loaded_info)

    def unload(self) -> None:
        """Release TryOnModel weights and flush MPS allocator caches."""
        with self._lock:
            target_dev = self.config.device
            if self.tryon_model is not None:
                try:
                    self.tryon_model.to("cpu")
                except Exception:
                    pass
                self.tryon_model = None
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
        garment_photo_type: str = "auto",
    ) -> dict[str, Any]:
        """Build VTONGenerationRequest for FASHN v1.5 (does not require CatVTON mask)."""
        if not person_artifact.normalized_image_ref:
            raise ValueError(
                "PreprocessingArtifact.normalized_image_ref is required before FASHN inference."
            )

        photo_type = (garment_photo_type or "auto").strip().lower()
        if photo_type not in VALID_GARMENT_PHOTO_TYPES:
            raise ValueError(
                f"Unsupported garment_photo_type '{photo_type}'. Allowed: {VALID_GARMENT_PHOTO_TYPES}"
            )

        width, height = target_canvas
        return {
            "request": VTONGenerationRequest(
                person_image_ref=person_artifact.normalized_image_ref,
                person_mask_ref=person_artifact.human_parse_mask_ref,
                garment_image_ref=garment_image_ref,
                tryon_region=tryon_region,
                garment_category=garment_category,
                garment_photo_type=photo_type,
                width=width,
                height=height,
                num_inference_steps=20,
                guidance_scale=1.5,
                repaint=self.config.enable_identity_compositing,
            ),
            "garment_mask_ref": garment_mask_ref,
        }

    def generate(
        self,
        request: VTONGenerationRequest,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> VTONGenerationResult:
        """Execute official 20-step FASHN v1.5 inference + Experiment B identity compositing."""
        if request.width % 8 != 0 or request.height % 8 != 0:
            raise ValueError(
                f"Canvas size ({request.width}x{request.height}) must be divisible by 8."
            )

        with self._lock:
            device = self._validate_target_device()
            weights_dir, hp_dir = self._inspect_checkpoints()

            t_start = time.perf_counter()
            resolved_seed = (
                int(request.seed)
                if request.seed is not None
                else int(secrets.randbelow(2_147_483_647))
            )
            num_timesteps = max(1, int(request.num_inference_steps or 20))
            guidance_scale = float(
                request.guidance_scale if request.guidance_scale is not None else 1.5
            )
            time_shift_mu = float(self.config.time_shift_mu)
            skip_last = max(0, int(self.config.skip_cfg_last_n_steps))
            fashn_category = _resolve_fashn_category(
                request.tryon_region, request.garment_category
            )
            requested_photo_type = (request.garment_photo_type or "auto").strip().lower()
            if requested_photo_type not in VALID_GARMENT_PHOTO_TYPES:
                raise VTONInferenceError(
                    f"Unsupported garment_photo_type '{requested_photo_type}'."
                )

            # ------------------------------------------------------------------
            # Stage 1-3: CPU Preprocessing (DWPose + FashnHumanParser, 0 MB MPS)
            # ------------------------------------------------------------------
            t_pre0 = time.perf_counter()
            pose_model = None
            hp_model = None
            try:
                with Image.open(request.person_image_ref) as p_im:
                    person_raw = _composite_rgba_onto_white(p_im)
                with Image.open(request.garment_image_ref) as g_im:
                    garment_raw = _composite_rgba_onto_white(g_im)

                pre_resize = AspectPreserveResize(
                    target_size=(864, 864), mode="fit", backend="pil"
                )
                resize_pad_fn = ResizePad((576, 864), backend="opencv")

                person_pre = pre_resize(person_raw, allow_upsampling=False)
                garment_pre = pre_resize(garment_raw, allow_upsampling=False)
                person_np = np.array(person_pre, dtype=np.uint8)
                garment_np = np.array(garment_pre, dtype=np.uint8)

                # Determine garment_photo_type cleanly before running heavy garment pose
                hp_model = FashnHumanParser(model_id=str(hp_dir), device="cpu")
                person_seg = hp_model.predict(person_np)

                garment_seg: np.ndarray | None = None
                if requested_photo_type == "auto":
                    garment_seg = hp_model.predict(garment_np)
                    resolved_photo_type = classify_garment_photo_type_from_seg(
                        garment_seg, fashn_category=fashn_category
                    )
                else:
                    resolved_photo_type = requested_photo_type
                    if resolved_photo_type == "model":
                        garment_seg = hp_model.predict(garment_np)

                hp_model.close()
                hp_model = None

                pose_model = DWposeDetector(
                    checkpoints_dir=str(weights_dir / "dwpose"),
                    device="cpu",
                )
                person_pose = pose_model(person_np[..., ::-1])
                garment_pose = (
                    get_dummy_dw_keypoints()
                    if resolved_photo_type == "flat-lay"
                    else pose_model(garment_np[..., ::-1])
                )
                person_pose_img = draw_pose(
                    person_pose, person_np.shape[0], person_np.shape[1], grayscale=True
                )
                garment_pose_img = draw_pose(
                    garment_pose, garment_np.shape[0], garment_np.shape[1], grayscale=True
                )
                del pose_model
                pose_model = None
                gc.collect()

                body_coverage = CATEGORY_TO_BODY_COVERAGE[fashn_category]
                labels_to_segment = BODY_COVERAGE_TO_FASHN_LABELS[body_coverage]
                labels_to_segment_indices = [
                    FASHN_LABELS_TO_IDS[lbl] for lbl in labels_to_segment
                ]

                ca_image = create_clothing_agnostic_image(
                    img_np=person_np.copy(),
                    seg_pred=person_seg.copy(),
                    labels_to_segment_indices=labels_to_segment_indices.copy(),
                    body_coverage=body_coverage,
                    disable_masking=self.config.segmentation_free,
                )
                garment_processed = create_garment_image(
                    img_np=garment_np.copy(),
                    seg_pred=(
                        garment_seg
                        if garment_seg is not None
                        else np.zeros(garment_np.shape[:2], dtype=np.uint8)
                    ),
                    labels_to_segment_indices=labels_to_segment_indices.copy(),
                    disable_masking=(resolved_photo_type == "flat-lay"),
                )

                person_ref_padded = resize_pad_fn(person_np, mem_padding=True)
                person_aligned_unpadded_pil = Image.fromarray(
                    resize_pad_fn.unpad(person_ref_padded)
                )
                ca_padded = resize_pad_fn(ca_image)
                garment_padded = resize_pad_fn(garment_processed)
                person_pose_padded = resize_pad_fn(
                    person_pose_img, interpolation=cv2.INTER_NEAREST_EXACT
                )
                garment_pose_padded = resize_pad_fn(
                    garment_pose_img, interpolation=cv2.INTER_NEAREST_EXACT
                )
            except Exception as exc:
                if hp_model is not None:
                    hp_model.close()
                pose_model = None
                gc.collect()
                if isinstance(exc, (VTONAdapterError, HumanParserCheckpointMissingError)):
                    raise
                raise VTONInferenceError(
                    f"FASHN CPU preprocessing failed: {exc}"
                ) from exc

            preproc_ms = round((time.perf_counter() - t_pre0) * 1000.0, 2)

            # ------------------------------------------------------------------
            # Stage 4: Load / Reuse TryOnModel
            # ------------------------------------------------------------------
            was_loaded = self.is_loaded()
            load_info = dict(self._loaded_info) if was_loaded else self.load()
            load_time_ms = (
                0.0 if was_loaded else float(load_info.get("model_load_time_ms", 0.0))
            )
            model = self.tryon_model
            assert model is not None
            target_dtype = _resolve_target_dtype(device, self.config.dtype)

            def _to_device_tensor(arr: np.ndarray) -> torch.Tensor:
                t = numpy_to_torch(arr)
                if t.ndim == 2:
                    t = t.unsqueeze(0)
                t = t.unsqueeze(0)
                t = normalize_uint8_to_neg1_1(t)
                return t.to(device=device, dtype=target_dtype)

            ca_t = None
            garm_t = None
            ppose_t = None
            gpose_t = None
            cat_t = None
            images = None

            peak_mps_alloc = 0.0
            peak_mps_driver = 0.0
            peak_rss_mb = _get_peak_rss_mb()

            def _track_peaks() -> None:
                nonlocal peak_mps_alloc, peak_mps_driver, peak_rss_mb
                alloc, drv = _get_mps_memory_mb()
                if alloc is not None:
                    peak_mps_alloc = max(peak_mps_alloc, alloc)
                if drv is not None:
                    peak_mps_driver = max(peak_mps_driver, drv)
                peak_rss_mb = max(peak_rss_mb, _get_peak_rss_mb())

            rec_max_bytes = (
                torch.mps.recommended_max_memory()
                if device.type == "mps" and hasattr(torch.mps, "recommended_max_memory")
                else int(5.33 * 1024**3)
            )
            empty_cache_limit = int(rec_max_bytes * self.config.max_mps_empty_cache_fraction)
            abort_limit = int(rec_max_bytes * self.config.max_mps_abort_fraction)

            # ------------------------------------------------------------------
            # Stage 5: Sequential CFG Euler Sampling
            # ------------------------------------------------------------------
            t_samp0 = time.perf_counter()
            hit_fatal_device_error = False
            try:
                ca_t = _to_device_tensor(ca_padded)
                garm_t = _to_device_tensor(garment_padded)
                ppose_t = _to_device_tensor(person_pose_padded)
                gpose_t = _to_device_tensor(garment_pose_padded)
                cat_t = torch.tensor(
                    [{"tops": 1, "bottoms": 2, "one-pieces": 3}[fashn_category]],
                    dtype=torch.long,
                    device=device,
                )

                noise_gen = torch.Generator(device="cpu").manual_seed(resolved_seed)
                c, h, w = model.channels_in, *model.input_shape
                images = torch.randn(
                    (1, c, h, w), generator=noise_gen, device="cpu", dtype=torch.float32
                ).to(device=device, dtype=target_dtype)

                timesteps = get_rf_schedule(num_steps=num_timesteps, mu=time_shift_mu)
                t_vecs = [
                    torch.full((1,), t_curr, dtype=target_dtype, device=device)
                    for t_curr in timesteps[:-1]
                ]
                cond_mask = torch.ones((1,), dtype=torch.bool, device=device)
                uncond_mask = torch.zeros((1,), dtype=torch.bool, device=device)

                with torch.inference_mode():
                    for step_idx, (t_curr, t_prev) in enumerate(
                        zip(timesteps[:-1], timesteps[1:])
                    ):
                        dt = t_prev - t_curr
                        t_vec = t_vecs[step_idx]

                        v_c = model(
                            images,
                            t_vec,
                            ca_images=ca_t,
                            garment_images=garm_t,
                            person_poses=ppose_t,
                            garment_poses=gpose_t,
                            mask=cond_mask,
                            garment_categories=cat_t,
                        )["x"]

                        skip_cfg = skip_last > 0 and step_idx >= num_timesteps - skip_last
                        if skip_cfg or guidance_scale == 1.0:
                            v_guided = v_c
                        else:
                            v_u = model(
                                images,
                                t_vec,
                                ca_images=ca_t,
                                garment_images=garm_t,
                                person_poses=ppose_t,
                                garment_poses=gpose_t,
                                mask=uncond_mask,
                                garment_categories=cat_t,
                            )["x"]
                            v_guided = v_u + guidance_scale * (v_c - v_u)
                            del v_u

                        images = images + dt * v_guided
                        del v_c, v_guided
                        if device.type == "mps":
                            torch.mps.synchronize()
                            drv_bytes = torch.mps.driver_allocated_memory()
                            if drv_bytes > empty_cache_limit:
                                torch.mps.empty_cache()
                                torch.mps.synchronize()
                                drv_bytes = torch.mps.driver_allocated_memory()
                            if drv_bytes > abort_limit:
                                hit_fatal_device_error = True
                                raise VTONInferenceError(
                                    f"MPS driver memory {drv_bytes / (1024**2):.1f} MB exceeded "
                                    f"safety limit {abort_limit / (1024**2):.1f} MB at step {step_idx + 1}."
                                )

                        # Verified on MPS bfloat16/float16: torch.isfinite matches CPU for finite/NaN/Inf
                        if not bool(torch.isfinite(images).all().item()):
                            hit_fatal_device_error = True
                            raise VTONInferenceError(
                                f"FASHN VTON generated non-finite samples at step {step_idx + 1}."
                            )
                        _track_peaks()

                        if progress_callback is not None:
                            progress_callback(step_idx + 1, num_timesteps)

                    out_img_t = images.to(dtype=torch.float32).clamp(-1.0, 1.0)[0].cpu()

                sampling_ms = round((time.perf_counter() - t_samp0) * 1000.0, 2)

                out_np_float = out_img_t.permute(1, 2, 0).numpy()
                if float(out_np_float.std()) < 0.01:
                    raise VTONInferenceError(
                        "FASHN VTON produced a near-constant degenerate output frame."
                    )

                padded_pil = tensor_to_pil(out_img_t, unnormalize=True)
                unpadded_pil = resize_pad_fn.unpad(padded_pil)
            except Exception as exc:
                hit_fatal_device_error = True
                if isinstance(exc, VTONAdapterError):
                    raise
                raise VTONInferenceError(
                    f"FASHN VTON inference failed on {device}: {exc}"
                ) from exc
            finally:
                del ca_t, garm_t, ppose_t, gpose_t, cat_t, images
                _flush_device_cache(device)
                if hit_fatal_device_error:
                    # Recover cleanly from aborted/OOM jobs by evicting resident model
                    self.unload()

            # ------------------------------------------------------------------
            # Stage 6-7: Experiment B Identity Compositing + Dimension/Integrity Check
            # ------------------------------------------------------------------
            identity_meta: dict[str, Any] = {"applied": False}
            final_pil = unpadded_pil
            if self.config.enable_identity_compositing and request.repaint:
                comp_parser = FashnHumanParser(model_id=str(hp_dir), device="cpu")
                try:
                    target_w, target_h = unpadded_pil.size
                    seg_person_mode = "recomputed"
                    seg_person_for_comp: np.ndarray | None = None
                    if person_seg is not None:
                        if person_seg.shape[:2] == (target_h, target_w):
                            seg_person_for_comp = person_seg
                            seg_person_mode = "exact"
                        else:
                            seg_person_for_comp = cv2.resize(
                                person_seg,
                                (target_w, target_h),
                                interpolation=cv2.INTER_NEAREST,
                            )
                            seg_person_mode = "nearest_resized"
                    final_pil, identity_meta = apply_identity_preservation(
                        person_aligned_unpadded_pil,
                        unpadded_pil,
                        parser=comp_parser,
                        tryon_region=request.tryon_region,
                        seg_person=seg_person_for_comp,
                    )
                    identity_meta["seg_person_reuse"] = seg_person_mode
                finally:
                    comp_parser.close()

            # Reconcile downscaled preview preset (e.g. 384x512) cleanly while preserving aspect ratio
            if request.width > 0 and request.height > 0:
                req_ratio = request.width / float(request.height)
                out_w, out_h = final_pil.size
                out_ratio = out_w / float(out_h)
                if (
                    abs(req_ratio - out_ratio) <= 0.03
                    and (out_w, out_h) != (request.width, request.height)
                    and request.width <= 576
                ):
                    final_pil = final_pil.resize(
                        (request.width, request.height), Image.Resampling.LANCZOS
                    )

            out_w, out_h = final_pil.size
            out_arr = np.array(final_pil, dtype=np.uint8)
            if out_w < 64 or out_h < 64 or float(out_arr.std()) < 1.0:
                raise VTONInferenceError(
                    f"Output image integrity check failed ({out_w}x{out_h}, std={float(out_arr.std()):.2f})."
                )

            out_buf = BytesIO()
            final_pil.save(out_buf, format="PNG", optimize=True)
            out_bytes = out_buf.getvalue()

            if request.output_image_ref:
                out_path = Path(request.output_image_ref)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(out_bytes)

            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            return VTONGenerationResult(
                output_image_bytes=out_bytes,
                width=out_w,
                height=out_h,
                mime_type="image/png",
                model_name=self.model_name,
                device=str(device),
                inference_time_ms=total_ms,
                model_load_time_ms=load_time_ms,
                peak_memory_mb=peak_rss_mb,
                mps_allocated_mb=peak_mps_alloc if device.type == "mps" else None,
                metadata={
                    "tryon_region": request.tryon_region,
                    "fashn_category": fashn_category,
                    "garment_category": request.garment_category,
                    "garment_photo_type": resolved_photo_type,
                    "garment_photo_type_requested": requested_photo_type,
                    "num_inference_steps": num_timesteps,
                    "guidance_scale": guidance_scale,
                    "time_shift_mu": time_shift_mu,
                    "skip_cfg_last_n_steps": skip_last,
                    "segmentation_free": self.config.segmentation_free,
                    "sequential_cfg": self.config.sequential_cfg,
                    "seed": resolved_seed,
                    "dtype": str(target_dtype),
                    "preproc_ms": preproc_ms,
                    "sampling_ms": sampling_ms,
                    "identity_compositing": identity_meta,
                    "mps_driver_peak_mb": peak_mps_driver if device.type == "mps" else None,
                    "mps_allocated_peak_mb": peak_mps_alloc if device.type == "mps" else None,
                    "model_load_time_ms": load_time_ms,
                    "model_reused": was_loaded,
                    "load_mps_driver_mb": load_info.get("load_mps_driver_mb"),
                },
            )
