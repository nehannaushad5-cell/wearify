"""Phase 4A/4B virtual try-on checkpoint management and local CatVTON inference."""

from importlib import import_module

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CATVTON_SELECTIVE_MANIFEST": (
        "ai_engine.tryon.checkpoints",
        "CATVTON_SELECTIVE_MANIFEST",
    ),
    "FASHN_VTON_SELECTIVE_MANIFEST": (
        "ai_engine.tryon.checkpoints",
        "FASHN_VTON_SELECTIVE_MANIFEST",
    ),
    "CheckpointArtifactSpec": (
        "ai_engine.tryon.checkpoints",
        "CheckpointArtifactSpec",
    ),
    "CheckpointDownloadError": (
        "ai_engine.tryon.checkpoints",
        "CheckpointDownloadError",
    ),
    "DEFAULT_SAFETY_BUFFER_BYTES": (
        "ai_engine.tryon.checkpoints",
        "DEFAULT_SAFETY_BUFFER_BYTES",
    ),
    "DiskSpaceReport": ("ai_engine.tryon.checkpoints", "DiskSpaceReport"),
    "InsufficientDiskSpaceError": (
        "ai_engine.tryon.checkpoints",
        "InsufficientDiskSpaceError",
    ),
    "MIN_SAFETY_FREE_GIB": ("ai_engine.tryon.checkpoints", "MIN_SAFETY_FREE_GIB"),
    "default_checkpoints_root": (
        "ai_engine.tryon.checkpoints",
        "default_checkpoints_root",
    ),
    "download_selective_checkpoints": (
        "ai_engine.tryon.checkpoints",
        "download_selective_checkpoints",
    ),
    "inspect_local_checkpoints": (
        "ai_engine.tryon.checkpoints",
        "inspect_local_checkpoints",
    ),
    "validate_disk_space": ("ai_engine.tryon.checkpoints", "validate_disk_space"),
    "AttnProcessor2_0": ("ai_engine.tryon.attention", "AttnProcessor2_0"),
    "QueryChunkedSelfAttnProcessor": (
        "ai_engine.tryon.attention",
        "QueryChunkedSelfAttnProcessor",
    ),
    "SkipAttnProcessor": ("ai_engine.tryon.attention", "SkipAttnProcessor"),
    "chunked_scaled_dot_product_attention": (
        "ai_engine.tryon.attention",
        "chunked_scaled_dot_product_attention",
    ),
    "CatVTONConfig": ("ai_engine.tryon.catvton_adapter", "CatVTONConfig"),
    "CatVTONLocalAdapter": ("ai_engine.tryon.catvton_adapter", "CatVTONLocalAdapter"),
    "FashnVTONConfig": ("ai_engine.tryon.fashn_adapter", "FashnVTONConfig"),
    "FashnVTONLocalAdapter": ("ai_engine.tryon.fashn_adapter", "FashnVTONLocalAdapter"),
    "VALID_GARMENT_PHOTO_TYPES": (
        "ai_engine.tryon.fashn_adapter",
        "VALID_GARMENT_PHOTO_TYPES",
    ),
    "detect_garment_photo_type": (
        "ai_engine.tryon.fashn_adapter",
        "detect_garment_photo_type",
    ),
    "VTONAdapterError": ("ai_engine.tryon.catvton_adapter", "VTONAdapterError"),
    "VTONCheckpointMissingError": (
        "ai_engine.tryon.catvton_adapter",
        "VTONCheckpointMissingError",
    ),
    "VTONDeviceError": ("ai_engine.tryon.catvton_adapter", "VTONDeviceError"),
    "VTONInferenceError": ("ai_engine.tryon.catvton_adapter", "VTONInferenceError"),
    "apply_garment_tone_anchor": (
        "ai_engine.tryon.tone_anchor",
        "apply_garment_tone_anchor",
    ),
    "refine_tryon_output_bytes": (
        "ai_engine.tryon.tone_anchor",
        "refine_tryon_output_bytes",
    ),
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        module_path, attr_name = _LAZY_EXPORTS[name]
        module = import_module(module_path)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
