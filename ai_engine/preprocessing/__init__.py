"""Wearify AI preprocessing contracts and lazy package exports.

Submodules are loaded lazily via ``__getattr__`` so importing lightweight
components such as ``ai_engine.preprocessing.garment_processor`` does not
eagerly pull MediaPipe or Matplotlib into memory.
"""

from importlib import import_module

from ai_engine.preprocessing.contracts import (
    GarmentSegmentationHook,
    HumanParsingHook,
    PoseEstimationHook,
    PreprocessingArtifact,
    VTONGenerationRequest,
    VTONGenerationResult,
    VTONModelAdapter,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "GARMENT_CATEGORIES": (
        "ai_engine.preprocessing.garment_processor",
        "GARMENT_CATEGORIES",
    ),
    "GarmentProcessingError": (
        "ai_engine.preprocessing.garment_processor",
        "GarmentProcessingError",
    ),
    "GarmentProcessor": (
        "ai_engine.preprocessing.garment_processor",
        "GarmentProcessor",
    ),
    "GarmentValidationConfig": (
        "ai_engine.preprocessing.garment_processor",
        "GarmentValidationConfig",
    ),
    "normalize_garment_category": (
        "ai_engine.preprocessing.garment_processor",
        "normalize_garment_category",
    ),
    "validate_and_normalize_garment_bytes": (
        "ai_engine.preprocessing.garment_processor",
        "validate_and_normalize_garment_bytes",
    ),
    "PHOTO_CATEGORIES": (
        "ai_engine.preprocessing.image_validator",
        "PHOTO_CATEGORIES",
    ),
    "ImageValidationConfig": (
        "ai_engine.preprocessing.image_validator",
        "ImageValidationConfig",
    ),
    "ImageValidationError": (
        "ai_engine.preprocessing.image_validator",
        "ImageValidationError",
    ),
    "validate_and_normalize_image": (
        "ai_engine.preprocessing.image_validator",
        "validate_and_normalize_image",
    ),
    "DEFAULT_MODEL_PATH": (
        "ai_engine.preprocessing.pose_estimator",
        "DEFAULT_MODEL_PATH",
    ),
    "REQUIRED_POSE_LANDMARKS": (
        "ai_engine.preprocessing.pose_estimator",
        "REQUIRED_POSE_LANDMARKS",
    ),
    "MediaPipePoseEstimator": (
        "ai_engine.preprocessing.pose_estimator",
        "MediaPipePoseEstimator",
    ),
    "PoseEstimationConfig": (
        "ai_engine.preprocessing.pose_estimator",
        "PoseEstimationConfig",
    ),
    "PoseEstimatorError": (
        "ai_engine.preprocessing.pose_estimator",
        "PoseEstimatorError",
    ),
    "MediaPipeAgnosticMaskGenerator": (
        "ai_engine.preprocessing.person_masker",
        "MediaPipeAgnosticMaskGenerator",
    ),
    "PersonMaskerConfig": (
        "ai_engine.preprocessing.person_masker",
        "PersonMaskerConfig",
    ),
    "PersonMaskerError": (
        "ai_engine.preprocessing.person_masker",
        "PersonMaskerError",
    ),
    "FASHN_ID_TO_LABEL": (
        "ai_engine.preprocessing.human_parser",
        "FASHN_ID_TO_LABEL",
    ),
    "HumanParserCheckpointMissingError": (
        "ai_engine.preprocessing.human_parser",
        "HumanParserCheckpointMissingError",
    ),
    "HumanParserConfig": (
        "ai_engine.preprocessing.human_parser",
        "HumanParserConfig",
    ),
    "HumanParserError": (
        "ai_engine.preprocessing.human_parser",
        "HumanParserError",
    ),
    "SegFormerHumanParser": (
        "ai_engine.preprocessing.human_parser",
        "SegFormerHumanParser",
    ),
    "compose_vton_agnostic_mask": (
        "ai_engine.preprocessing.human_parser",
        "compose_vton_agnostic_mask",
    ),
}

__all__ = [
    "GarmentSegmentationHook",
    "HumanParsingHook",
    "PoseEstimationHook",
    "PreprocessingArtifact",
    "VTONGenerationRequest",
    "VTONGenerationResult",
    "VTONModelAdapter",
    *_LAZY_EXPORTS.keys(),
]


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
