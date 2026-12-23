"""Modular preprocessing and VTON inference interfaces.

These contracts decouple image ingestion, quality validation, and experimental
masking from downstream deep-learning components (pose estimation, human parsing,
garment segmentation, local CatVTON MPS inference, and future hosted VTON providers).
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, runtime_checkable


@dataclass(slots=True)
class PreprocessingArtifact:
    """Container passed between preprocessing stages and VTON pipelines."""

    photo_id: str
    category: str
    width: int
    height: int
    normalized_image_ref: str
    target_canvas: tuple[int, int] = (768, 1024)
    pose_keypoints_ref: str | None = None
    human_parse_mask_ref: str | None = None
    garment_mask_ref: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class VTONGenerationRequest:
    """Normalized request contract consumed by any VTONModelAdapter implementation."""

    person_image_ref: str
    person_mask_ref: str | None
    garment_image_ref: str
    tryon_region: str
    garment_category: str = ""
    garment_photo_type: str = "auto"
    width: int = 576
    height: int = 768
    num_inference_steps: int = 30
    guidance_scale: float = 3.5
    seed: int | None = None
    eta: float = 1.0
    repaint: bool = True
    output_image_ref: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class VTONGenerationResult:
    """Structured output returned by VTONModelAdapter.generate()."""

    output_image_bytes: bytes
    width: int
    height: int
    mime_type: str
    model_name: str
    device: str
    inference_time_ms: float
    model_load_time_ms: float
    peak_memory_mb: float | None = None
    mps_allocated_mb: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class PoseEstimationHook(Protocol):
    """Contract for pose estimation (e.g., MediaPipe / DWPose / OpenPose)."""

    def estimate_pose(self, artifact: PreprocessingArtifact) -> dict[str, Any]:
        ...


@runtime_checkable
class HumanParsingHook(Protocol):
    """Replaceable contract for human semantic parsing or anatomical try-on masking."""

    def parse_human(self, artifact: PreprocessingArtifact) -> dict[str, Any]:
        ...


@runtime_checkable
class GarmentSegmentationHook(Protocol):
    """Contract for garment isolation and category masking."""

    def segment_garment(self, image_bytes: bytes) -> dict[str, Any]:
        ...


@runtime_checkable
class VTONModelAdapter(Protocol):
    """Swappable contract for local (CatVTON) or hosted VTON inference providers."""

    model_name: str

    def is_loaded(self) -> bool:
        ...

    def load(self) -> dict[str, Any]:
        ...

    def unload(self) -> None:
        ...

    def get_runtime_info(self) -> dict[str, Any]:
        ...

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
        ...

    def generate(
        self,
        request: VTONGenerationRequest,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> VTONGenerationResult:
        ...
