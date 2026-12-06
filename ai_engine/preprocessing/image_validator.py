"""Modular image quality validation and MediaPipe AI body analysis.

Combines:
1. Deterministic image & quality checks (format, size, resolution, aspect ratio,
   OpenCV Laplacian blur detection, and HSV brightness analysis).
2. CPU-based MediaPipe Pose Landmarker analysis (extracting the 12 core upper/lower
   body landmarks, landmark & full-body visibility, bounding geometry, full-body
   vs partial-body classification, and garment-only rejection).
"""

from dataclasses import dataclass
from io import BytesIO
import threading
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from ai_engine.preprocessing.pose_estimator import (
    DEFAULT_MODEL_PATH,
    MediaPipePoseEstimator,
    PoseEstimationConfig,
)

PHOTO_CATEGORIES = ("full_body_front", "side_angled", "upper_body")
VALID_AVATAR_CATEGORY = "avatar"

FORMAT_TO_MIME_AND_EXT = {
    "JPEG": ("image/jpeg", "jpg"),
    "PNG": ("image/png", "png"),
    "WEBP": ("image/webp", "webp"),
}

_ESTIMATOR_LOCK = threading.Lock()
_ESTIMATOR_CACHE: dict[str, MediaPipePoseEstimator] = {}


def _get_default_pose_estimator(model_path: str | None) -> MediaPipePoseEstimator:
    resolved = model_path or DEFAULT_MODEL_PATH
    with _ESTIMATOR_LOCK:
        estimator = _ESTIMATOR_CACHE.get(resolved)
        if estimator is None:
            estimator = MediaPipePoseEstimator(
                PoseEstimationConfig(model_path=resolved)
            )
            _ESTIMATOR_CACHE[resolved] = estimator
        return estimator


class ImageValidationError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 400,
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details or {}


@dataclass(frozen=True, slots=True)
class ImageValidationConfig:
    min_width: int = 768
    min_height: int = 1024
    max_file_bytes: int = 10 * 1024 * 1024
    allowed_extensions: tuple[str, ...] = ("jpg", "jpeg", "png", "webp")
    min_hard_dimension: int = 200
    max_hard_dimension: int = 10000
    min_sharpness_variance: float = 55.0
    min_brightness: float = 55.0
    max_brightness: float = 228.0
    pose_model_path: str | None = None
    require_human_pose: bool = True


def _check_extension(filename: str | None, allowed_extensions: tuple[str, ...]) -> str:
    if not filename or "." not in filename:
        raise ImageValidationError(
            code="unsupported_file_type",
            message="Uploaded file must include a valid image extension (.jpg, .jpeg, .png, .webp).",
            status_code=400,
        )
    ext = filename.rsplit(".", 1)[-1].strip().lower()
    if ext not in allowed_extensions:
        raise ImageValidationError(
            code="unsupported_file_type",
            message=f"Unsupported file extension '.{ext}'. Allowed formats: JPEG, PNG, and WebP.",
            status_code=400,
        )
    return ext


def _decode_and_normalize_image(
    file_bytes: bytes,
    config: ImageValidationConfig,
) -> tuple[bytes, str, str, int, int]:
    """Verify actual image content via Pillow, apply EXIF orientation, and strip metadata."""
    if not file_bytes:
        raise ImageValidationError(
            code="empty_file",
            message="Uploaded file is empty.",
            status_code=400,
        )

    if len(file_bytes) > config.max_file_bytes:
        max_mb = round(config.max_file_bytes / (1024 * 1024), 1)
        raise ImageValidationError(
            code="file_too_large",
            message=f"Image exceeds the maximum allowed size of {max_mb} MB.",
            status_code=413,
        )

    try:
        with Image.open(BytesIO(file_bytes)) as probe:
            img_format = (probe.format or "").upper()
            probe.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError(
            code="invalid_image_content",
            message="The uploaded file is not a valid or readable image.",
            status_code=400,
        ) from exc

    if img_format not in FORMAT_TO_MIME_AND_EXT:
        raise ImageValidationError(
            code="unsupported_image_format",
            message="Only JPEG, PNG, and WebP image contents are supported.",
            status_code=400,
        )

    mime_type, canonical_ext = FORMAT_TO_MIME_AND_EXT[img_format]

    try:
        with Image.open(BytesIO(file_bytes)) as src:
            normalized = ImageOps.exif_transpose(src)
            width, height = normalized.size

            if (
                width < config.min_hard_dimension
                or height < config.min_hard_dimension
            ):
                raise ImageValidationError(
                    code="image_too_small",
                    message=(
                        f"Image dimensions ({width}x{height}) are too small to process. "
                        f"Minimum upload size is {config.min_hard_dimension}x{config.min_hard_dimension}px."
                    ),
                    status_code=400,
                )

            if (
                width > config.max_hard_dimension
                or height > config.max_hard_dimension
            ):
                raise ImageValidationError(
                    code="image_too_large",
                    message=(
                        f"Image dimensions ({width}x{height}) exceed the maximum supported "
                        f"{config.max_hard_dimension}x{config.max_hard_dimension}px limit."
                    ),
                    status_code=400,
                )

            out_buffer = BytesIO()
            if img_format == "JPEG":
                if normalized.mode != "RGB":
                    normalized = normalized.convert("RGB")
                normalized.save(out_buffer, format="JPEG", quality=92, optimize=True)
            elif img_format == "PNG":
                if normalized.mode not in ("RGB", "RGBA"):
                    normalized = normalized.convert("RGBA")
                normalized.save(out_buffer, format="PNG", optimize=True)
            else:
                if normalized.mode not in ("RGB", "RGBA"):
                    normalized = normalized.convert("RGB")
                normalized.save(out_buffer, format="WEBP", quality=90)

            clean_bytes = out_buffer.getvalue()
            return clean_bytes, mime_type, canonical_ext, width, height
    except ImageValidationError:
        raise
    except (OSError, ValueError) as exc:
        raise ImageValidationError(
            code="unreadable_image",
            message="Could not decode the uploaded image cleanly.",
            status_code=400,
        ) from exc


def _resize_max_side(image: np.ndarray, max_side: int) -> np.ndarray:
    height, width = image.shape[:2]
    largest = max(width, height)
    if largest <= max_side:
        return image
    scale = max_side / float(largest)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _analyze_blur_and_brightness(
    cv_image: np.ndarray,
    config: ImageValidationConfig,
) -> tuple[dict[str, Any], list[str]]:
    feedback: list[str] = []
    scaled = _resize_max_side(cv_image, 1024)
    gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)
    sharpness_score = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)
    is_blurry = sharpness_score < config.min_sharpness_variance

    if is_blurry:
        feedback.append(
            "Photo appears slightly soft or blurry. Hold the camera steady in good lighting and tap to focus before capturing."
        )

    hsv = cv2.cvtColor(scaled, cv2.COLOR_BGR2HSV)
    v_channel = hsv[:, :, 2]
    mean_brightness = round(float(np.mean(v_channel)), 2)
    dark_pixel_ratio = round(float(np.mean(v_channel < 40)), 3)
    bright_pixel_ratio = round(float(np.mean(v_channel > 245)), 3)

    is_too_dark = mean_brightness < config.min_brightness or dark_pixel_ratio > 0.65
    is_overexposed = mean_brightness > config.max_brightness or bright_pixel_ratio > 0.65

    if is_too_dark:
        feedback.append(
            "Lighting looks too dark. Capture your photo facing natural daylight or a brightly lit wall so garment details stay visible."
        )
    elif is_overexposed:
        feedback.append(
            "Lighting appears overly bright or washed out. Step away from strong backlighting for clearer body and clothing contrast."
        )

    metrics = {
        "sharpness_variance": sharpness_score,
        "blur_threshold": config.min_sharpness_variance,
        "is_blurry": is_blurry,
        "mean_brightness": mean_brightness,
        "dark_pixel_ratio": dark_pixel_ratio,
        "is_too_dark": is_too_dark,
        "is_overexposed": is_overexposed,
    }
    return metrics, feedback


def _analyze_body_with_mediapipe(
    cv_image: np.ndarray,
    category: str,
    config: ImageValidationConfig,
    pose_estimator: MediaPipePoseEstimator | None = None,
) -> tuple[dict[str, Any], list[str], bool]:
    """Run MediaPipe CPU pose estimation, reject non-human uploads, and assess framing."""
    estimator = pose_estimator or _get_default_pose_estimator(config.pose_model_path)
    rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
    pose_result = estimator.estimate_pose_from_rgb(rgb_image, category=category)

    if config.require_human_pose and not pose_result["person_detected"]:
        raise ImageValidationError(
            code="unsuitable_for_body_analysis",
            message=(
                "No human body or pose landmarks detected. Garment-only or non-person "
                "images cannot be uploaded as personal profile try-on photos."
            ),
            status_code=400,
            details={"pose_analysis": pose_result},
        )

    feedback: list[str] = []
    has_pose_warning = False
    framing = pose_result["framing_classification"]
    visibility = pose_result["landmark_visibility"]
    bounding = pose_result["bounding_geometry"]

    if category == "full_body_front":
        if framing == "upper_body":
            has_pose_warning = True
            feedback.append(
                "Only an upper-body view was detected. For a Full-Body Front photo, step back so your hips, knees, and ankles are clearly visible."
            )
        elif framing != "full_body":
            has_pose_warning = True
            feedback.append(
                "Some full-body landmarks were cropped or occluded. Frame your entire silhouette from head to footwear with arms relaxed at your sides."
            )
        elif bounding and (
            bounding["top_margin"] < 0.02 or bounding["bottom_margin"] < 0.02
        ):
            feedback.append(
                "Subject stands very close to the top or bottom frame edge. Leave a slight margin above your head and below your footwear."
            )
    elif category == "upper_body":
        if not visibility["upper_body_visible"]:
            has_pose_warning = True
            feedback.append(
                "Shoulders, elbows, or wrists were partially unclear. Face the camera cleanly from the waist up."
            )
    elif category == "side_angled":
        if visibility["visible_count"] < 6:
            has_pose_warning = True
            feedback.append(
                "Limited body landmarks detected from this angle. A 30°–45° three-quarter stance preserves landmark visibility better than a strict side profile."
            )

    human_analysis = {
        "analysis_method": "mediapipe_pose_landmarker",
        "deep_learning_pose_ready": True,
        "human_detected": pose_result["person_detected"],
        "full_body_visibility": framing,
        "note": (
            f"MediaPipe Pose Landmarker (CPU) detected {visibility['visible_count']}/"
            f"{visibility['total_required']} body landmarks ({pose_result['inference_time_ms']} ms)."
        ),
        **pose_result,
    }
    return human_analysis, feedback, has_pose_warning


def validate_and_normalize_image(
    file_bytes: bytes,
    filename: str | None,
    category: str,
    config: ImageValidationConfig | None = None,
    pose_estimator: MediaPipePoseEstimator | None = None,
) -> tuple[bytes, dict[str, Any], dict[str, Any]]:
    """Validate format, file size, dimensions, blur, lighting, aspect ratio, and AI pose cues.

    Returns (normalized_bytes, image_metadata, validation_report).
    Garment-only / non-human images uploaded to body photo categories are rejected.
    Soft quality issues produce 'warning' status with improvement tips.
    """
    cfg = config or ImageValidationConfig()
    _check_extension(filename, cfg.allowed_extensions)

    clean_bytes, mime_type, canonical_ext, width, height = _decode_and_normalize_image(
        file_bytes, cfg
    )

    np_arr = np.frombuffer(clean_bytes, dtype=np.uint8)
    cv_image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if cv_image is None or cv_image.size == 0:
        raise ImageValidationError(
            code="unreadable_image",
            message="OpenCV could not read the normalized image.",
            status_code=400,
        )

    feedback: list[str] = []

    # Resolution & aspect-ratio checks
    meets_min_resolution = width >= cfg.min_width and height >= cfg.min_height
    if not meets_min_resolution:
        feedback.append(
            f"Resolution is {width}x{height}px. For sharper AI virtual try-on results, "
            f"we recommend at least {cfg.min_width}x{cfg.min_height}px."
        )

    aspect_ratio = round(float(width) / float(height), 3)
    is_portrait = height > width
    is_tryon_aspect_ratio = 0.45 <= aspect_ratio <= 0.90

    if not is_portrait:
        feedback.append(
            "Image is landscape or square. Portrait framing (vertical 3:4 orientation) works best for virtual try-on."
        )
    elif not is_tryon_aspect_ratio:
        feedback.append(
            "Aspect ratio is narrower or wider than standard 3:4 portrait framing; try framing with a balanced margin around your outfit."
        )

    quality_metrics, quality_feedback = _analyze_blur_and_brightness(cv_image, cfg)
    feedback.extend(quality_feedback)

    has_pose_warning = False
    if category == VALID_AVATAR_CATEGORY:
        human_analysis: dict[str, Any] = {
            "analysis_method": "skipped_for_avatar",
            "deep_learning_pose_ready": False,
            "note": "Avatar uploads only require format, readability, and basic quality checks.",
        }
        pose_metadata: dict[str, Any] | None = None
    else:
        human_analysis, pose_feedback, has_pose_warning = _analyze_body_with_mediapipe(
            cv_image=cv_image,
            category=category,
            config=cfg,
            pose_estimator=pose_estimator,
        )
        feedback.extend(pose_feedback)
        pose_metadata = {
            "model": human_analysis["model"],
            "device": human_analysis["device"],
            "framing_classification": human_analysis["framing_classification"],
            "full_body_visible": human_analysis["landmark_visibility"][
                "full_body_visible"
            ],
            "visible_landmarks": human_analysis["landmark_visibility"][
                "visible_count"
            ],
            "full_body_visibility_score": human_analysis["landmark_visibility"][
                "full_body_visibility_score"
            ],
            "bounding_geometry": human_analysis["bounding_geometry"],
            "landmarks": human_analysis["landmarks"],
        }

    has_quality_warning = (
        not meets_min_resolution
        or not is_portrait
        or not is_tryon_aspect_ratio
        or quality_metrics["is_blurry"]
        or quality_metrics["is_too_dark"]
        or quality_metrics["is_overexposed"]
        or has_pose_warning
    )

    validation_status = "warning" if has_quality_warning else "passed"

    if not feedback:
        summary = "Image meets all resolution, lighting, sharpness, and AI pose framing recommendations for virtual try-on."
    elif validation_status == "passed":
        summary = "Image passed core quality and pose checks with minor advisory notes."
    else:
        summary = "Photo saved, but improving the flagged items below will produce more realistic virtual try-on results."

    validation_report = {
        "status": validation_status,
        "suitable_for_tryon": validation_status == "passed",
        "summary": summary,
        "feedback": feedback,
        "basic_checks": {
            "readable": True,
            "format_valid": True,
            "mime_type": mime_type,
            "file_size_bytes": len(clean_bytes),
            "width": width,
            "height": height,
            "recommended_min_width": cfg.min_width,
            "recommended_min_height": cfg.min_height,
            "meets_min_resolution": meets_min_resolution,
            "aspect_ratio": aspect_ratio,
            "is_portrait": is_portrait,
            "is_tryon_aspect_ratio": is_tryon_aspect_ratio,
            **quality_metrics,
        },
        "human_body_analysis": human_analysis,
    }

    image_metadata = {
        "width": width,
        "height": height,
        "file_size_bytes": len(clean_bytes),
        "mime_type": mime_type,
        "extension": canonical_ext,
        "preprocessing_metadata": {
            "target_canvas": {"width": cfg.min_width, "height": cfg.min_height},
            "normalized_aspect_ratio": aspect_ratio,
            "compatible_models": ["idm_vton", "catvton"],
            "pose_estimation_pending": category == VALID_AVATAR_CATEGORY,
            "pose_analysis": pose_metadata,
            "human_parsing_pending": True,
            "garment_segmentation_pending": False,
        },
    }

    return clean_bytes, image_metadata, validation_report
