"""Independent garment validation, thumbnailing, and lightweight segmentation.

This module intentionally stays completely decoupled from human pose estimation
(MediaPipePoseEstimator) and heavy diffusion/SAM weights so garment processing
runs quickly within an 8 GB Apple Silicon memory envelope.
"""

from dataclasses import dataclass
from io import BytesIO
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from ai_engine.preprocessing.contracts import GarmentSegmentationHook

GARMENT_CATEGORIES: dict[str, dict[str, str]] = {
    "t_shirts": {"label": "T-Shirts", "tryon_region": "upper_body"},
    "shirts": {"label": "Shirts", "tryon_region": "upper_body"},
    "trousers": {"label": "Trousers", "tryon_region": "lower_body"},
    "jeans": {"label": "Jeans", "tryon_region": "lower_body"},
    "dresses": {"label": "Dresses", "tryon_region": "dresses"},
    "jackets": {"label": "Jackets", "tryon_region": "upper_body"},
}

_CATEGORY_ALIASES: dict[str, str] = {
    "t-shirts": "t_shirts",
    "t_shirts": "t_shirts",
    "tshirts": "t_shirts",
    "t-shirt": "t_shirts",
    "tshirt": "t_shirts",
    "shirts": "shirts",
    "shirt": "shirts",
    "trousers": "trousers",
    "trouser": "trousers",
    "pants": "trousers",
    "jeans": "jeans",
    "jean": "jeans",
    "denim": "jeans",
    "dresses": "dresses",
    "dress": "dresses",
    "jackets": "jackets",
    "jacket": "jackets",
}

FORMAT_TO_MIME_AND_EXT = {
    "JPEG": ("image/jpeg", "jpg"),
    "PNG": ("image/png", "png"),
    "WEBP": ("image/webp", "webp"),
}


class GarmentProcessingError(Exception):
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
class GarmentValidationConfig:
    min_width: int = 512
    min_height: int = 512
    max_file_bytes: int = 10 * 1024 * 1024
    allowed_extensions: tuple[str, ...] = ("jpg", "jpeg", "png", "webp")
    min_hard_dimension: int = 200
    max_hard_dimension: int = 10000
    min_sharpness_variance: float = 45.0
    min_brightness: float = 40.0
    max_brightness: float = 242.0
    thumbnail_max_size: tuple[int, int] = (420, 560)
    segmentation_max_side: int = 512


def normalize_garment_category(raw_category: object) -> tuple[str | None, str | None]:
    if not isinstance(raw_category, str) or not raw_category.strip():
        labels = ", ".join(meta["label"] for meta in GARMENT_CATEGORIES.values())
        return None, f"Garment category is required. Allowed categories: {labels}."

    key = raw_category.strip().lower().replace(" ", "_")
    if key in GARMENT_CATEGORIES:
        return key, None
    alias_key = raw_category.strip().lower().replace(" ", "-")
    if alias_key in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[alias_key], None
    if key in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[key], None

    labels = ", ".join(meta["label"] for meta in GARMENT_CATEGORIES.values())
    return None, f"Invalid garment category '{raw_category}'. Allowed categories: {labels}."


def _check_extension(filename: str | None, allowed_extensions: tuple[str, ...]) -> str:
    if not filename or "." not in filename:
        raise GarmentProcessingError(
            code="unsupported_file_type",
            message="Uploaded garment file must include a valid image extension (.jpg, .jpeg, .png, .webp).",
            status_code=400,
        )
    ext = filename.rsplit(".", 1)[-1].strip().lower()
    if ext not in allowed_extensions:
        raise GarmentProcessingError(
            code="unsupported_file_type",
            message=f"Unsupported file extension '.{ext}'. Allowed formats: JPEG, PNG, and WebP.",
            status_code=400,
        )
    return ext


def validate_and_normalize_garment_bytes(
    file_bytes: bytes,
    filename: str | None,
    category: str,
    config: GarmentValidationConfig | None = None,
) -> tuple[bytes, dict[str, Any], dict[str, Any]]:
    """Verify garment image bytes, dimensions, sharpness, lighting, and aspect ratio."""
    cfg = config or GarmentValidationConfig()
    _check_extension(filename, cfg.allowed_extensions)

    if not file_bytes:
        raise GarmentProcessingError(
            code="empty_file",
            message="Uploaded garment file is empty.",
            status_code=400,
        )

    if len(file_bytes) > cfg.max_file_bytes:
        max_mb = round(cfg.max_file_bytes / (1024 * 1024), 1)
        raise GarmentProcessingError(
            code="file_too_large",
            message=f"Garment image exceeds the maximum allowed size of {max_mb} MB.",
            status_code=413,
        )

    try:
        with Image.open(BytesIO(file_bytes)) as probe:
            img_format = (probe.format or "").upper()
            probe.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise GarmentProcessingError(
            code="invalid_image_content",
            message="The uploaded file is not a valid or readable image.",
            status_code=400,
        ) from exc

    if img_format not in FORMAT_TO_MIME_AND_EXT:
        raise GarmentProcessingError(
            code="unsupported_image_format",
            message="Only JPEG, PNG, and WebP garment images are supported.",
            status_code=400,
        )

    mime_type, canonical_ext = FORMAT_TO_MIME_AND_EXT[img_format]

    try:
        with Image.open(BytesIO(file_bytes)) as src:
            normalized = ImageOps.exif_transpose(src)
            width, height = normalized.size

            if width < cfg.min_hard_dimension or height < cfg.min_hard_dimension:
                raise GarmentProcessingError(
                    code="image_too_small",
                    message=(
                        f"Garment image dimensions ({width}x{height}) are too small. "
                        f"Minimum size is {cfg.min_hard_dimension}x{cfg.min_hard_dimension}px."
                    ),
                    status_code=400,
                )

            if width > cfg.max_hard_dimension or height > cfg.max_hard_dimension:
                raise GarmentProcessingError(
                    code="image_too_large",
                    message=(
                        f"Garment image dimensions ({width}x{height}) exceed the maximum "
                        f"{cfg.max_hard_dimension}x{cfg.max_hard_dimension}px limit."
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
                    normalized = normalized.convert("RGBA")
                normalized.save(out_buffer, format="WEBP", quality=90)

            clean_bytes = out_buffer.getvalue()
    except GarmentProcessingError:
        raise
    except (OSError, ValueError) as exc:
        raise GarmentProcessingError(
            code="unreadable_image",
            message="Could not decode the uploaded garment image cleanly.",
            status_code=400,
        ) from exc

    np_arr = np.frombuffer(clean_bytes, dtype=np.uint8)
    cv_image = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
    if cv_image is None or cv_image.size == 0:
        raise GarmentProcessingError(
            code="unreadable_image",
            message="OpenCV could not decode the garment image.",
            status_code=400,
        )

    bgr = (
        cv_image[:, :, :3]
        if cv_image.ndim == 3 and cv_image.shape[2] == 4
        else cv_image
    )
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)

    largest = max(width, height)
    if largest > 1024:
        scale = 1024 / float(largest)
        scaled = cv2.resize(
            bgr,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        scaled = bgr

    gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)
    sharpness_variance = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)
    is_blurry = sharpness_variance < cfg.min_sharpness_variance

    hsv = cv2.cvtColor(scaled, cv2.COLOR_BGR2HSV)
    v_channel = hsv[:, :, 2]
    mean_brightness = round(float(np.mean(v_channel)), 2)
    dark_ratio = round(float(np.mean(v_channel < 35)), 3)
    is_too_dark = mean_brightness < cfg.min_brightness or dark_ratio > 0.72
    is_overexposed = mean_brightness > cfg.max_brightness

    meets_min_resolution = width >= cfg.min_width and height >= cfg.min_height
    aspect_ratio = round(float(width) / float(height), 3)
    is_good_aspect = 0.45 <= aspect_ratio <= 1.45

    feedback: list[str] = []
    if not meets_min_resolution:
        feedback.append(
            f"Resolution is {width}x{height}px. For crisp fabric patterns during virtual try-on, "
            f"we recommend at least {cfg.min_width}x{cfg.min_height}px."
        )
    if not is_good_aspect:
        feedback.append(
            "Image aspect ratio is unusually wide or narrow; framing the garment centered in a square or 3:4 portrait frame works best."
        )
    if is_blurry:
        feedback.append(
            "Garment details appear slightly soft. Use sharp focus so buttons, seams, and weave patterns transfer accurately."
        )
    if is_too_dark:
        feedback.append(
            "Garment lighting appears dark. Capture against a clean bright surface in even daylight."
        )
    elif is_overexposed:
        feedback.append(
            "Highlights appear washed out; softer diffuse lighting preserves fabric colour accurately."
        )

    has_warning = (
        not meets_min_resolution
        or not is_good_aspect
        or is_blurry
        or is_too_dark
        or is_overexposed
    )
    status = "warning" if has_warning else "passed"
    summary = (
        "Garment image meets quality, clarity, and resolution guidelines."
        if status == "passed"
        else "Garment saved with recommendations to improve future try-on fidelity."
    )

    basic_checks = {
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
        "is_good_aspect": is_good_aspect,
        "sharpness_variance": sharpness_variance,
        "is_blurry": is_blurry,
        "mean_brightness": mean_brightness,
        "is_too_dark": is_too_dark,
        "is_overexposed": is_overexposed,
    }

    validation_report = {
        "status": status,
        "summary": summary,
        "feedback": feedback,
        "basic_checks": basic_checks,
        "category": category,
        "category_label": GARMENT_CATEGORIES[category]["label"],
        "tryon_region": GARMENT_CATEGORIES[category]["tryon_region"],
    }

    metadata = {
        "width": width,
        "height": height,
        "file_size_bytes": len(clean_bytes),
        "mime_type": mime_type,
        "extension": canonical_ext,
    }

    return clean_bytes, metadata, validation_report


class GarmentProcessor(GarmentSegmentationHook):
    """Lightweight OpenCV + Pillow garment segmentation and thumbnail generator."""

    def __init__(self, config: GarmentValidationConfig | None = None) -> None:
        self.config = config or GarmentValidationConfig()

    def segment_garment(self, image_bytes: bytes) -> dict[str, Any]:
        """Implement GarmentSegmentationHook: produce binary mask, RGBA cutout, and metadata."""
        start = time.perf_counter()

        with Image.open(BytesIO(image_bytes)) as pil_img:
            rgba = pil_img.convert("RGBA")
            orig_w, orig_h = rgba.size
            rgba_np = np.array(rgba, dtype=np.uint8)

        alpha_channel = rgba_np[:, :, 3]
        border_alpha = np.concatenate(
            [
                alpha_channel[0, :],
                alpha_channel[-1, :],
                alpha_channel[:, 0],
                alpha_channel[:, -1],
            ]
        )
        has_existing_cutout = bool(np.mean(border_alpha < 245) > 0.5)

        if has_existing_cutout:
            mask = (alpha_channel > 127).astype(np.uint8) * 255
            method = "alpha_channel_preserved"
        else:
            mask, method = self._compute_grabcut_mask(rgba_np[:, :, :3])

        # Clean soft alpha mask and decontaminate edge-pixel background color bleed
        mask_smoothed = cv2.GaussianBlur(mask, (3, 3), 0)
        mask_smoothed = np.where(mask_smoothed < 24, 0, mask_smoothed).astype(np.uint8)
        rgba_out = rgba_np.copy()
        rgb_clean = self._decontaminate_cutout_edges(rgba_np[:, :, :3], mask_smoothed)
        rgba_out[:, :, :3] = rgb_clean
        rgba_out[:, :, 3] = mask_smoothed

        fg_pixels = mask_smoothed > 127
        fg_ratio = round(float(np.mean(fg_pixels)), 3)
        bounding_box = self._extract_bounding_box(fg_pixels, orig_w, orig_h)
        dominant_colors = self._extract_dominant_colors(rgba_np[:, :, :3], fg_pixels)

        seg_buf = BytesIO()
        Image.fromarray(rgba_out).save(seg_buf, format="PNG", optimize=True)

        mask_buf = BytesIO()
        Image.fromarray(mask_smoothed).save(mask_buf, format="PNG", optimize=True)

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        return {
            "segmentation_method": method,
            "foreground_coverage": fg_ratio,
            "bounding_box": bounding_box,
            "dominant_colors": dominant_colors,
            "processing_time_ms": elapsed_ms,
            "segmented_bytes": seg_buf.getvalue(),
            "mask_bytes": mask_buf.getvalue(),
            "segmented_mime_type": "image/png",
            "mask_mime_type": "image/png",
        }

    def generate_thumbnail(self, image_bytes: bytes) -> tuple[bytes, str, str]:
        """Generate a lightweight WebP thumbnail preserving aspect ratio."""
        with Image.open(BytesIO(image_bytes)) as src:
            thumb = src.convert("RGB")
            thumb.thumbnail(self.config.thumbnail_max_size, Image.Resampling.LANCZOS)
            out_buf = BytesIO()
            thumb.save(out_buf, format="WEBP", quality=82, method=4)
            return out_buf.getvalue(), "image/webp", "webp"

    def _compute_grabcut_mask(self, rgb: np.ndarray) -> tuple[np.ndarray, str]:
        orig_h, orig_w = rgb.shape[:2]
        max_side = self.config.segmentation_max_side
        scale = min(1.0, max_side / float(max(orig_w, orig_h)))
        work_w = max(32, int(round(orig_w * scale)))
        work_h = max(32, int(round(orig_h * scale)))

        bgr_small = cv2.cvtColor(
            cv2.resize(rgb, (work_w, work_h), interpolation=cv2.INTER_AREA),
            cv2.COLOR_RGB2BGR,
        )
        lab = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2LAB).astype(np.float32)

        border_strip = max(2, int(round(min(work_w, work_h) * 0.04)))
        border_samples = np.concatenate(
            [
                lab[:border_strip, :, :].reshape(-1, 3),
                lab[-border_strip:, :, :].reshape(-1, 3),
                lab[:, :border_strip, :].reshape(-1, 3),
                lab[:, -border_strip:, :].reshape(-1, 3),
            ],
            axis=0,
        )
        bg_median = np.median(border_samples, axis=0)
        bg_mad = np.median(np.abs(border_samples - bg_median), axis=0)
        bg_spread = float(np.linalg.norm(bg_mad))
        bg_dist = np.linalg.norm(lab - bg_median, axis=2)

        # Unblurred edge magnitude supports thin light details without bleeding edges outward
        gray_small = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2GRAY)
        grad_x = cv2.Sobel(gray_small, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray_small, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = cv2.magnitude(grad_x, grad_y)

        pr_fg_thresh = max(12.0, 1.8 * bg_spread + 11.0)
        fg_thresh = max(30.0, 3.2 * bg_spread + 24.0)
        bg_edge_thresh = max(18.0, 2.8 * bg_spread + 15.0)
        flood_bg_thresh = max(16.0, 2.5 * bg_spread + 12.0)

        # Build GrabCut seed mask from border colour distance + crisp gradient cues
        gc_mask = np.full((work_h, work_w), cv2.GC_PR_BGD, dtype=np.uint8)
        gc_mask[(bg_dist > pr_fg_thresh) | ((grad_mag > 28.0) & (bg_dist > 10.0))] = cv2.GC_PR_FGD
        gc_mask[bg_dist > fg_thresh] = cv2.GC_FGD

        # Flood-fill from outer border across uniform-background valleys (e.g., sleeve-torso bays)
        low_dist_mask = (bg_dist < flood_bg_thresh).astype(np.uint8)
        num_cc, cc_labels = cv2.connectedComponents(low_dist_mask, connectivity=4)
        if num_cc > 1:
            border_ids = set(
                np.concatenate(
                    [
                        cc_labels[0, :],
                        cc_labels[-1, :],
                        cc_labels[:, 0],
                        cc_labels[:, -1],
                    ]
                ).tolist()
            )
            border_ids.discard(0)
            if border_ids:
                border_bg = np.isin(cc_labels, list(border_ids))
                gc_mask[border_bg] = cv2.GC_BGD
        else:
            border_bg = np.zeros((work_h, work_w), dtype=bool)

        edge = max(1, int(round(min(work_w, work_h) * 0.025)))
        outer = np.zeros((work_h, work_w), dtype=bool)
        outer[:edge, :] = True
        outer[-edge:, :] = True
        outer[:, :edge] = True
        outer[:, -edge:] = True
        gc_mask[outer & (bg_dist < bg_edge_thresh) & (grad_mag < 20.0)] = cv2.GC_BGD

        # If seed has insufficient foreground or background, fall back cleanly to Otsu saliency
        has_fg = np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD))
        has_bg = np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD))

        if has_fg and has_bg:
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            try:
                cv2.grabCut(
                    bgr_small,
                    gc_mask,
                    None,
                    bgd_model,
                    fgd_model,
                    4,
                    cv2.GC_INIT_WITH_MASK,
                )
                fg_small = np.where(
                    (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
                ).astype(np.uint8)
                method = "opencv_grabcut_lab"
            except cv2.error:
                fg_small = self._otsu_saliency_fallback(bg_dist)
                method = "otsu_fallback"
        else:
            fg_small = self._otsu_saliency_fallback(bg_dist)
            method = "otsu_fallback"

        fg_ratio = float(np.mean(fg_small > 0))
        if fg_ratio < 0.04 or fg_ratio > 0.97:
            fg_small = self._otsu_saliency_fallback(bg_dist)
            method = "otsu_fallback"

        # Retain meaningful foreground components and preserve sharp collar/hem/cuff corners
        fg_small = self._filter_small_components(fg_small)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg_small = cv2.morphologyEx(fg_small, cv2.MORPH_CLOSE, kernel)
        fg_small = cv2.morphologyEx(fg_small, cv2.MORPH_OPEN, kernel)
        fg_small = self._filter_small_components(fg_small)

        # Compute exterior border-connected background and perimeter bay zone
        bg_regions = (fg_small == 0).astype(np.uint8)
        n_bg, bg_cc, bg_stats, _ = cv2.connectedComponentsWithStats(bg_regions, connectivity=4)
        ext_bg = np.zeros_like(fg_small, dtype=np.uint8)
        interior_holes: list[int] = []
        if n_bg > 1:
            border_bg_ids = set(
                np.concatenate(
                    [bg_cc[0, :], bg_cc[-1, :], bg_cc[:, 0], bg_cc[:, -1]]
                ).tolist()
            )
            border_bg_ids.discard(0)
            if border_bg_ids:
                ext_bg[np.isin(bg_cc, list(border_bg_ids))] = 255
            interior_holes = [cid for cid in range(1, n_bg) if cid not in border_bg_ids]

        raw_reach = max(15, min(27, int(round(min(work_w, work_h) * 0.055))))
        bay_reach_px = raw_reach if raw_reach % 2 == 1 else raw_reach + 1
        near_exterior = (
            cv2.dilate(
                ext_bg,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bay_reach_px, bay_reach_px)),
            )
            > 0
        )

        # Restore interior chest graphics/lettering (e.g. white text inside dark banners)
        # that GrabCut misclassified as background deep inside the garment silhouette.
        max_fill_area = work_w * work_h * 0.08
        for cid in interior_holes:
            if float(bg_stats[cid, cv2.CC_STAT_AREA]) <= max_fill_area:
                hole_mask = bg_cc == cid
                if not bool(np.any(near_exterior[hole_mask])):
                    fg_small[hole_mask] = 255

        # Clear enclosed studio-backdrop waist/sleeve bays ONLY when dominant fabric contrast is strong
        # (use median so high-contrast logos on light shirts do not trigger hole punching)
        # AND restrict to bays near the outer silhouette so interior white chest graphics/text stay intact.
        if np.any(fg_small > 0):
            fg_median_contrast = float(np.median(bg_dist[fg_small > 0]))
            if fg_median_contrast > 26.0:
                hole_thresh = max(flood_bg_thresh, 24.0 if fg_median_contrast > 45.0 else flood_bg_thresh)
                trapped_bg = ((fg_small > 0) & (bg_dist < hole_thresh)).astype(np.uint8)
                n_holes, h_labels, h_stats, _ = cv2.connectedComponentsWithStats(
                    trapped_bg, connectivity=8
                )
                max_hole_area = work_w * work_h * 0.03
                for hid in range(1, n_holes):
                    area = float(h_stats[hid, cv2.CC_STAT_AREA])
                    if area <= max_hole_area:
                        hole_mask = h_labels == hid
                        if bool(np.any(near_exterior[hole_mask])):
                            fg_small[hole_mask] = 0

        mask_full = cv2.resize(fg_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        # Slightly conservative high-res threshold trims 1px studio background rim cleanly
        mask_binary = np.where(mask_full > 165, 255, 0).astype(np.uint8)
        return mask_binary, method

    def _filter_small_components(self, fg_mask: np.ndarray) -> np.ndarray:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
        if num_labels <= 1:
            return fg_mask
        areas = stats[1:, cv2.CC_STAT_AREA]
        total_fg = float(np.sum(areas))
        if total_fg <= 0:
            return fg_mask
        min_area = max(16.0, total_fg * 0.015)
        keep_ids = {
            idx + 1
            for idx, area in enumerate(areas)
            if float(area) >= min_area
        }
        if not keep_ids:
            best_id = int(np.argmax(areas)) + 1
            keep_ids = {best_id}
        filtered = np.where(np.isin(labels, list(keep_ids)), 255, 0).astype(np.uint8)
        return filtered

    def _decontaminate_cutout_edges(
        self, rgb: np.ndarray, alpha_mask: np.ndarray
    ) -> np.ndarray:
        """Replace background-blended RGB on semi-transparent borders with nearby cloth color."""
        out_rgb = rgb.copy()
        solid_fg = alpha_mask >= 235
        edge_band = (alpha_mask > 0) & (alpha_mask < 235)
        if np.any(solid_fg) and np.any(edge_band):
            solid_rgb = np.where(solid_fg[:, :, None], rgb, 0)
            dilated_rgb = cv2.dilate(
                solid_rgb,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
            )
            valid_dilated = cv2.dilate(
                solid_fg.astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
            ) > 0
            replace_mask = edge_band & valid_dilated
            out_rgb[replace_mask] = dilated_rgb[replace_mask]
        out_rgb[alpha_mask == 0] = 0
        return out_rgb

    def _otsu_saliency_fallback(self, bg_dist: np.ndarray) -> np.ndarray:
        norm = cv2.normalize(bg_dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, thresh = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh

    def _extract_bounding_box(
        self, fg_mask: np.ndarray, width: int, height: int
    ) -> dict[str, Any] | None:
        ys, xs = np.where(fg_mask)
        if xs.size == 0 or ys.size == 0:
            return None
        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
        return {
            "normalized": {
                "x_min": round(x_min / float(width), 4),
                "y_min": round(y_min / float(height), 4),
                "x_max": round(x_max / float(width), 4),
                "y_max": round(y_max / float(height), 4),
            },
            "pixels": {
                "x": x_min,
                "y": y_min,
                "width": max(1, x_max - x_min + 1),
                "height": max(1, y_max - y_min + 1),
            },
        }

    def _extract_dominant_colors(
        self, rgb: np.ndarray, fg_mask: np.ndarray, top_k: int = 3
    ) -> list[str]:
        pixels = rgb[fg_mask]
        if pixels.shape[0] < 10:
            return []
        if pixels.shape[0] > 4000:
            step = pixels.shape[0] // 4000
            pixels = pixels[::step]
        quantized = (pixels // 32) * 32 + 16
        unique, counts = np.unique(quantized, axis=0, return_counts=True)
        order = np.argsort(-counts)[:top_k]
        return [
            f"#{int(c[0]):02x}{int(c[1]):02x}{int(c[2]):02x}"
            for c in unique[order]
        ]
