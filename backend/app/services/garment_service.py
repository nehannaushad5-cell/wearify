from concurrent.futures import Future, ThreadPoolExecutor
import os
from pathlib import Path
import re
import sys
import threading
from flask import current_app
from werkzeug.datastructures import FileStorage

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai_engine.preprocessing.garment_processor import (  # noqa: E402
    GARMENT_CATEGORIES,
    GarmentProcessingError,
    GarmentProcessor,
    GarmentValidationConfig,
    normalize_garment_category,
    validate_and_normalize_garment_bytes,
)
from app.extensions import db  # noqa: E402
from app.models import Garment, User  # noqa: E402
from app.models.garment import VALID_GARMENT_CATEGORIES  # noqa: E402
from app.services.storage_service import (  # noqa: E402
    delete_stored_file,
    resolve_safe_storage_path,
    save_user_image,
)

_GARMENT_EXECUTOR = ThreadPoolExecutor(
    max_workers=1,
    thread_name_prefix="wearify-garment-worker",
)
_PENDING_FUTURES_LOCK = threading.Lock()
_PENDING_FUTURES: list[Future] = []


class GarmentServiceError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 400,
        details: dict | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details


_GARMENT_PHOTO_TYPE_ALIASES: dict[str, str] = {
    "auto": "auto",
    "flat-lay": "flat-lay",
    "flat_lay": "flat-lay",
    "flatlay": "flat-lay",
    "model": "model",
    "model-worn": "model",
    "model_worn": "model",
    "worn": "model",
}


def normalize_garment_photo_type(raw_photo_type: object) -> tuple[str | None, str | None]:
    if raw_photo_type is None or (isinstance(raw_photo_type, str) and not raw_photo_type.strip()):
        return "auto", None
    if not isinstance(raw_photo_type, str):
        return None, "garment_photo_type must be 'auto', 'flat-lay', or 'model'."
    key = raw_photo_type.strip().lower()
    normalized = _GARMENT_PHOTO_TYPE_ALIASES.get(key)
    if normalized is None:
        return None, "Unsupported garment_photo_type. Expected 'auto', 'flat-lay', or 'model'."
    return normalized, None


def _build_garment_config() -> GarmentValidationConfig:
    return GarmentValidationConfig(
        min_width=int(current_app.config.get("MIN_GARMENT_IMAGE_WIDTH", 512)),
        min_height=int(current_app.config.get("MIN_GARMENT_IMAGE_HEIGHT", 512)),
        max_file_bytes=int(
            current_app.config.get("MAX_IMAGE_UPLOAD_BYTES", 10 * 1024 * 1024)
        ),
        allowed_extensions=tuple(
            current_app.config.get(
                "ALLOWED_IMAGE_EXTENSIONS", ("jpg", "jpeg", "png", "webp")
            )
        ),
    )


def _derive_garment_name(raw_name: object, original_filename: str, category: str) -> str:
    if isinstance(raw_name, str) and raw_name.strip():
        cleaned = re.sub(r"\s+", " ", raw_name.strip())
        if len(cleaned) > 100:
            raise GarmentServiceError(
                code="validation_error",
                message="Garment name must not exceed 100 characters.",
                status_code=400,
                details={"name": "Garment name must not exceed 100 characters."},
            )
        return cleaned

    stem = os.path.splitext(os.path.basename(original_filename))[0]
    stem = re.sub(r"[_\-]+", " ", stem).strip()
    stem = re.sub(r"[^A-Za-z0-9 ]+", "", stem).strip()
    if len(stem) >= 2:
        return stem[:100].title()

    label = GARMENT_CATEGORIES.get(category, {}).get("label", "Garment")
    return f"Uploaded {label}"


def _read_bounded_garment_upload(file_storage: FileStorage | None) -> tuple[bytes, str]:
    if file_storage is None or not file_storage.filename:
        raise GarmentServiceError(
            code="missing_file",
            message="Please select a garment image file to upload.",
            status_code=400,
        )

    max_bytes = int(current_app.config.get("MAX_IMAGE_UPLOAD_BYTES", 10 * 1024 * 1024))
    raw_bytes = file_storage.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        max_mb = round(max_bytes / (1024 * 1024), 1)
        raise GarmentServiceError(
            code="file_too_large",
            message=f"Garment image exceeds the maximum allowed size of {max_mb} MB.",
            status_code=413,
        )

    display_name = os.path.basename(file_storage.filename)[:255]
    return raw_bytes, display_name


def _generate_and_save_derived_assets(
    garment: Garment,
    clean_bytes: bytes,
    processor: GarmentProcessor,
    *,
    garment_photo_type: str = "auto",
) -> tuple[str, str, str, dict]:
    thumb_bytes, _thumb_mime, thumb_ext = processor.generate_thumbnail(clean_bytes)
    seg_result = processor.segment_garment(clean_bytes)

    thumb_path = save_user_image(
        user_id=garment.user_id,
        image_bytes=thumb_bytes,
        extension=thumb_ext,
        prefix="thumb",
        subdir="garments",
    )
    seg_path = save_user_image(
        user_id=garment.user_id,
        image_bytes=seg_result["segmented_bytes"],
        extension="png",
        prefix="seg",
        subdir="garments",
    )
    mask_path = save_user_image(
        user_id=garment.user_id,
        image_bytes=seg_result["mask_bytes"],
        extension="png",
        prefix="mask",
        subdir="garments",
    )

    segmentation_meta = {
        "segmentation_method": seg_result["segmentation_method"],
        "foreground_coverage": seg_result["foreground_coverage"],
        "bounding_box": seg_result["bounding_box"],
        "dominant_colors": seg_result["dominant_colors"],
        "processing_time_ms": seg_result["processing_time_ms"],
        "tryon_region": GARMENT_CATEGORIES[garment.category]["tryon_region"],
        "garment_photo_type": garment_photo_type,
    }

    return thumb_path, seg_path, mask_path, segmentation_meta


def _background_process_garment(
    app,
    garment_id: str,
    clean_bytes: bytes,
    config: GarmentValidationConfig,
    garment_photo_type: str = "auto",
) -> None:
    with app.app_context():
        thumb_path = None
        seg_path = None
        mask_path = None
        try:
            garment = db.session.get(Garment, garment_id)
            if garment is None:
                return

            processor = GarmentProcessor(config=config)
            thumb_path, seg_path, mask_path, seg_meta = _generate_and_save_derived_assets(
                garment=garment,
                clean_bytes=clean_bytes,
                processor=processor,
                garment_photo_type=garment_photo_type,
            )

            garment.thumbnail_storage_path = thumb_path
            garment.segmented_storage_path = seg_path
            garment.mask_storage_path = mask_path
            garment.segmentation_metadata = seg_meta
            garment.processing_status = "completed"
            garment.processing_error = None
            db.session.commit()
        except Exception as exc:
            db.session.rollback()
            delete_stored_file(thumb_path)
            delete_stored_file(seg_path)
            delete_stored_file(mask_path)
            garment = db.session.get(Garment, garment_id)
            if garment is not None:
                garment.processing_status = "failed"
                garment.processing_error = str(exc)[:250]
                db.session.commit()
        finally:
            db.session.remove()


def wait_for_pending_garment_jobs(timeout: float = 10.0) -> None:
    """Wait for queued background garment processing tasks (useful for tests & shutdown)."""
    with _PENDING_FUTURES_LOCK:
        futures = list(_PENDING_FUTURES)
        _PENDING_FUTURES.clear()

    for future in futures:
        future.result(timeout=timeout)


def get_garment_summary(user: User) -> dict:
    garments = db.session.scalars(
        db.select(Garment).filter_by(user_id=user.id)
    ).all()

    counts_by_category = {cat: 0 for cat in VALID_GARMENT_CATEGORIES}
    for garment in garments:
        if garment.category in counts_by_category:
            counts_by_category[garment.category] += 1

    return {
        "total_count": len(garments),
        "max_garments": int(current_app.config.get("MAX_USER_GARMENTS", 24)),
        "counts_by_category": counts_by_category,
    }


def list_user_garments(user: User, category: str | None = None) -> list[Garment]:
    stmt = db.select(Garment).filter_by(user_id=user.id)
    if category is not None:
        stmt = stmt.filter_by(category=category)
    stmt = stmt.order_by(Garment.created_at.desc())
    return list(db.session.scalars(stmt).all())


def get_owned_garment(user: User, garment_id: str) -> Garment:
    garment = db.session.get(Garment, garment_id)
    if garment is None or garment.user_id != user.id:
        raise GarmentServiceError(
            code="garment_not_found",
            message="Garment not found.",
            status_code=404,
        )
    return garment


def upload_garment(
    user: User,
    file_storage: FileStorage | None,
    raw_category: object,
    raw_name: object = None,
    raw_photo_type: object = None,
    process_async: bool = False,
) -> Garment:
    category, category_err = normalize_garment_category(raw_category)
    if category_err or category is None:
        raise GarmentServiceError(
            code="validation_error",
            message=category_err or "Invalid garment category.",
            status_code=400,
            details={"category": category_err or "Invalid garment category."},
        )

    garment_photo_type, photo_type_err = normalize_garment_photo_type(raw_photo_type)
    if photo_type_err or garment_photo_type is None:
        raise GarmentServiceError(
            code="validation_error",
            message=photo_type_err or "Invalid garment photo type.",
            status_code=400,
            details={"garment_photo_type": photo_type_err or "Invalid garment photo type."},
        )

    max_garments = int(current_app.config.get("MAX_USER_GARMENTS", 24))
    current_count = db.session.scalar(
        db.select(db.func.count(Garment.id)).filter_by(user_id=user.id)
    )
    if current_count is not None and current_count >= max_garments:
        raise GarmentServiceError(
            code="upload_limit_reached",
            message=(
                f"You have reached the maximum limit of {max_garments} saved garments. "
                "Delete an existing garment before uploading a new one."
            ),
            status_code=400,
        )

    raw_bytes, original_name = _read_bounded_garment_upload(file_storage)
    garment_name = _derive_garment_name(raw_name, original_name, category)

    config = _build_garment_config()
    try:
        clean_bytes, image_meta, validation_report = validate_and_normalize_garment_bytes(
            file_bytes=raw_bytes,
            filename=original_name,
            category=category,
            config=config,
        )
    except GarmentProcessingError as exc:
        raise GarmentServiceError(
            code=exc.code,
            message=exc.message,
            status_code=exc.status_code,
            details=exc.details,
        ) from exc

    storage_path = save_user_image(
        user_id=user.id,
        image_bytes=clean_bytes,
        extension=image_meta["extension"],
        prefix="garment",
        subdir="garments",
    )

    garment = Garment(
        user_id=user.id,
        name=garment_name,
        category=category,
        original_filename=original_name,
        storage_path=storage_path,
        width=image_meta["width"],
        height=image_meta["height"],
        file_size_bytes=image_meta["file_size_bytes"],
        mime_type=image_meta["mime_type"],
        validation_status=validation_report["status"],
        validation_report=validation_report,
        segmentation_metadata={"garment_photo_type": garment_photo_type} if process_async else None,
        processing_status="processing" if process_async else "completed",
    )

    thumb_path = None
    seg_path = None
    mask_path = None

    try:
        db.session.add(garment)
        db.session.flush()

        if not process_async:
            processor = GarmentProcessor(config=config)
            thumb_path, seg_path, mask_path, seg_meta = _generate_and_save_derived_assets(
                garment=garment,
                clean_bytes=clean_bytes,
                processor=processor,
                garment_photo_type=garment_photo_type,
            )
            garment.thumbnail_storage_path = thumb_path
            garment.segmented_storage_path = seg_path
            garment.mask_storage_path = mask_path
            garment.segmentation_metadata = seg_meta

        db.session.commit()
    except Exception:
        db.session.rollback()
        delete_stored_file(storage_path)
        delete_stored_file(thumb_path)
        delete_stored_file(seg_path)
        delete_stored_file(mask_path)
        raise

    if process_async:
        app_obj = current_app._get_current_object()
        future = _GARMENT_EXECUTOR.submit(
            _background_process_garment,
            app_obj,
            garment.id,
            clean_bytes,
            config,
            garment_photo_type,
        )
        with _PENDING_FUTURES_LOCK:
            _PENDING_FUTURES.append(future)

    return garment


def get_garment_file_details(
    user: User,
    garment_id: str,
    variant: str = "original",
) -> tuple[str, str]:
    garment = get_owned_garment(user, garment_id)

    variant_map = {
        "original": (garment.storage_path, garment.mime_type),
        "thumbnail": (garment.thumbnail_storage_path, "image/webp"),
        "segmented": (garment.segmented_storage_path, "image/png"),
        "mask": (garment.mask_storage_path, "image/png"),
    }
    if variant not in variant_map:
        raise GarmentServiceError(
            code="invalid_variant",
            message="Invalid garment image variant requested.",
            status_code=400,
        )

    rel_path, mime_type = variant_map[variant]
    if not rel_path:
        raise GarmentServiceError(
            code="garment_asset_not_ready",
            message=f"Garment {variant} image is not available yet.",
            status_code=404,
        )

    try:
        absolute_path = resolve_safe_storage_path(rel_path)
    except ValueError as exc:
        raise GarmentServiceError(
            code="garment_not_found",
            message="Garment file not found.",
            status_code=404,
        ) from exc

    if not os.path.isfile(absolute_path):
        raise GarmentServiceError(
            code="garment_not_found",
            message="Garment file is missing from storage.",
            status_code=404,
        )

    return absolute_path, mime_type


def delete_user_garment(user: User, garment_id: str) -> None:
    garment = get_owned_garment(user, garment_id)
    paths = [
        garment.storage_path,
        garment.thumbnail_storage_path,
        garment.segmented_storage_path,
        garment.mask_storage_path,
    ]
    db.session.delete(garment)
    db.session.commit()
    for path in paths:
        delete_stored_file(path)
