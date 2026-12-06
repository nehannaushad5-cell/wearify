from datetime import datetime, timezone
import os
from flask import current_app
from sqlalchemy.exc import IntegrityError
from werkzeug.datastructures import FileStorage
from app.extensions import db
from app.models import User, UserPhoto
from app.models.user_photo import VALID_PHOTO_CATEGORIES
from app.services.image_validation_service import (
    ImageValidationError,
    validate_uploaded_image,
)
from app.services.storage_service import (
    delete_stored_file,
    resolve_safe_storage_path,
    save_user_image,
)


class ProfileServiceError(Exception):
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


def _read_bounded_upload(file_storage: FileStorage | None) -> tuple[bytes, str]:
    if file_storage is None or not file_storage.filename:
        raise ProfileServiceError(
            code="missing_file",
            message="Please select an image file to upload.",
            status_code=400,
        )

    max_bytes = int(current_app.config.get("MAX_IMAGE_UPLOAD_BYTES", 10 * 1024 * 1024))
    raw_bytes = file_storage.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        max_mb = round(max_bytes / (1024 * 1024), 1)
        raise ProfileServiceError(
            code="file_too_large",
            message=f"Image exceeds the maximum allowed size of {max_mb} MB.",
            status_code=413,
        )

    display_name = os.path.basename(file_storage.filename)[:255]
    return raw_bytes, display_name


def get_profile_summary(user: User) -> dict:
    photos = db.session.scalars(
        db.select(UserPhoto)
        .filter_by(user_id=user.id)
        .order_by(UserPhoto.is_primary.desc(), UserPhoto.created_at.desc())
    ).all()

    counts_by_category = {cat: 0 for cat in VALID_PHOTO_CATEGORIES}
    primary_photo = None
    for photo in photos:
        if photo.category in counts_by_category:
            counts_by_category[photo.category] += 1
        if photo.is_primary and primary_photo is None:
            primary_photo = photo.to_dict()

    return {
        "user": user.to_dict(),
        "photo_summary": {
            "total_count": len(photos),
            "max_photos": int(current_app.config.get("MAX_USER_PHOTOS", 12)),
            "counts_by_category": counts_by_category,
            "primary_photo": primary_photo,
        },
    }


def update_user_profile(user: User, updates: dict) -> User:
    if "email" in updates and updates["email"] != user.email:
        existing = db.session.scalar(
            db.select(User).filter(User.email == updates["email"], User.id != user.id)
        )
        if existing is not None:
            raise ProfileServiceError(
                code="email_already_exists",
                message="An account with this email already exists.",
                status_code=409,
                details={"email": "This email address is already in use."},
            )
        user.email = updates["email"]

    if "username" in updates:
        user.username = updates["username"]

    if "bio" in updates:
        user.bio = updates["bio"]

    try:
        db.session.commit()
    except IntegrityError as exc:
        db.session.rollback()
        raise ProfileServiceError(
            code="email_already_exists",
            message="An account with this email already exists.",
            status_code=409,
        ) from exc

    return user


def update_user_avatar(user: User, file_storage: FileStorage | None) -> tuple[User, dict]:
    raw_bytes, original_name = _read_bounded_upload(file_storage)

    try:
        clean_bytes, image_meta, validation_report = validate_uploaded_image(
            file_bytes=raw_bytes,
            filename=original_name,
            category="avatar",
        )
    except ImageValidationError as exc:
        raise ProfileServiceError(
            code=exc.code,
            message=exc.message,
            status_code=exc.status_code,
            details=exc.details,
        ) from exc

    new_relative_path = save_user_image(
        user_id=user.id,
        image_bytes=clean_bytes,
        extension=image_meta["extension"],
        prefix="avatar",
    )

    old_avatar_path = user.avatar_storage_path
    version_ts = int(datetime.now(timezone.utc).timestamp() * 1000)

    try:
        user.avatar_storage_path = new_relative_path
        user.profile_image_url = f"/api/profile/avatar/file?v={version_ts}"
        db.session.commit()
    except Exception:
        db.session.rollback()
        delete_stored_file(new_relative_path)
        raise

    if old_avatar_path and old_avatar_path != new_relative_path:
        delete_stored_file(old_avatar_path)

    return user, validation_report


def remove_user_avatar(user: User) -> User:
    old_avatar_path = user.avatar_storage_path
    user.avatar_storage_path = None
    user.profile_image_url = None
    db.session.commit()
    delete_stored_file(old_avatar_path)
    return user


def get_avatar_file_path(user: User) -> str:
    if not user.avatar_storage_path:
        raise ProfileServiceError(
            code="avatar_not_found",
            message="No profile picture has been uploaded yet.",
            status_code=404,
        )
    try:
        absolute_path = resolve_safe_storage_path(user.avatar_storage_path)
    except ValueError as exc:
        raise ProfileServiceError(
            code="avatar_not_found",
            message="Profile picture could not be found.",
            status_code=404,
        ) from exc

    if not os.path.isfile(absolute_path):
        raise ProfileServiceError(
            code="avatar_not_found",
            message="Profile picture file is missing.",
            status_code=404,
        )
    return absolute_path


def list_user_photos(user: User, category: str | None = None) -> list[UserPhoto]:
    stmt = db.select(UserPhoto).filter_by(user_id=user.id)
    if category is not None:
        stmt = stmt.filter_by(category=category)
    stmt = stmt.order_by(UserPhoto.is_primary.desc(), UserPhoto.created_at.desc())
    return list(db.session.scalars(stmt).all())


def upload_user_photo(
    user: User,
    file_storage: FileStorage | None,
    category: str,
    set_as_primary: bool = False,
) -> UserPhoto:
    max_photos = int(current_app.config.get("MAX_USER_PHOTOS", 12))
    current_count = db.session.scalar(
        db.select(db.func.count(UserPhoto.id)).filter_by(user_id=user.id)
    )
    if current_count is not None and current_count >= max_photos:
        raise ProfileServiceError(
            code="upload_limit_reached",
            message=(
                f"You have reached the maximum limit of {max_photos} saved photographs. "
                "Delete an existing photo before uploading a new one."
            ),
            status_code=400,
        )

    if set_as_primary and category != "full_body_front":
        raise ProfileServiceError(
            code="invalid_primary_category",
            message="Only full-body front-facing photographs can be set as the primary try-on photo.",
            status_code=400,
        )

    raw_bytes, original_name = _read_bounded_upload(file_storage)

    try:
        clean_bytes, image_meta, validation_report = validate_uploaded_image(
            file_bytes=raw_bytes,
            filename=original_name,
            category=category,
        )
    except ImageValidationError as exc:
        raise ProfileServiceError(
            code=exc.code,
            message=exc.message,
            status_code=exc.status_code,
            details=exc.details,
        ) from exc

    existing_primary = db.session.scalar(
        db.select(UserPhoto).filter_by(user_id=user.id, is_primary=True)
    )
    should_mark_primary = False
    if category == "full_body_front":
        if set_as_primary or existing_primary is None:
            should_mark_primary = True

    relative_path = save_user_image(
        user_id=user.id,
        image_bytes=clean_bytes,
        extension=image_meta["extension"],
        prefix=category,
    )

    photo = UserPhoto(
        user_id=user.id,
        storage_path=relative_path,
        original_filename=original_name,
        category=category,
        is_primary=should_mark_primary,
        validation_status=validation_report["status"],
        validation_report=validation_report,
        width=image_meta["width"],
        height=image_meta["height"],
        file_size_bytes=image_meta["file_size_bytes"],
        mime_type=image_meta["mime_type"],
        preprocessing_metadata=image_meta["preprocessing_metadata"],
    )

    try:
        if should_mark_primary and existing_primary is not None:
            existing_primary.is_primary = False
        db.session.add(photo)
        db.session.commit()
    except Exception:
        db.session.rollback()
        delete_stored_file(relative_path)
        raise

    return photo


def get_owned_photo(user: User, photo_id: str) -> UserPhoto:
    photo = db.session.get(UserPhoto, photo_id)
    if photo is None or photo.user_id != user.id:
        raise ProfileServiceError(
            code="photo_not_found",
            message="Photograph not found.",
            status_code=404,
        )
    return photo


def get_photo_file_details(user: User, photo_id: str) -> tuple[str, str]:
    photo = get_owned_photo(user, photo_id)
    try:
        absolute_path = resolve_safe_storage_path(photo.storage_path)
    except ValueError as exc:
        raise ProfileServiceError(
            code="photo_not_found",
            message="Photograph file not found.",
            status_code=404,
        ) from exc

    if not os.path.isfile(absolute_path):
        raise ProfileServiceError(
            code="photo_not_found",
            message="Photograph file is missing from storage.",
            status_code=404,
        )
    return absolute_path, photo.mime_type


def set_primary_user_photo(user: User, photo_id: str) -> UserPhoto:
    photo = get_owned_photo(user, photo_id)
    if photo.category != "full_body_front":
        raise ProfileServiceError(
            code="invalid_primary_category",
            message="Only full-body front-facing photographs can be set as your primary try-on photo.",
            status_code=400,
        )

    other_primaries = db.session.scalars(
        db.select(UserPhoto).filter(
            UserPhoto.user_id == user.id,
            UserPhoto.is_primary.is_(True),
            UserPhoto.id != photo.id,
        )
    ).all()
    for other in other_primaries:
        other.is_primary = False

    photo.is_primary = True
    db.session.commit()
    return photo


def delete_user_photo(user: User, photo_id: str) -> None:
    photo = get_owned_photo(user, photo_id)
    storage_path = photo.storage_path
    db.session.delete(photo)
    db.session.commit()
    delete_stored_file(storage_path)
