import mimetypes
from flask import Blueprint, make_response, request, send_file
from flask_jwt_extended import get_jwt_identity, jwt_required
from app.services.auth_service import AuthServiceError, get_user_by_identity
from app.services.profile_service import (
    ProfileServiceError,
    delete_user_photo,
    get_avatar_file_path,
    get_photo_file_details,
    get_profile_summary,
    list_user_photos,
    remove_user_avatar,
    set_primary_user_photo,
    update_user_avatar,
    update_user_profile,
    upload_user_photo,
)
from app.utils.responses import error_response, success_response
from app.utils.validators import (
    validate_photo_category,
    validate_profile_update_payload,
)

profile_bp = Blueprint("profile", __name__, url_prefix="/api/profile")


def _resolve_authenticated_user():
    return get_user_by_identity(get_jwt_identity())


@profile_bp.get("")
@jwt_required()
def fetch_profile():
    try:
        user = _resolve_authenticated_user()
    except AuthServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)

    summary = get_profile_summary(user)
    return success_response(data=summary, status_code=200)


@profile_bp.patch("")
@profile_bp.put("")
@jwt_required()
def update_profile():
    try:
        user = _resolve_authenticated_user()
    except AuthServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)

    payload = request.get_json(silent=True)
    if payload is None:
        return error_response(
            code="invalid_json",
            message="Request body must be valid JSON.",
            status_code=400,
        )

    cleaned, validation_errors = validate_profile_update_payload(payload)
    if validation_errors:
        return error_response(
            code="validation_error",
            message="Validation failed.",
            status_code=400,
            details=validation_errors,
        )

    try:
        updated_user = update_user_profile(user, cleaned)
    except ProfileServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code, exc.details)

    return success_response(
        data={"user": updated_user.to_dict()},
        message="Profile updated successfully.",
        status_code=200,
    )


@profile_bp.post("/avatar")
@jwt_required()
def upload_avatar():
    try:
        user = _resolve_authenticated_user()
    except AuthServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)

    file_storage = request.files.get("image") or request.files.get("avatar")

    try:
        updated_user, validation_report = update_user_avatar(user, file_storage)
    except ProfileServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code, exc.details)

    return success_response(
        data={
            "user": updated_user.to_dict(),
            "validation_report": validation_report,
        },
        message="Profile picture updated successfully.",
        status_code=200,
    )


@profile_bp.get("/avatar/file")
@jwt_required()
def get_avatar_file():
    try:
        user = _resolve_authenticated_user()
        file_path = get_avatar_file_path(user)
    except AuthServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)
    except ProfileServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)

    guessed_mime, _ = mimetypes.guess_type(file_path)
    response = make_response(
        send_file(file_path, mimetype=guessed_mime or "image/jpeg", conditional=False)
    )
    response.headers["Cache-Control"] = "private, no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@profile_bp.delete("/avatar")
@jwt_required()
def delete_avatar():
    try:
        user = _resolve_authenticated_user()
    except AuthServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)

    updated_user = remove_user_avatar(user)
    return success_response(
        data={"user": updated_user.to_dict()},
        message="Profile picture removed.",
        status_code=200,
    )


@profile_bp.get("/photos")
@jwt_required()
def list_photos():
    try:
        user = _resolve_authenticated_user()
    except AuthServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)

    raw_category = request.args.get("category")
    category_filter = None
    if raw_category is not None and raw_category.strip():
        category_filter, category_err = validate_photo_category(raw_category)
        if category_err:
            return error_response(
                code="invalid_category",
                message=category_err,
                status_code=400,
            )

    photos = list_user_photos(user, category=category_filter)
    summary = get_profile_summary(user)["photo_summary"]

    return success_response(
        data={
            "photos": [photo.to_dict() for photo in photos],
            "photo_summary": summary,
        },
        status_code=200,
    )


@profile_bp.post("/photos")
@jwt_required()
def upload_photo():
    try:
        user = _resolve_authenticated_user()
    except AuthServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)

    category, category_err = validate_photo_category(request.form.get("category"))
    if category_err:
        return error_response(
            code="validation_error",
            message=category_err,
            status_code=400,
            details={"category": category_err},
        )

    raw_set_primary = str(request.form.get("set_as_primary", "")).strip().lower()
    set_as_primary = raw_set_primary in {"1", "true", "yes"}
    file_storage = request.files.get("image") or request.files.get("photo")

    try:
        photo = upload_user_photo(
            user=user,
            file_storage=file_storage,
            category=category,
            set_as_primary=set_as_primary,
        )
    except ProfileServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code, exc.details)

    return success_response(
        data={
            "photo": photo.to_dict(),
            "validation_report": photo.validation_report,
        },
        message="Photograph uploaded and analyzed successfully.",
        status_code=201,
    )


@profile_bp.get("/photos/<photo_id>/file")
@jwt_required()
def serve_photo_file(photo_id: str):
    try:
        user = _resolve_authenticated_user()
        file_path, mime_type = get_photo_file_details(user, photo_id)
    except AuthServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)
    except ProfileServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)

    response = make_response(
        send_file(file_path, mimetype=mime_type, conditional=False)
    )
    response.headers["Cache-Control"] = "private, max-age=300"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@profile_bp.patch("/photos/<photo_id>/primary")
@jwt_required()
def mark_primary_photo(photo_id: str):
    try:
        user = _resolve_authenticated_user()
        photo = set_primary_user_photo(user, photo_id)
    except AuthServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)
    except ProfileServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)

    return success_response(
        data={"photo": photo.to_dict()},
        message="Primary full-body photograph updated.",
        status_code=200,
    )


@profile_bp.delete("/photos/<photo_id>")
@jwt_required()
def delete_photo(photo_id: str):
    try:
        user = _resolve_authenticated_user()
        delete_user_photo(user, photo_id)
    except AuthServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)
    except ProfileServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)

    return success_response(
        message="Photograph deleted successfully.",
        status_code=200,
    )
