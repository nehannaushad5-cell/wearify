from flask import Blueprint, make_response, request, send_file
from flask_jwt_extended import get_jwt_identity, jwt_required
from ai_engine.preprocessing.garment_processor import normalize_garment_category
from app.services.auth_service import AuthServiceError, get_user_by_identity
from app.services.garment_service import (
    GarmentServiceError,
    delete_user_garment,
    get_garment_file_details,
    get_garment_summary,
    get_owned_garment,
    list_user_garments,
    upload_garment,
)
from app.utils.responses import error_response, success_response

garments_bp = Blueprint("garments", __name__, url_prefix="/api/garments")


def _resolve_authenticated_user():
    return get_user_by_identity(get_jwt_identity())


def _serve_garment_variant(garment_id: str, variant: str):
    try:
        user = _resolve_authenticated_user()
        file_path, mime_type = get_garment_file_details(user, garment_id, variant=variant)
    except AuthServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)
    except GarmentServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)

    response = make_response(
        send_file(file_path, mimetype=mime_type, conditional=False)
    )
    response.headers["Cache-Control"] = "private, max-age=300"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@garments_bp.get("")
@jwt_required()
def list_garments():
    try:
        user = _resolve_authenticated_user()
    except AuthServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)

    raw_category = request.args.get("category")
    category_filter = None
    if raw_category is not None and raw_category.strip():
        category_filter, category_err = normalize_garment_category(raw_category)
        if category_err:
            return error_response(
                code="invalid_category",
                message=category_err,
                status_code=400,
            )

    garments = list_user_garments(user, category=category_filter)
    summary = get_garment_summary(user)

    return success_response(
        data={
            "garments": [garment.to_dict() for garment in garments],
            "garment_summary": summary,
        },
        status_code=200,
    )


@garments_bp.post("")
@jwt_required()
def create_garment():
    try:
        user = _resolve_authenticated_user()
    except AuthServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)

    raw_category = request.form.get("category")
    raw_name = request.form.get("name")
    raw_photo_type = request.form.get("garment_photo_type")
    raw_async = (
        request.form.get("process_async")
        or request.args.get("process_async")
        or ""
    ).strip().lower()
    process_async = raw_async in {"1", "true", "yes"}
    file_storage = request.files.get("image") or request.files.get("garment")

    try:
        garment = upload_garment(
            user=user,
            file_storage=file_storage,
            raw_category=raw_category,
            raw_name=raw_name,
            raw_photo_type=raw_photo_type,
            process_async=process_async,
        )
    except GarmentServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code, exc.details)

    status_code = 202 if process_async else 201
    message = (
        "Garment uploaded and queued for background processing."
        if process_async
        else "Garment uploaded and processed successfully."
    )

    return success_response(
        data={
            "garment": garment.to_dict(),
            "validation_report": garment.validation_report,
        },
        message=message,
        status_code=status_code,
    )


@garments_bp.get("/<garment_id>")
@jwt_required()
def get_garment_detail(garment_id: str):
    try:
        user = _resolve_authenticated_user()
        garment = get_owned_garment(user, garment_id)
    except AuthServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)
    except GarmentServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)

    return success_response(
        data={"garment": garment.to_dict()},
        status_code=200,
    )


@garments_bp.delete("/<garment_id>")
@jwt_required()
def delete_garment(garment_id: str):
    try:
        user = _resolve_authenticated_user()
        delete_user_garment(user, garment_id)
    except AuthServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)
    except GarmentServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)

    return success_response(
        message="Garment deleted successfully.",
        status_code=200,
    )


@garments_bp.get("/<garment_id>/file")
@jwt_required()
def serve_garment_file(garment_id: str):
    variant = (request.args.get("variant") or "original").strip().lower()
    return _serve_garment_variant(garment_id, variant=variant)


@garments_bp.get("/<garment_id>/thumbnail")
@jwt_required()
def serve_garment_thumbnail(garment_id: str):
    return _serve_garment_variant(garment_id, variant="thumbnail")


@garments_bp.get("/<garment_id>/segmented")
@jwt_required()
def serve_garment_segmented(garment_id: str):
    return _serve_garment_variant(garment_id, variant="segmented")


@garments_bp.get("/<garment_id>/mask")
@jwt_required()
def serve_garment_mask(garment_id: str):
    return _serve_garment_variant(garment_id, variant="mask")
