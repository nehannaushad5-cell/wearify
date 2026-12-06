from flask import Blueprint, make_response, request, send_file
from flask_jwt_extended import get_jwt_identity, jwt_required
from app.services.auth_service import AuthServiceError, get_user_by_identity
from app.services.tryon_service import (
    TryOnServiceError,
    create_tryon_job,
    delete_user_tryon_job,
    get_owned_tryon_job,
    get_tryon_result_file_details,
    list_user_tryon_history,
)
from app.utils.responses import error_response, success_response

tryon_bp = Blueprint("tryon", __name__, url_prefix="/api/tryon")


def _resolve_authenticated_user():
    return get_user_by_identity(get_jwt_identity())


@tryon_bp.post("")
@jwt_required()
def submit_tryon_job():
    try:
        user = _resolve_authenticated_user()
    except AuthServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return error_response(
            code="invalid_json",
            message="Request body must be a valid JSON object.",
            status_code=400,
        )

    try:
        job = create_tryon_job(user=user, payload=payload, dispatch_async=True)
    except TryOnServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code, exc.details)

    job_payload = getattr(job, "_initial_snapshot", None) or job.to_dict()
    return success_response(
        data={"job": job_payload},
        message="Try-on job queued for processing.",
        status_code=202,
    )


@tryon_bp.get("/history")
@jwt_required()
def get_tryon_history():
    try:
        user = _resolve_authenticated_user()
    except AuthServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)

    raw_status = request.args.get("status")
    status_filter = raw_status.strip().lower() if isinstance(raw_status, str) and raw_status.strip() else None

    raw_limit = request.args.get("limit", "20")
    try:
        limit = int(raw_limit)
    except (TypeError, ValueError):
        return error_response(
            code="validation_error",
            message="limit must be a valid integer.",
            status_code=400,
            details={"limit": "limit must be an integer between 1 and 50."},
        )

    try:
        jobs, summary = list_user_tryon_history(
            user=user,
            status_filter=status_filter,
            limit=limit,
        )
    except TryOnServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code, exc.details)

    return success_response(
        data={
            "jobs": [job.to_dict() for job in jobs],
            "summary": summary,
        },
        status_code=200,
    )


@tryon_bp.get("/<job_id>")
@jwt_required()
def get_tryon_job_status(job_id: str):
    try:
        user = _resolve_authenticated_user()
        job = get_owned_tryon_job(user, job_id)
    except AuthServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)
    except TryOnServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)

    return success_response(
        data={"job": job.to_dict()},
        status_code=200,
    )


@tryon_bp.get("/<job_id>/result")
@jwt_required()
def get_tryon_job_result(job_id: str):
    try:
        user = _resolve_authenticated_user()
        file_path, mime_type = get_tryon_result_file_details(user, job_id)
    except AuthServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)
    except TryOnServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)

    response = make_response(
        send_file(file_path, mimetype=mime_type, conditional=False)
    )
    response.headers["Cache-Control"] = "private, max-age=300"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@tryon_bp.delete("/<job_id>")
@jwt_required()
def delete_tryon_job(job_id: str):
    try:
        user = _resolve_authenticated_user()
        delete_user_tryon_job(user, job_id)
    except AuthServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)
    except TryOnServiceError as exc:
        return error_response(exc.code, exc.message, exc.status_code)

    return success_response(
        message="Try-on job deleted successfully.",
        status_code=200,
    )
