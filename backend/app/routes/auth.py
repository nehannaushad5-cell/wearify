from flask import Blueprint, request
from flask_jwt_extended import get_jwt, get_jwt_identity, jwt_required
from app.services.auth_service import (
    AuthServiceError,
    authenticate_user,
    get_user_by_identity,
    register_user,
    revoke_access_token,
)
from app.utils.responses import error_response, success_response
from app.utils.validators import validate_login_payload, validate_register_payload

auth_bp = Blueprint("auth", __name__, url_prefix="/api/auth")


@auth_bp.post("/register")
def register():
    payload = request.get_json(silent=True)
    if payload is None:
        return error_response(
            code="invalid_json",
            message="Request body must be valid JSON.",
            status_code=400,
        )

    cleaned, validation_errors = validate_register_payload(payload)
    if validation_errors:
        return error_response(
            code="validation_error",
            message="Validation failed.",
            status_code=400,
            details=validation_errors,
        )

    try:
        user, access_token = register_user(
            username=cleaned["username"],
            email=cleaned["email"],
            password=cleaned["password"],
        )
    except AuthServiceError as exc:
        return error_response(
            code=exc.code,
            message=exc.message,
            status_code=exc.status_code,
            details=exc.details,
        )

    return success_response(
        data={
            "user": user.to_dict(),
            "access_token": access_token,
            "token_type": "Bearer",
        },
        message="Account registered successfully.",
        status_code=201,
    )


@auth_bp.post("/login")
def login():
    payload = request.get_json(silent=True)
    if payload is None:
        return error_response(
            code="invalid_json",
            message="Request body must be valid JSON.",
            status_code=400,
        )

    cleaned, validation_errors = validate_login_payload(payload)
    if validation_errors:
        return error_response(
            code="validation_error",
            message="Validation failed.",
            status_code=400,
            details=validation_errors,
        )

    try:
        user, access_token = authenticate_user(
            email=cleaned["email"],
            password=cleaned["password"],
        )
    except AuthServiceError as exc:
        return error_response(
            code=exc.code,
            message=exc.message,
            status_code=exc.status_code,
            details=exc.details,
        )

    return success_response(
        data={
            "user": user.to_dict(),
            "access_token": access_token,
            "token_type": "Bearer",
        },
        message="Login successful.",
        status_code=200,
    )


@auth_bp.post("/logout")
@jwt_required()
def logout():
    try:
        revoke_access_token(get_jwt())
    except AuthServiceError as exc:
        return error_response(
            code=exc.code,
            message=exc.message,
            status_code=exc.status_code,
        )

    return success_response(
        message="Logged out successfully.",
        status_code=200,
    )


@auth_bp.get("/me")
@jwt_required()
def get_current_user():
    try:
        user = get_user_by_identity(get_jwt_identity())
    except AuthServiceError as exc:
        return error_response(
            code=exc.code,
            message=exc.message,
            status_code=exc.status_code,
        )

    return success_response(
        data={"user": user.to_dict()},
        status_code=200,
    )
