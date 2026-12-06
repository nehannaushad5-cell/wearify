import os
from pathlib import Path
import sys
from flask import Flask, current_app
from sqlalchemy import inspect, text

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import build_config  # noqa: E402
from app.extensions import bcrypt, cors, db, jwt  # noqa: E402
from app.models import TokenBlocklist  # noqa: E402
from app.routes import auth_bp, garments_bp, profile_bp, tryon_bp  # noqa: E402
from app.services.tryon_service import reconcile_interrupted_tryon_jobs  # noqa: E402
from app.utils.responses import error_response, success_response  # noqa: E402


def _ensure_sqlite_directory(database_uri: str) -> None:
    if database_uri.startswith("sqlite:///") and database_uri != "sqlite:///:memory:":
        db_path = database_uri.replace("sqlite:///", "", 1)
        db_dir = os.path.dirname(os.path.abspath(db_path))
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)


def _ensure_schema_compatibility() -> None:
    """Safely add newly introduced nullable columns on existing local databases."""
    inspector = inspect(db.engine)
    if "users" not in inspector.get_table_names():
        return

    existing_columns = {col["name"] for col in inspector.get_columns("users")}
    statements = []
    if "avatar_storage_path" not in existing_columns:
        statements.append("ALTER TABLE users ADD COLUMN avatar_storage_path VARCHAR(512)")
    if "bio" not in existing_columns:
        statements.append("ALTER TABLE users ADD COLUMN bio VARCHAR(280)")

    if statements:
        with db.engine.begin() as conn:
            for stmt in statements:
                conn.execute(text(stmt))


def create_app(
    env_name: str | None = None,
    config_overrides: dict | None = None,
) -> Flask:
    app = Flask(__name__, instance_relative_config=True)

    resolved_config = build_config(
        env_name=env_name or os.getenv("FLASK_ENV", "development"),
        overrides=config_overrides,
    )
    app.config.update(resolved_config)

    _ensure_sqlite_directory(app.config["SQLALCHEMY_DATABASE_URI"])
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

    db.init_app(app)
    jwt.init_app(app)
    bcrypt.init_app(app)
    cors.init_app(
        app,
        resources={
            r"/api/*": {
                "origins": app.config["CORS_ORIGINS"],
                "methods": ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
                "allow_headers": ["Authorization", "Content-Type"],
            }
        },
        supports_credentials=False,
    )

    _register_jwt_handlers()
    _register_error_handlers(app)

    app.register_blueprint(auth_bp)
    app.register_blueprint(profile_bp)
    app.register_blueprint(garments_bp)
    app.register_blueprint(tryon_bp)

    @app.get("/api/health")
    def health_check():
        return success_response(
            data={
                "service": "wearify-backend",
                "environment": app.config.get("ENV_NAME"),
            },
            message="Service is healthy.",
            status_code=200,
        )

    with app.app_context():
        db.create_all()
        _ensure_schema_compatibility()
        reconcile_interrupted_tryon_jobs()

    return app


def _register_jwt_handlers() -> None:
    @jwt.token_in_blocklist_loader
    def check_if_token_revoked(_jwt_header: dict, jwt_payload: dict) -> bool:
        jti = jwt_payload.get("jti")
        if not jti:
            return True
        return (
            db.session.scalar(db.select(TokenBlocklist.id).filter_by(jti=jti))
            is not None
        )

    @jwt.revoked_token_loader
    def handle_revoked_token(_jwt_header: dict, _jwt_payload: dict):
        return error_response(
            code="token_revoked",
            message="Token has been revoked. Please log in again.",
            status_code=401,
        )

    @jwt.expired_token_loader
    def handle_expired_token(_jwt_header: dict, _jwt_payload: dict):
        return error_response(
            code="token_expired",
            message="Token has expired. Please log in again.",
            status_code=401,
        )

    @jwt.invalid_token_loader
    def handle_invalid_token(_reason: str):
        return error_response(
            code="invalid_token",
            message="Invalid authentication token.",
            status_code=401,
        )

    @jwt.unauthorized_loader
    def handle_missing_token(_reason: str):
        return error_response(
            code="authorization_required",
            message="Authentication credentials were not provided.",
            status_code=401,
        )


def _register_error_handlers(app: Flask) -> None:
    @app.errorhandler(400)
    def handle_bad_request(_err):
        return error_response("bad_request", "Malformed request.", 400)

    @app.errorhandler(404)
    def handle_not_found(_err):
        return error_response("not_found", "Requested resource was not found.", 404)

    @app.errorhandler(405)
    def handle_method_not_allowed(_err):
        return error_response(
            "method_not_allowed",
            "HTTP method is not allowed for this endpoint.",
            405,
        )

    @app.errorhandler(413)
    def handle_payload_too_large(_err):
        max_bytes = int(current_app.config.get("MAX_IMAGE_UPLOAD_BYTES", 10 * 1024 * 1024))
        max_mb = round(max_bytes / (1024 * 1024), 1)
        return error_response(
            "file_too_large",
            f"Uploaded file exceeds the maximum allowed size of {max_mb} MB.",
            413,
        )

    @app.errorhandler(500)
    def handle_internal_error(_err):
        db.session.rollback()
        return error_response(
            "internal_server_error",
            "An unexpected internal error occurred.",
            500,
        )
