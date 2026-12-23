from datetime import timedelta
import os
from dotenv import load_dotenv

BASE_DIR = os.path.abspath(os.path.dirname(__file__))


def _parse_cors_origins(raw_origins: str | None) -> list[str]:
    if not raw_origins:
        return []
    return [origin.strip() for origin in raw_origins.split(",") if origin.strip()]


def _normalize_database_url(database_url: str) -> str:
    # Normalize legacy postgres:// scheme for SQLAlchemy 2.x PostgreSQL compatibility
    if database_url.startswith("postgres://"):
        return database_url.replace("postgres://", "postgresql://", 1)
    return database_url


def _resolve_upload_folder(raw_folder: str | None, default_subdir: str) -> str:
    if not raw_folder or not raw_folder.strip():
        return os.path.join(BASE_DIR, default_subdir)
    candidate = raw_folder.strip()
    if os.path.isabs(candidate):
        return os.path.abspath(candidate)
    return os.path.abspath(os.path.join(BASE_DIR, candidate))


def build_config(env_name: str, overrides: dict | None = None) -> dict:
    """Resolve configuration dictionary from environment variables and validate secrets."""
    if not os.getenv("PYTEST_CURRENT_TEST"):
        load_dotenv(os.path.join(BASE_DIR, ".env"))

    resolved_env = (env_name or os.getenv("FLASK_ENV", "development")).lower()
    if resolved_env not in {"development", "testing", "production"}:
        raise ValueError(
            f"Invalid environment '{resolved_env}'. Expected development, testing, or production."
        )

    max_upload_bytes = int(os.getenv("MAX_IMAGE_UPLOAD_BYTES", str(10 * 1024 * 1024)))
    max_user_photos = int(os.getenv("MAX_USER_PHOTOS", "12"))
    max_user_garments = int(os.getenv("MAX_USER_GARMENTS", "24"))
    min_width = int(os.getenv("MIN_TRYON_IMAGE_WIDTH", "768"))
    min_height = int(os.getenv("MIN_TRYON_IMAGE_HEIGHT", "1024"))
    min_garment_width = int(os.getenv("MIN_GARMENT_IMAGE_WIDTH", "512"))
    min_garment_height = int(os.getenv("MIN_GARMENT_IMAGE_HEIGHT", "512"))

    config: dict = {
        "ENV_NAME": resolved_env,
        "DEBUG": False,
        "TESTING": resolved_env == "testing",
        "SQLALCHEMY_TRACK_MODIFICATIONS": False,
        "JWT_TOKEN_LOCATION": ["headers"],
        "JWT_HEADER_NAME": "Authorization",
        "JWT_HEADER_TYPE": "Bearer",
        "JWT_ACCESS_TOKEN_EXPIRES": timedelta(
            hours=int(os.getenv("JWT_ACCESS_TOKEN_EXPIRES_HOURS", "1"))
        ),
        "JSON_SORT_KEYS": False,
        "MAX_CONTENT_LENGTH": max_upload_bytes,
        "MAX_IMAGE_UPLOAD_BYTES": max_upload_bytes,
        "MAX_USER_PHOTOS": max_user_photos,
        "MAX_USER_GARMENTS": max_user_garments,
        "MIN_TRYON_IMAGE_WIDTH": min_width,
        "MIN_TRYON_IMAGE_HEIGHT": min_height,
        "MIN_GARMENT_IMAGE_WIDTH": min_garment_width,
        "MIN_GARMENT_IMAGE_HEIGHT": min_garment_height,
        "ALLOWED_IMAGE_EXTENSIONS": ("jpg", "jpeg", "png", "webp"),
        "MEDIAPIPE_POSE_MODEL_PATH": os.getenv(
            "MEDIAPIPE_POSE_MODEL_PATH",
            os.path.abspath(
                os.path.join(
                    BASE_DIR, "..", "ai_engine", "models", "pose_landmarker_full.task"
                )
            ),
        ),
        "VTON_PROVIDER": os.getenv(
            "VTON_PROVIDER",
            "mock" if resolved_env == "testing" else "local_fashn",
        ).strip().lower(),
        "VTON_DEVICE": os.getenv("VTON_DEVICE", "mps").strip().lower(),
        "VTON_DEFAULT_WIDTH": int(os.getenv("VTON_DEFAULT_WIDTH", "576")),
        "VTON_DEFAULT_HEIGHT": int(os.getenv("VTON_DEFAULT_HEIGHT", "768")),
        "VTON_DEFAULT_STEPS": int(os.getenv("VTON_DEFAULT_STEPS", "28")),
        "VTON_DEFAULT_GUIDANCE_SCALE": float(
            os.getenv("VTON_DEFAULT_GUIDANCE_SCALE", "3.5")
        ),
        "VTON_ENABLE_GARMENT_TONE_ANCHOR": (
            os.getenv("VTON_ENABLE_GARMENT_TONE_ANCHOR", "1").strip().lower()
            in {"1", "true", "yes"}
        ),
        "VTON_QUERY_CHUNK_SIZE": int(os.getenv("VTON_QUERY_CHUNK_SIZE", "512")),
        "VTON_MAX_QUEUED_JOBS_PER_USER": int(
            os.getenv("VTON_MAX_QUEUED_JOBS_PER_USER", "5")
        ),
        "VTON_HOSTED_PROVIDER_NAME": os.getenv("VTON_HOSTED_PROVIDER_NAME", "").strip(),
        "VTON_HOSTED_API_URL": os.getenv("VTON_HOSTED_API_URL", "").strip(),
        "CATVTON_CHECKPOINTS_DIR": os.getenv(
            "CATVTON_CHECKPOINTS_DIR",
            os.path.abspath(os.path.join(BASE_DIR, "..", "ai_engine", "checkpoints")),
        ),
        "HUMAN_PARSER_PROVIDER": os.getenv(
            "HUMAN_PARSER_PROVIDER",
            "mediapipe" if resolved_env == "testing" else "segformer_fashn",
        ).strip().lower(),
        "HUMAN_PARSER_DEVICE": os.getenv("HUMAN_PARSER_DEVICE", "cpu").strip().lower(),
        "FASHN_HUMAN_PARSER_DIR": os.getenv(
            "FASHN_HUMAN_PARSER_DIR",
            os.path.abspath(
                os.path.join(
                    BASE_DIR, "..", "ai_engine", "checkpoints", "fashn-human-parser"
                )
            ),
        ),
        "FASHN_CHECKPOINTS_DIR": os.getenv(
            "FASHN_CHECKPOINTS_DIR",
            os.path.abspath(
                os.path.join(BASE_DIR, "..", "ai_engine", "checkpoints", "fashn-vton")
            ),
        ),
        "FASHN_DEFAULT_STEPS": int(os.getenv("FASHN_DEFAULT_STEPS", "20")),
        "FASHN_DEFAULT_GUIDANCE_SCALE": float(
            os.getenv("FASHN_DEFAULT_GUIDANCE_SCALE", "1.5")
        ),
        "FASHN_TIME_SHIFT_MU": float(os.getenv("FASHN_TIME_SHIFT_MU", "1.5")),
        "FASHN_SKIP_CFG_LAST_N_STEPS": int(
            os.getenv("FASHN_SKIP_CFG_LAST_N_STEPS", "1")
        ),
        "FASHN_SEGMENTATION_FREE": (
            os.getenv("FASHN_SEGMENTATION_FREE", "1").strip().lower()
            in {"1", "true", "yes"}
        ),
        "FASHN_ENABLE_IDENTITY_COMPOSITING": (
            os.getenv("FASHN_ENABLE_IDENTITY_COMPOSITING", "1").strip().lower()
            in {"1", "true", "yes"}
        ),
        "FASHN_DTYPE": os.getenv("FASHN_DTYPE", "float16").strip().lower(),
    }

    if resolved_env == "testing":
        config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"
        config["CORS_ORIGINS"] = ["http://localhost:5173"]
        config["SECRET_KEY"] = os.getenv("SECRET_KEY")
        config["JWT_SECRET_KEY"] = os.getenv("JWT_SECRET_KEY")
        config["UPLOAD_FOLDER"] = _resolve_upload_folder(
            os.getenv("UPLOAD_FOLDER"), os.path.join("instance", "test_uploads")
        )
    elif resolved_env == "production":
        config["DEBUG"] = False
        config["SECRET_KEY"] = os.getenv("SECRET_KEY")
        config["JWT_SECRET_KEY"] = os.getenv("JWT_SECRET_KEY")
        config["SQLALCHEMY_DATABASE_URI"] = _normalize_database_url(
            os.getenv("DATABASE_URL", "")
        )
        config["CORS_ORIGINS"] = _parse_cors_origins(os.getenv("CORS_ORIGINS"))
        config["UPLOAD_FOLDER"] = _resolve_upload_folder(
            os.getenv("UPLOAD_FOLDER"), os.path.join("instance", "uploads")
        )
    else:
        config["DEBUG"] = os.getenv("FLASK_DEBUG", "0") == "1"
        config["SECRET_KEY"] = os.getenv("SECRET_KEY")
        config["JWT_SECRET_KEY"] = os.getenv("JWT_SECRET_KEY")
        config["SQLALCHEMY_DATABASE_URI"] = _normalize_database_url(
            os.getenv("DATABASE_URL")
            or f"sqlite:///{os.path.join(BASE_DIR, 'instance', 'wearify_dev.db')}"
        )
        config["CORS_ORIGINS"] = _parse_cors_origins(
            os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
        )
        config["UPLOAD_FOLDER"] = _resolve_upload_folder(
            os.getenv("UPLOAD_FOLDER"), os.path.join("instance", "uploads")
        )

    if overrides:
        config.update(overrides)
        if "MAX_IMAGE_UPLOAD_BYTES" in overrides and "MAX_CONTENT_LENGTH" not in overrides:
            config["MAX_CONTENT_LENGTH"] = overrides["MAX_IMAGE_UPLOAD_BYTES"]

    validate_runtime_config(config, resolved_env)
    return config


def validate_runtime_config(config: dict, env_name: str) -> None:
    """Fail safely when required security configuration is missing or unsafe."""
    if config.get("TESTING"):
        if not config.get("SECRET_KEY") or not config.get("JWT_SECRET_KEY"):
            raise RuntimeError(
                "Testing configuration must define explicit test secrets."
            )
        return

    secret_key = config.get("SECRET_KEY")
    jwt_secret = config.get("JWT_SECRET_KEY")

    missing = []
    if not isinstance(secret_key, str) or not secret_key.strip():
        missing.append("SECRET_KEY")
    if not isinstance(jwt_secret, str) or not jwt_secret.strip():
        missing.append("JWT_SECRET_KEY")

    if env_name == "production":
        if not config.get("SQLALCHEMY_DATABASE_URI"):
            missing.append("DATABASE_URL")
        if not config.get("CORS_ORIGINS"):
            missing.append("CORS_ORIGINS")

    if missing:
        raise RuntimeError(
            f"Missing required environment variable(s) for '{env_name}': {', '.join(missing)}"
        )

    if env_name == "production":
        if len(secret_key.strip()) < 32 or len(jwt_secret.strip()) < 32:
            raise RuntimeError(
                "Production SECRET_KEY and JWT_SECRET_KEY must each be at least 32 characters."
            )
        if "*" in config.get("CORS_ORIGINS", []):
            raise RuntimeError(
                "Production CORS_ORIGINS cannot contain wildcard '*'."
            )
        if config.get("VTON_PROVIDER") == "mock":
            raise RuntimeError(
                "Production configuration cannot use VTON_PROVIDER='mock'."
            )
