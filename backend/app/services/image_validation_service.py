from pathlib import Path
import sys
from flask import current_app

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai_engine.preprocessing import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    ImageValidationConfig,
    ImageValidationError,
    validate_and_normalize_image,
)

__all__ = ["ImageValidationError", "validate_uploaded_image"]


def validate_uploaded_image(file_bytes: bytes, filename: str | None, category: str):
    config = ImageValidationConfig(
        min_width=int(current_app.config.get("MIN_TRYON_IMAGE_WIDTH", 768)),
        min_height=int(current_app.config.get("MIN_TRYON_IMAGE_HEIGHT", 1024)),
        max_file_bytes=int(
            current_app.config.get("MAX_IMAGE_UPLOAD_BYTES", 10 * 1024 * 1024)
        ),
        allowed_extensions=tuple(
            current_app.config.get(
                "ALLOWED_IMAGE_EXTENSIONS", ("jpg", "jpeg", "png", "webp")
            )
        ),
        pose_model_path=current_app.config.get(
            "MEDIAPIPE_POSE_MODEL_PATH", DEFAULT_MODEL_PATH
        ),
    )
    return validate_and_normalize_image(
        file_bytes=file_bytes,
        filename=filename,
        category=category,
        config=config,
    )
