import os
import uuid
from flask import current_app


def get_upload_root() -> str:
    upload_folder = os.path.abspath(current_app.config["UPLOAD_FOLDER"])
    os.makedirs(upload_folder, exist_ok=True)
    return upload_folder


def resolve_safe_storage_path(relative_path: str) -> str:
    """Resolve a relative storage key inside UPLOAD_FOLDER while preventing path traversal."""
    if not relative_path or os.path.isabs(relative_path):
        raise ValueError("Invalid storage path.")

    upload_root = get_upload_root()
    candidate = os.path.abspath(os.path.join(upload_root, relative_path))
    if os.path.commonpath([upload_root, candidate]) != upload_root:
        raise ValueError("Path traversal attempt detected.")
    return candidate


def save_user_image(
    user_id: int,
    image_bytes: bytes,
    extension: str,
    prefix: str = "photo",
    subdir: str | None = None,
) -> str:
    """Persist validated image bytes using a generated UUID filename; never trust client names."""
    safe_ext = extension.strip(".").lower()
    unique_name = f"{prefix}_{uuid.uuid4().hex}.{safe_ext}"
    if subdir:
        relative_path = os.path.join("users", str(int(user_id)), subdir, unique_name)
    else:
        relative_path = os.path.join("users", str(int(user_id)), unique_name)

    absolute_path = resolve_safe_storage_path(relative_path)
    os.makedirs(os.path.dirname(absolute_path), exist_ok=True)

    with open(absolute_path, "wb") as fh:
        fh.write(image_bytes)

    return relative_path


def delete_stored_file(relative_path: str | None) -> None:
    if not relative_path:
        return
    try:
        absolute_path = resolve_safe_storage_path(relative_path)
        if os.path.isfile(absolute_path):
            os.remove(absolute_path)
    except (OSError, ValueError):
        # Ignore missing files or invalid legacy paths during cleanup
        pass
