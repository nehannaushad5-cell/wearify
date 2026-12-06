import re
from app.models.user_photo import VALID_PHOTO_CATEGORIES

EMAIL_REGEX = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
USERNAME_MIN_LENGTH = 2
USERNAME_MAX_LENGTH = 50
EMAIL_MAX_LENGTH = 255
PASSWORD_MIN_LENGTH = 8
PASSWORD_MAX_BYTES = 72
BIO_MAX_LENGTH = 280


def normalize_email(email: str) -> str:
    return email.strip().lower()


def validate_register_payload(payload: object) -> tuple[dict | None, dict | None]:
    if not isinstance(payload, dict):
        return None, {"body": "Request body must be a JSON object."}

    errors: dict[str, str] = {}

    raw_username = payload.get("username")
    if not isinstance(raw_username, str) or not raw_username.strip():
        errors["username"] = "Username is required."
    else:
        username = raw_username.strip()
        if len(username) < USERNAME_MIN_LENGTH or len(username) > USERNAME_MAX_LENGTH:
            errors["username"] = (
                f"Username must be between {USERNAME_MIN_LENGTH} and {USERNAME_MAX_LENGTH} characters."
            )

    raw_email = payload.get("email")
    if not isinstance(raw_email, str) or not raw_email.strip():
        errors["email"] = "Email is required."
    else:
        email = normalize_email(raw_email)
        if len(email) > EMAIL_MAX_LENGTH or not EMAIL_REGEX.match(email):
            errors["email"] = "Enter a valid email address."

    raw_password = payload.get("password")
    if not isinstance(raw_password, str) or not raw_password:
        errors["password"] = "Password is required."
    else:
        if len(raw_password) < PASSWORD_MIN_LENGTH:
            errors["password"] = (
                f"Password must be at least {PASSWORD_MIN_LENGTH} characters."
            )
        elif len(raw_password.encode("utf-8")) > PASSWORD_MAX_BYTES:
            errors["password"] = (
                f"Password must not exceed {PASSWORD_MAX_BYTES} UTF-8 bytes."
            )

    if errors:
        return None, errors

    return {
        "username": raw_username.strip(),
        "email": normalize_email(raw_email),
        "password": raw_password,
    }, None


def validate_login_payload(payload: object) -> tuple[dict | None, dict | None]:
    if not isinstance(payload, dict):
        return None, {"body": "Request body must be a JSON object."}

    errors: dict[str, str] = {}

    raw_email = payload.get("email")
    if not isinstance(raw_email, str) or not raw_email.strip():
        errors["email"] = "Email is required."
    else:
        email = normalize_email(raw_email)
        if len(email) > EMAIL_MAX_LENGTH or not EMAIL_REGEX.match(email):
            errors["email"] = "Enter a valid email address."

    raw_password = payload.get("password")
    if not isinstance(raw_password, str) or not raw_password:
        errors["password"] = "Password is required."

    if errors:
        return None, errors

    return {
        "email": normalize_email(raw_email),
        "password": raw_password,
    }, None


def validate_profile_update_payload(payload: object) -> tuple[dict | None, dict | None]:
    if not isinstance(payload, dict):
        return None, {"body": "Request body must be a JSON object."}

    allowed_fields = {"username", "email", "bio"}
    if not any(field in payload for field in allowed_fields):
        return None, {
            "body": "Provide at least one profile field to update (username, email, or bio)."
        }

    errors: dict[str, str] = {}
    cleaned: dict[str, str | None] = {}

    if "username" in payload:
        raw_username = payload.get("username")
        if not isinstance(raw_username, str) or not raw_username.strip():
            errors["username"] = "Username cannot be empty."
        else:
            username = raw_username.strip()
            if len(username) < USERNAME_MIN_LENGTH or len(username) > USERNAME_MAX_LENGTH:
                errors["username"] = (
                    f"Username must be between {USERNAME_MIN_LENGTH} and {USERNAME_MAX_LENGTH} characters."
                )
            else:
                cleaned["username"] = username

    if "email" in payload:
        raw_email = payload.get("email")
        if not isinstance(raw_email, str) or not raw_email.strip():
            errors["email"] = "Email cannot be empty."
        else:
            email = normalize_email(raw_email)
            if len(email) > EMAIL_MAX_LENGTH or not EMAIL_REGEX.match(email):
                errors["email"] = "Enter a valid email address."
            else:
                cleaned["email"] = email

    if "bio" in payload:
        raw_bio = payload.get("bio")
        if raw_bio is None:
            cleaned["bio"] = None
        elif not isinstance(raw_bio, str):
            errors["bio"] = "Bio must be text."
        else:
            bio = raw_bio.strip()
            if len(bio) > BIO_MAX_LENGTH:
                errors["bio"] = f"Bio must not exceed {BIO_MAX_LENGTH} characters."
            else:
                cleaned["bio"] = bio or None

    if errors:
        return None, errors

    return cleaned, None


def validate_photo_category(category: object) -> tuple[str | None, str | None]:
    if not isinstance(category, str) or not category.strip():
        return None, (
            f"Image category is required. Allowed categories: {', '.join(VALID_PHOTO_CATEGORIES)}."
        )
    normalized = category.strip().lower()
    if normalized not in VALID_PHOTO_CATEGORIES:
        return None, (
            f"Invalid image category '{normalized}'. Allowed categories: {', '.join(VALID_PHOTO_CATEGORIES)}."
        )
    return normalized, None
