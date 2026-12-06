from datetime import datetime, timezone
from flask_jwt_extended import create_access_token
from sqlalchemy.exc import IntegrityError
from app.extensions import bcrypt, db
from app.models import TokenBlocklist, User


class AuthServiceError(Exception):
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


def register_user(username: str, email: str, password: str) -> tuple[User, str]:
    existing_user = db.session.scalar(db.select(User).filter_by(email=email))
    if existing_user is not None:
        raise AuthServiceError(
            code="email_already_exists",
            message="An account with this email already exists.",
            status_code=409,
        )

    password_hash = bcrypt.generate_password_hash(password).decode("utf-8")
    user = User(
        username=username,
        email=email,
        password_hash=password_hash,
    )

    try:
        db.session.add(user)
        db.session.commit()
    except IntegrityError as exc:
        db.session.rollback()
        raise AuthServiceError(
            code="email_already_exists",
            message="An account with this email already exists.",
            status_code=409,
        ) from exc

    access_token = create_access_token(identity=str(user.id))
    return user, access_token


def authenticate_user(email: str, password: str) -> tuple[User, str]:
    user = db.session.scalar(db.select(User).filter_by(email=email))
    if user is None or not bcrypt.check_password_hash(user.password_hash, password):
        raise AuthServiceError(
            code="invalid_credentials",
            message="Invalid email or password.",
            status_code=401,
        )

    access_token = create_access_token(identity=str(user.id))
    return user, access_token


def revoke_access_token(jwt_payload: dict) -> None:
    jti = jwt_payload.get("jti")
    if not jti:
        raise AuthServiceError(
            code="invalid_token",
            message="Token identifier is missing.",
            status_code=401,
        )

    existing = db.session.scalar(db.select(TokenBlocklist).filter_by(jti=jti))
    if existing is not None:
        return

    exp_timestamp = jwt_payload.get("exp")
    expires_at = (
        datetime.fromtimestamp(exp_timestamp, tz=timezone.utc)
        if exp_timestamp is not None
        else datetime.now(timezone.utc)
    )

    revoked = TokenBlocklist(
        jti=jti,
        token_type=jwt_payload.get("type", "access"),
        user_id=int(jwt_payload["sub"]),
        expires_at=expires_at,
    )
    db.session.add(revoked)
    db.session.commit()


def get_user_by_identity(identity: str) -> User:
    try:
        user_id = int(identity)
    except (TypeError, ValueError) as exc:
        raise AuthServiceError(
            code="invalid_token",
            message="Invalid user identity in token.",
            status_code=401,
        ) from exc

    user = db.session.get(User, user_id)
    if user is None:
        raise AuthServiceError(
            code="user_not_found",
            message="Authenticated user account no longer exists.",
            status_code=401,
        )
    return user
