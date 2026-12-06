import secrets
import pytest
from app import create_app
from app.extensions import db
from app.models import User


def _register_sample_user(client, username="Alex Rivera", email="alex@example.com", password="StrongPassword123!"):
    return client.post(
        "/api/auth/register",
        json={
            "username": username,
            "email": email,
            "password": password,
        },
    )


def test_register_success(app, client):
    response = _register_sample_user(client)
    assert response.status_code == 201

    body = response.get_json()
    assert body["status"] == "success"
    assert "access_token" in body["data"]
    assert body["data"]["token_type"] == "Bearer"

    user_data = body["data"]["user"]
    assert user_data["username"] == "Alex Rivera"
    assert user_data["email"] == "alex@example.com"
    assert user_data["profile_image_url"] is None
    assert "password_hash" not in user_data
    assert "password" not in user_data

    with app.app_context():
        saved_user = db.session.scalar(db.select(User).filter_by(email="alex@example.com"))
        assert saved_user is not None
        assert saved_user.password_hash != "StrongPassword123!"


def test_register_duplicate_email_returns_conflict(client):
    first = _register_sample_user(client, email="dup@example.com")
    assert first.status_code == 201

    second = _register_sample_user(
        client,
        username="Another User",
        email="DUP@Example.com",
        password="AnotherPassword123!",
    )
    assert second.status_code == 409

    body = second.get_json()
    assert body["status"] == "error"
    assert body["error"]["code"] == "email_already_exists"


def test_login_success(client):
    reg_response = _register_sample_user(client, email="login@example.com")
    assert reg_response.status_code == 201

    login_response = client.post(
        "/api/auth/login",
        json={
            "email": "LOGIN@example.com",
            "password": "StrongPassword123!",
        },
    )
    assert login_response.status_code == 200

    body = login_response.get_json()
    assert body["status"] == "success"
    assert body["data"]["access_token"]
    assert body["data"]["user"]["email"] == "login@example.com"
    assert "password_hash" not in body["data"]["user"]


def test_login_incorrect_password_returns_unauthorized(client):
    _register_sample_user(client, email="wrongpw@example.com")

    response = client.post(
        "/api/auth/login",
        json={
            "email": "wrongpw@example.com",
            "password": "WrongPassword999!",
        },
    )
    assert response.status_code == 401

    body = response.get_json()
    assert body["status"] == "error"
    assert body["error"]["code"] == "invalid_credentials"


def test_register_and_login_missing_fields(client):
    missing_register = client.post(
        "/api/auth/register",
        json={"email": "incomplete@example.com"},
    )
    assert missing_register.status_code == 400
    reg_body = missing_register.get_json()
    assert reg_body["status"] == "error"
    assert reg_body["error"]["code"] == "validation_error"
    assert "username" in reg_body["error"]["details"]
    assert "password" in reg_body["error"]["details"]

    missing_login = client.post(
        "/api/auth/login",
        json={"email": "incomplete@example.com"},
    )
    assert missing_login.status_code == 400
    login_body = missing_login.get_json()
    assert login_body["status"] == "error"
    assert login_body["error"]["code"] == "validation_error"
    assert "password" in login_body["error"]["details"]


def test_protected_endpoints_require_authentication(client):
    me_response = client.get("/api/auth/me")
    assert me_response.status_code == 401
    assert me_response.get_json()["error"]["code"] == "authorization_required"

    logout_response = client.post("/api/auth/logout")
    assert logout_response.status_code == 401
    assert logout_response.get_json()["error"]["code"] == "authorization_required"


def test_access_protected_me_with_valid_token(client):
    reg_response = _register_sample_user(client, email="me@example.com")
    token = reg_response.get_json()["data"]["access_token"]

    me_response = client.get(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert me_response.status_code == 200

    body = me_response.get_json()
    assert body["status"] == "success"
    assert body["data"]["user"]["email"] == "me@example.com"
    assert "password_hash" not in body["data"]["user"]


def test_logout_revokes_token(client):
    reg_response = _register_sample_user(client, email="logout@example.com")
    token = reg_response.get_json()["data"]["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    logout_response = client.post("/api/auth/logout", headers=headers)
    assert logout_response.status_code == 200
    assert logout_response.get_json()["status"] == "success"

    me_after_logout = client.get("/api/auth/me", headers=headers)
    assert me_after_logout.status_code == 401
    assert me_after_logout.get_json()["error"]["code"] == "token_revoked"


def test_missing_production_secrets_fail_safely(monkeypatch):
    monkeypatch.delenv("SECRET_KEY", raising=False)
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("CORS_ORIGINS", raising=False)

    with pytest.raises(RuntimeError, match="Missing required environment variable"):
        create_app(env_name="production")


def test_cors_restricts_to_configured_origin(client):
    allowed = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert allowed.status_code == 200
    assert allowed.headers.get("Access-Control-Allow-Origin") == "http://localhost:5173"

    blocked = client.get("/api/health", headers={"Origin": "https://evil.example.com"})
    assert blocked.status_code == 200
    assert blocked.headers.get("Access-Control-Allow-Origin") is None
