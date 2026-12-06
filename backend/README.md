# Wearify Backend

Python Flask REST API for Wearify, an AI-powered virtual clothing try-on platform.

## Tech Stack

- Python 3.11+
- Flask & Flask-CORS
- Flask-SQLAlchemy (SQLite for local development, PostgreSQL-ready for deployment)
- Flask-JWT-Extended (Bearer JWT auth with database-backed token revocation)
- Flask-Bcrypt (secure password hashing)
- pytest (isolated automated test suite)

## Project Structure

```text
backend/
├── app/
│   ├── __init__.py          # Flask app factory, JWT & error handlers, health check
│   ├── extensions.py        # SQLAlchemy, JWTManager, Bcrypt, CORS instances
│   ├── models/
│   │   ├── __init__.py
│   │   ├── user.py          # User SQLAlchemy model
│   │   └── token_blocklist.py
│   ├── routes/
│   │   ├── __init__.py
│   │   └── auth.py          # /api/auth/* endpoints
│   ├── services/
│   │   ├── __init__.py
│   │   └── auth_service.py  # Registration, authentication, and token revocation logic
│   └── utils/
│       ├── __init__.py
│       ├── responses.py     # Consistent JSON response helpers
│       └── validators.py    # Request payload validation
├── tests/
│   ├── __init__.py
│   ├── conftest.py          # Isolated SQLite test fixtures
│   └── test_auth.py         # Automated authentication & security tests
├── config.py                # Environment-driven configuration & secret validation
├── requirements.txt
├── run.py                   # Application entrypoint
├── .env.example
└── .gitignore
```

## 1. Virtual Environment Setup

From the `backend/` directory:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
```

## 2. Dependency Installation

```bash
pip install -r requirements.txt
pip install --no-deps -r requirements-ai.txt
```

*(Installing `mediapipe==0.10.21` via `requirements-ai.txt` with `--no-deps` preserves prebuilt macOS Apple Silicon `opencv-python-headless` wheels and avoids compiling `opencv-contrib-python` from source. For PostgreSQL deployment, also install a PostgreSQL driver such as `psycopg[binary]` or `psycopg2-binary`.)*

Download the MediaPipe Pose Landmarker model (`9.0 MB`, ignored by Git under `ai_engine/models/`):

```bash
mkdir -p ../ai_engine/models
curl -fsSL -o ../ai_engine/models/pose_landmarker_full.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
```

## 3. Environment Configuration

Copy `.env.example` to `.env` and populate strong random secrets before starting the server:

```bash
cp .env.example .env
```

Generate cryptographic secrets:

```bash
python3 -c "import secrets; print(secrets.token_hex(32))"
```

Set at minimum inside `backend/.env`:

- `SECRET_KEY`: 64-character random secret
- `JWT_SECRET_KEY`: separate 64-character random secret
- `CORS_ORIGINS`: frontend origin (defaults to `http://localhost:5173,http://127.0.0.1:5173` in development)
- `DATABASE_URL`: optional in development (defaults to `sqlite:///backend/instance/wearify_dev.db`), required in production (e.g. PostgreSQL URI)

> The application refuses to start if required secrets are missing. Never commit `.env`.

## 4. Database Initialization

Tables (`users` and `token_blocklist`) are automatically created on application startup via `db.create_all()` in `create_app()`. For local development with SQLite, the database file is initialized inside `backend/instance/wearify_dev.db`.

## 5. Starting the Flask Server

From `backend/` with `.venv` activated:

```bash
python run.py
```

By default the server listens on `http://127.0.0.1:5000`. Verify health:

```bash
curl http://127.0.0.1:5000/api/health
```

## 6. API Endpoints

All routes return a consistent JSON envelope (`{"status": "success", ...}` or `{"status": "error", "error": {"code": ..., "message": ...}}`).

| Method | Endpoint | Auth Required | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/health` | No | Service health check |
| `POST` | `/api/auth/register` | No | Register a new user (`username`, `email`, `password`) and return JWT |
| `POST` | `/api/auth/login` | No | Authenticate with `email` and `password` and return JWT |
| `POST` | `/api/auth/logout` | Yes (`Bearer`) | Revoke current JWT access token |
| `GET` | `/api/auth/me` | Yes (`Bearer`) | Return authenticated user profile (without `password_hash`) |

### Example: Register

```bash
curl -X POST http://127.0.0.1:5000/api/auth/register \
  -H "Content-Type: application/json" \
  -d '{"username":"Alex Rivera","email":"alex@example.com","password":"StrongPassword123!"}'
```

### Example: Get Current User

```bash
curl http://127.0.0.1:5000/api/auth/me \
  -H "Authorization: Bearer <ACCESS_TOKEN>"
```

## 7. Running Tests

Tests run against an isolated temporary SQLite database and do not touch development data:

```bash
cd backend
.venv/bin/pytest -v
```
