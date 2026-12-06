import secrets
import sys
from pathlib import Path
import pytest

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app import create_app  # noqa: E402
from app.extensions import db  # noqa: E402


@pytest.fixture
def app(tmp_path):
    """Create an isolated Flask app backed by a temporary SQLite test database."""
    test_db_path = tmp_path / "test_wearify.db"
    application = create_app(
        env_name="testing",
        config_overrides={
            "SECRET_KEY": secrets.token_hex(32),
            "JWT_SECRET_KEY": secrets.token_hex(32),
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{test_db_path}",
            "UPLOAD_FOLDER": str(tmp_path / "uploads"),
            "CORS_ORIGINS": ["http://localhost:5173"],
        },
    )

    with application.app_context():
        db.create_all()
        yield application
        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app):
    return app.test_client()
