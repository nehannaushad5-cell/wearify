from datetime import datetime, timezone
import uuid
from app.extensions import db

VALID_PHOTO_CATEGORIES = ("full_body_front", "side_angled", "upper_body")


class UserPhoto(db.Model):
    __tablename__ = "user_photos"

    id = db.Column(
        db.String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
    )
    user_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    storage_path = db.Column(db.String(512), nullable=False)
    original_filename = db.Column(db.String(255), nullable=True)
    category = db.Column(db.String(32), nullable=False, index=True)
    is_primary = db.Column(db.Boolean, nullable=False, default=False)
    validation_status = db.Column(db.String(24), nullable=False, default="passed")
    validation_report = db.Column(db.JSON, nullable=False, default=dict)
    width = db.Column(db.Integer, nullable=False)
    height = db.Column(db.Integer, nullable=False)
    file_size_bytes = db.Column(db.Integer, nullable=False)
    mime_type = db.Column(db.String(64), nullable=False)
    preprocessing_metadata = db.Column(db.JSON, nullable=True)
    created_at = db.Column(
        db.DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    updated_at = db.Column(
        db.DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    def to_dict(self) -> dict:
        """Serialize photo attributes without exposing internal filesystem paths."""
        return {
            "id": self.id,
            "user_id": self.user_id,
            "image_url": f"/api/profile/photos/{self.id}/file",
            "original_filename": self.original_filename,
            "category": self.category,
            "is_primary": self.is_primary,
            "validation_status": self.validation_status,
            "validation_report": self.validation_report or {},
            "width": self.width,
            "height": self.height,
            "file_size_bytes": self.file_size_bytes,
            "mime_type": self.mime_type,
            "preprocessing_metadata": self.preprocessing_metadata,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }

    def __repr__(self) -> str:
        return f"<UserPhoto id={self.id!r} user_id={self.user_id} category={self.category!r}>"
