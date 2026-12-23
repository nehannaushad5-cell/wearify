from datetime import datetime, timezone
import uuid
from app.extensions import db

GARMENT_CATEGORY_METADATA: dict[str, dict[str, str]] = {
    "t_shirts": {"label": "T-Shirts", "tryon_region": "upper_body"},
    "shirts": {"label": "Shirts", "tryon_region": "upper_body"},
    "trousers": {"label": "Trousers", "tryon_region": "lower_body"},
    "jeans": {"label": "Jeans", "tryon_region": "lower_body"},
    "dresses": {"label": "Dresses", "tryon_region": "dresses"},
    "jackets": {"label": "Jackets", "tryon_region": "upper_body"},
}

VALID_GARMENT_CATEGORIES = tuple(GARMENT_CATEGORY_METADATA.keys())


class Garment(db.Model):
    __tablename__ = "garments"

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
    name = db.Column(db.String(100), nullable=False)
    category = db.Column(db.String(32), nullable=False, index=True)
    original_filename = db.Column(db.String(255), nullable=True)
    storage_path = db.Column(db.String(512), nullable=False)
    thumbnail_storage_path = db.Column(db.String(512), nullable=True)
    segmented_storage_path = db.Column(db.String(512), nullable=True)
    mask_storage_path = db.Column(db.String(512), nullable=True)
    width = db.Column(db.Integer, nullable=False)
    height = db.Column(db.Integer, nullable=False)
    file_size_bytes = db.Column(db.Integer, nullable=False)
    mime_type = db.Column(db.String(64), nullable=False)
    validation_status = db.Column(db.String(24), nullable=False, default="passed")
    validation_report = db.Column(db.JSON, nullable=False, default=dict)
    segmentation_metadata = db.Column(db.JSON, nullable=True)
    processing_status = db.Column(db.String(24), nullable=False, default="completed")
    processing_error = db.Column(db.String(255), nullable=True)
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
        """Serialize garment metadata without exposing internal filesystem paths."""
        cat_meta = GARMENT_CATEGORY_METADATA.get(
            self.category, {"label": self.category, "tryon_region": "upper_body"}
        )
        return {
            "id": self.id,
            "user_id": self.user_id,
            "name": self.name,
            "category": self.category,
            "category_label": cat_meta["label"],
            "tryon_region": cat_meta["tryon_region"],
            "original_filename": self.original_filename,
            "image_url": f"/api/garments/{self.id}/file",
            "thumbnail_url": (
                f"/api/garments/{self.id}/thumbnail"
                if self.thumbnail_storage_path
                else None
            ),
            "segmented_url": (
                f"/api/garments/{self.id}/segmented"
                if self.segmented_storage_path
                else None
            ),
            "mask_url": (
                f"/api/garments/{self.id}/mask"
                if self.mask_storage_path
                else None
            ),
            "width": self.width,
            "height": self.height,
            "file_size_bytes": self.file_size_bytes,
            "mime_type": self.mime_type,
            "validation_status": self.validation_status,
            "validation_report": self.validation_report or {},
            "segmentation_metadata": self.segmentation_metadata,
            "garment_photo_type": (self.segmentation_metadata or {}).get(
                "garment_photo_type", "auto"
            ),
            "processing_status": self.processing_status,
            "processing_error": self.processing_error,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }

    def __repr__(self) -> str:
        return f"<Garment id={self.id!r} user_id={self.user_id} category={self.category!r}>"
