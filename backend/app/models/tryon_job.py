from datetime import datetime, timezone
import uuid
from app.extensions import db

VALID_TRYON_STATUSES = ("queued", "processing", "completed", "failed")
VALID_TRYON_PROVIDERS = ("mock", "local_fashn", "local_catvton", "hosted")
VALID_TRYON_REGIONS = ("upper_body", "lower_body", "dresses")


def quality_preset_from_steps(steps: int | None) -> str:
    if not steps:
        return "balanced"
    if int(steps) <= 14:
        return "draft"
    if int(steps) <= 22:
        return "balanced"
    return "detail"


class TryOnJob(db.Model):
    __tablename__ = "tryon_jobs"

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
    user_photo_id = db.Column(
        db.String(36),
        db.ForeignKey("user_photos.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    garment_id = db.Column(
        db.String(36),
        db.ForeignKey("garments.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    provider = db.Column(db.String(32), nullable=False, default="local_catvton")
    model_name = db.Column(db.String(64), nullable=True)
    tryon_region = db.Column(db.String(24), nullable=False, default="upper_body")
    status = db.Column(db.String(24), nullable=False, default="queued", index=True)
    progress = db.Column(db.Integer, nullable=False, default=0)
    status_message = db.Column(db.String(255), nullable=True)
    output_storage_path = db.Column(db.String(512), nullable=True)
    mask_storage_path = db.Column(db.String(512), nullable=True)
    width = db.Column(db.Integer, nullable=False, default=576)
    height = db.Column(db.Integer, nullable=False, default=768)
    num_inference_steps = db.Column(db.Integer, nullable=False, default=28)
    guidance_scale = db.Column(db.Float, nullable=False, default=3.5)
    seed = db.Column(db.Integer, nullable=True)
    inference_time_ms = db.Column(db.Float, nullable=True)
    result_metadata = db.Column(db.JSON, nullable=True)
    error_code = db.Column(db.String(64), nullable=True)
    error_message = db.Column(db.String(500), nullable=True)
    created_at = db.Column(
        db.DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    started_at = db.Column(db.DateTime(timezone=True), nullable=True)
    completed_at = db.Column(db.DateTime(timezone=True), nullable=True)
    updated_at = db.Column(
        db.DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    user_photo = db.relationship("UserPhoto", lazy="joined", viewonly=True)
    garment = db.relationship("Garment", lazy="joined", viewonly=True)

    def to_dict(self) -> dict:
        """Serialize try-on job metadata without exposing private filesystem paths."""
        has_result = (
            self.status == "completed" and bool(self.output_storage_path)
        )
        result_meta = self.result_metadata or {}
        garment_category = (
            self.garment.category
            if self.garment is not None
            else result_meta.get("garment_category")
        )
        garment_name = self.garment.name if self.garment is not None else None
        garment_segmented_url = (
            f"/api/garments/{self.garment_id}/segmented"
            if (
                self.garment_id
                and self.garment is not None
                and self.garment.segmented_storage_path
            )
            else None
        )
        return {
            "id": self.id,
            "user_id": self.user_id,
            "photo_id": self.user_photo_id,
            "garment_id": self.garment_id,
            "person_image_url": (
                f"/api/profile/photos/{self.user_photo_id}/file"
                if self.user_photo_id
                else None
            ),
            "garment_image_url": (
                f"/api/garments/{self.garment_id}/file"
                if self.garment_id
                else None
            ),
            "garment_segmented_url": garment_segmented_url,
            "garment_name": garment_name,
            "garment_category": garment_category,
            "garment_photo_type": (
                result_meta.get("garment_photo_type")
                or result_meta.get("garment_photo_type_requested")
                or (
                    (self.garment.segmentation_metadata or {}).get("garment_photo_type")
                    if self.garment is not None
                    else None
                )
            ),
            "provider": self.provider,
            "model_name": self.model_name,
            "tryon_region": self.tryon_region,
            "quality_preset": quality_preset_from_steps(self.num_inference_steps),
            "status": self.status,
            "progress": self.progress,
            "status_message": self.status_message,
            "result_url": f"/api/tryon/{self.id}/result" if has_result else None,
            "width": self.width,
            "height": self.height,
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": self.guidance_scale,
            "seed": self.seed,
            "inference_time_ms": self.inference_time_ms,
            "result_metadata": result_meta,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }

    def __repr__(self) -> str:
        return (
            f"<TryOnJob id={self.id!r} user_id={self.user_id} "
            f"status={self.status!r} provider={self.provider!r}>"
        )
