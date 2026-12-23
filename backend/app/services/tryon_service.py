"""Phase 4C single-worker asynchronous Virtual Try-On job management service."""

from __future__ import annotations

import atexit
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
import inspect
from io import BytesIO
import os
from pathlib import Path
import sys
import threading
from typing import Any

from flask import current_app
from PIL import Image, ImageDraw
import sqlalchemy as sa

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai_engine.preprocessing.contracts import (  # noqa: E402
    PreprocessingArtifact,
    VTONModelAdapter,
)
from app.extensions import db  # noqa: E402
from app.models import Garment, TryOnJob, User, UserPhoto  # noqa: E402
from app.models.garment import GARMENT_CATEGORY_METADATA  # noqa: E402
from app.models.tryon_job import (  # noqa: E402
    VALID_TRYON_PROVIDERS,
    VALID_TRYON_REGIONS,
    VALID_TRYON_STATUSES,
)
from app.models.user_photo import VALID_PHOTO_CATEGORIES  # noqa: E402
from app.services.garment_service import (  # noqa: E402
    GarmentServiceError,
    get_owned_garment,
    normalize_garment_photo_type,
)
from app.services.profile_service import ProfileServiceError, get_owned_photo  # noqa: E402
from app.services.storage_service import (  # noqa: E402
    delete_stored_file,
    resolve_safe_storage_path,
    save_user_image,
)
from app.services.tryon_providers import (  # noqa: E402
    HostedProviderNotConfiguredError,
    TryOnProviderError,
    resolve_vton_adapter,
    unload_cached_local_adapter,
)

_EXECUTOR_LOCK = threading.Lock()
_TRYON_EXECUTOR: ThreadPoolExecutor | None = None
_ACTIVE_FUTURES_LOCK = threading.Lock()
_ENQUEUED_JOB_IDS: set[str] = set()
_PENDING_FUTURES: list[Future] = []


class TryOnServiceError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 400,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details


def _get_tryon_executor() -> ThreadPoolExecutor:
    global _TRYON_EXECUTOR
    with _EXECUTOR_LOCK:
        if _TRYON_EXECUTOR is None:
            _TRYON_EXECUTOR = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="wearify-tryon-worker",
            )
        return _TRYON_EXECUTOR


def wait_for_pending_tryon_jobs(timeout: float = 15.0) -> None:
    """Block until queued single-worker try-on jobs complete (used in tests & shutdown)."""
    with _ACTIVE_FUTURES_LOCK:
        futures = list(_PENDING_FUTURES)
        _PENDING_FUTURES.clear()

    for future in futures:
        future.result(timeout=timeout)


def shutdown_tryon_worker(wait: bool = True) -> None:
    """Gracefully shut down the single try-on worker and release loaded model weights."""
    global _TRYON_EXECUTOR
    with _EXECUTOR_LOCK:
        executor = _TRYON_EXECUTOR
        _TRYON_EXECUTOR = None

    if executor is not None:
        executor.shutdown(wait=wait)

    with _ACTIVE_FUTURES_LOCK:
        _PENDING_FUTURES.clear()
        _ENQUEUED_JOB_IDS.clear()

    unload_cached_local_adapter()


atexit.register(shutdown_tryon_worker)


def reconcile_interrupted_tryon_jobs() -> int:
    """Mark leftover queued/processing jobs from prior processes as failed on startup."""
    now = datetime.now(timezone.utc)
    stale_jobs = db.session.scalars(
        db.select(TryOnJob).filter(TryOnJob.status.in_(("queued", "processing")))
    ).all()

    if not stale_jobs:
        return 0

    for job in stale_jobs:
        job.status = "failed"
        job.error_code = "worker_interrupted"
        job.error_message = (
            "Try-on background worker restarted before this job completed. Please submit again."
        )
        job.status_message = "Try-on job interrupted by server restart."
        job.completed_at = now

    db.session.commit()
    return len(stale_jobs)


def _validate_positive_even8(value: Any, name: str, min_val: int = 256, max_val: int = 1024) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise TryOnServiceError(
            code="validation_error",
            message=f"{name} must be an integer.",
            status_code=400,
            details={name: f"{name} must be an integer."},
        ) from exc

    if parsed < min_val or parsed > max_val or parsed % 8 != 0:
        raise TryOnServiceError(
            code="validation_error",
            message=f"{name} must be between {min_val} and {max_val} and divisible by 8.",
            status_code=400,
            details={name: f"{name} must be between {min_val} and {max_val} (divisible by 8)."},
        )
    return parsed


def _resolve_provider_defaults(provider: str, cfg: Any) -> dict[str, Any]:
    norm = (provider or "local_catvton").strip().lower()
    if norm == "local_fashn":
        return {
            "width": 576,
            "height": 768,
            "num_inference_steps": int(cfg.get("FASHN_DEFAULT_STEPS", 20)),
            "guidance_scale": float(cfg.get("FASHN_DEFAULT_GUIDANCE_SCALE", 1.5)),
        }
    return {
        "width": int(cfg.get("VTON_DEFAULT_WIDTH", 576)),
        "height": int(cfg.get("VTON_DEFAULT_HEIGHT", 768)),
        "num_inference_steps": int(cfg.get("VTON_DEFAULT_STEPS", 28)),
        "guidance_scale": float(cfg.get("VTON_DEFAULT_GUIDANCE_SCALE", 3.5)),
    }


def _resolve_garment_source_rel_path(provider: str, garment: Garment) -> str:
    if (provider or "").strip().lower() == "local_fashn":
        seg_method = (garment.segmentation_metadata or {}).get("segmentation_method")
        if seg_method == "alpha_channel_preserved" and garment.segmented_storage_path:
            return garment.segmented_storage_path
        return garment.storage_path
    return garment.segmented_storage_path or garment.storage_path


def _validate_tryon_parameters(payload: dict[str, Any]) -> dict[str, Any]:
    photo_id = payload.get("photo_id")
    garment_id = payload.get("garment_id")
    details: dict[str, str] = {}

    if not isinstance(photo_id, str) or not photo_id.strip():
        details["photo_id"] = "photo_id is required."
    if not isinstance(garment_id, str) or not garment_id.strip():
        details["garment_id"] = "garment_id is required."
    if details:
        raise TryOnServiceError(
            code="validation_error",
            message="Validation failed.",
            status_code=400,
            details=details,
        )

    raw_provider = payload.get("provider") or current_app.config.get("VTON_PROVIDER", "local_catvton")
    if not isinstance(raw_provider, str) or raw_provider.strip().lower() not in VALID_TRYON_PROVIDERS:
        raise TryOnServiceError(
            code="validation_error",
            message=f"Unsupported provider. Allowed values: {', '.join(VALID_TRYON_PROVIDERS)}.",
            status_code=400,
            details={"provider": f"Must be one of {', '.join(VALID_TRYON_PROVIDERS)}."},
        )
    provider = raw_provider.strip().lower()
    if provider == "mock" and current_app.config.get("ENV_NAME") == "production":
        raise TryOnServiceError(
            code="mock_disabled_in_production",
            message="Mock virtual try-on results are disabled in production mode.",
            status_code=400,
            details={"provider": "Select 'local_fashn', 'local_catvton', or configure a hosted provider."},
        )

    defaults = _resolve_provider_defaults(provider, current_app.config)

    raw_photo_type = payload.get("garment_photo_type")
    garment_photo_type: str | None = None
    if raw_photo_type is not None and str(raw_photo_type).strip() != "":
        garment_photo_type, pt_err = normalize_garment_photo_type(raw_photo_type)
        if pt_err or garment_photo_type is None:
            raise TryOnServiceError(
                code="validation_error",
                message=pt_err or "Invalid garment_photo_type.",
                status_code=400,
                details={"garment_photo_type": pt_err or "Invalid garment_photo_type."},
            )

    raw_region = payload.get("tryon_region")
    tryon_region: str | None = None
    if raw_region is not None and raw_region != "":
        if not isinstance(raw_region, str) or raw_region.strip().lower() not in VALID_TRYON_REGIONS:
            raise TryOnServiceError(
                code="validation_error",
                message=f"Unsupported tryon_region. Allowed values: {', '.join(VALID_TRYON_REGIONS)}.",
                status_code=400,
                details={"tryon_region": f"Must be one of {', '.join(VALID_TRYON_REGIONS)}."},
            )
        tryon_region = raw_region.strip().lower()

    width = _validate_positive_even8(
        payload.get("width", defaults["width"]),
        "width",
    )
    height = _validate_positive_even8(
        payload.get("height", defaults["height"]),
        "height",
    )

    raw_steps = payload.get("num_inference_steps")
    if raw_steps is None or raw_steps == "":
        raw_steps = defaults["num_inference_steps"]
    try:
        steps = int(raw_steps)
    except (TypeError, ValueError) as exc:
        raise TryOnServiceError(
            code="validation_error",
            message="num_inference_steps must be an integer.",
            status_code=400,
            details={"num_inference_steps": "Must be an integer between 1 and 60."},
        ) from exc
    if steps < 1 or steps > 60:
        raise TryOnServiceError(
            code="validation_error",
            message="num_inference_steps must be between 1 and 60.",
            status_code=400,
            details={"num_inference_steps": "Must be between 1 and 60."},
        )

    raw_guidance = payload.get("guidance_scale")
    if raw_guidance is None or raw_guidance == "":
        raw_guidance = defaults["guidance_scale"]
    try:
        guidance = float(raw_guidance)
    except (TypeError, ValueError) as exc:
        raise TryOnServiceError(
            code="validation_error",
            message="guidance_scale must be numeric.",
            status_code=400,
            details={"guidance_scale": "Must be a number between 1.0 and 15.0."},
        ) from exc
    if guidance < 1.0 or guidance > 15.0:
        raise TryOnServiceError(
            code="validation_error",
            message="guidance_scale must be between 1.0 and 15.0.",
            status_code=400,
            details={"guidance_scale": "Must be between 1.0 and 15.0."},
        )

    raw_seed = payload.get("seed")
    seed: int | None = None
    if raw_seed is not None and raw_seed != "":
        try:
            seed = int(raw_seed)
        except (TypeError, ValueError) as exc:
            raise TryOnServiceError(
                code="validation_error",
                message="seed must be an integer or null.",
                status_code=400,
                details={"seed": "Must be an integer."},
            ) from exc
        if seed < 0 or seed > 2_147_483_647:
            raise TryOnServiceError(
                code="validation_error",
                message="seed must be between 0 and 2147483647.",
                status_code=400,
                details={"seed": "Must be between 0 and 2147483647."},
            )

    return {
        "photo_id": photo_id.strip(),
        "garment_id": garment_id.strip(),
        "provider": provider,
        "garment_photo_type": garment_photo_type,
        "tryon_region": tryon_region,
        "width": width,
        "height": height,
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "seed": seed,
    }


def _check_photo_garment_compatibility(
    photo: UserPhoto,
    garment: Garment,
    *,
    requested_region: str | None = None,
) -> str:
    if photo.category not in VALID_PHOTO_CATEGORIES:
        raise TryOnServiceError(
            code="invalid_photo_category",
            message="Selected photograph is not a valid try-on body category.",
            status_code=400,
        )

    if garment.processing_status != "completed":
        raise TryOnServiceError(
            code="garment_not_ready",
            message="Selected garment has not completed processing yet.",
            status_code=400,
        )

    default_region = GARMENT_CATEGORY_METADATA.get(
        garment.category, {"tryon_region": "upper_body"}
    )["tryon_region"]
    tryon_region = requested_region or default_region

    pose_meta = (photo.preprocessing_metadata or {}).get("pose_analysis") or {}
    framing = pose_meta.get("framing_classification")

    if (
        photo.category == "upper_body" or framing == "upper_body"
    ) and tryon_region in {"lower_body", "dresses"}:
        raise TryOnServiceError(
            code="incompatible_photo_category",
            message=(
                f"Selected try-on region '{tryon_region}' requires full-body framing, "
                "but the selected photograph only shows the upper body."
            ),
            status_code=400,
        )

    return tryon_region


def _build_mock_agnostic_mask_bytes(
    person_width: int,
    person_height: int,
    tryon_region: str,
) -> bytes:
    """Fast rectangular mask fallback used strictly for synthetic test fixtures in mock mode."""
    mask = Image.new("L", (person_width, person_height), 0)
    draw = ImageDraw.Draw(mask)
    if tryon_region == "upper_body":
        box = [
            int(person_width * 0.25),
            int(person_height * 0.20),
            int(person_width * 0.75),
            int(person_height * 0.56),
        ]
    elif tryon_region == "lower_body":
        box = [
            int(person_width * 0.28),
            int(person_height * 0.50),
            int(person_width * 0.72),
            int(person_height * 0.88),
        ]
    else:
        box = [
            int(person_width * 0.24),
            int(person_height * 0.20),
            int(person_width * 0.76),
            int(person_height * 0.85),
        ]
    draw.rectangle(box, fill=255)
    buf = BytesIO()
    mask.save(buf, format="PNG")
    return buf.getvalue()


def _select_adapter_for_job(app, job: TryOnJob) -> VTONModelAdapter:
    custom_factory = app.extensions.get("tryon_adapter_factory")
    if callable(custom_factory):
        return custom_factory(job.provider, job)
    return resolve_vton_adapter(job.provider, app.config)


def _generate_mask_bytes_for_job(
    *,
    app,
    job: TryOnJob,
    photo: UserPhoto,
    garment: Garment,
    person_abs_path: str,
) -> tuple[bytes, dict[str, Any]]:
    if job.provider == "local_fashn":
        return (
            b"",
            {
                "method": "fashn_native_segmentation_free",
                "semantic_parsing": True,
                "experimental": False,
                "tryon_region": job.tryon_region,
            },
        )

    if job.provider == "mock":
        return (
            _build_mock_agnostic_mask_bytes(
                photo.width, photo.height, job.tryon_region
            ),
            {
                "method": "mock_rectangular_mask",
                "semantic_parsing": False,
                "experimental": True,
                "tryon_region": job.tryon_region,
            },
        )

    parser_provider = str(
        app.config.get("HUMAN_PARSER_PROVIDER", "segformer_fashn")
    ).strip().lower()
    pose_landmarks = (
        (photo.preprocessing_metadata or {}).get("pose_analysis") or {}
    ).get("landmarks")

    custom_parser_factory = app.extensions.get("human_parser_factory")
    if callable(custom_parser_factory):
        parser = custom_parser_factory(parser_provider, job)
        try:
            with Image.open(person_abs_path) as p_img:
                res = parser.generate_agnostic_mask(
                    p_img.convert("RGB"),
                    tryon_region=job.tryon_region,
                    garment_category=garment.category,
                    pose_landmarks=pose_landmarks,
                )
            meta = {
                k: v
                for k, v in res.items()
                if k not in {"mask_image", "mask_png_bytes", "label_map"}
            }
            return res["mask_png_bytes"], meta
        finally:
            for cleanup_name in ("unload", "close"):
                cleanup_fn = getattr(parser, cleanup_name, None)
                if callable(cleanup_fn):
                    cleanup_fn()

    if parser_provider == "mediapipe":
        from ai_engine.preprocessing.person_masker import MediaPipeAgnosticMaskGenerator

        masker = MediaPipeAgnosticMaskGenerator()
        try:
            with Image.open(person_abs_path) as p_img:
                result = masker.generate_agnostic_mask(
                    p_img.convert("RGB"),
                    tryon_region=job.tryon_region,
                )
            meta = {
                k: v
                for k, v in result.items()
                if k not in {"mask_image", "mask_png_bytes"}
            }
            return result["mask_png_bytes"], meta
        finally:
            masker.close()

    if parser_provider == "segformer_fashn":
        from ai_engine.preprocessing.human_parser import (
            HumanParserConfig,
            SegFormerHumanParser,
        )

        parser = SegFormerHumanParser(
            HumanParserConfig(
                checkpoint_dir=app.config.get("FASHN_HUMAN_PARSER_DIR"),
                device=str(app.config.get("HUMAN_PARSER_DEVICE", "cpu")),
            )
        )
        try:
            with Image.open(person_abs_path) as p_img:
                result = parser.generate_agnostic_mask(
                    p_img.convert("RGB"),
                    tryon_region=job.tryon_region,
                    garment_category=garment.category,
                    pose_landmarks=pose_landmarks,
                )
            meta = {
                k: v
                for k, v in result.items()
                if k not in {"mask_image", "mask_png_bytes", "label_map"}
            }
            return result["mask_png_bytes"], meta
        finally:
            parser.close()

    raise TryOnProviderError(
        f"Unsupported HUMAN_PARSER_PROVIDER '{parser_provider}'. Expected 'segformer_fashn' or 'mediapipe'.",
        code="unsupported_human_parser",
    )


def _refine_output_garment_tone_if_enabled(
    *,
    app,
    job: TryOnJob,
    output_image_bytes: bytes,
    garment_abs_path: str,
    mask_abs_path: str,
) -> tuple[bytes, dict[str, Any]]:
    """Run SegFormer-scoped garment-only tonal anchoring after VTON synthesis."""
    if job.provider == "local_fashn":
        return output_image_bytes, {
            "applied": False,
            "reason": "skipped_for_fashn_native_color",
        }

    if not app.config.get("VTON_ENABLE_GARMENT_TONE_ANCHOR", True):
        return output_image_bytes, {"applied": False, "reason": "disabled_by_config"}

    if job.provider == "mock" and not app.config.get("VTON_TONE_ANCHOR_ON_MOCK", False):
        return output_image_bytes, {"applied": False, "reason": "skipped_for_mock_provider"}

    parser_provider = str(
        app.config.get("HUMAN_PARSER_PROVIDER", "segformer_fashn")
    ).strip().lower()
    if parser_provider != "segformer_fashn":
        return output_image_bytes, {
            "applied": False,
            "reason": f"human_parser_{parser_provider}",
        }

    from ai_engine.preprocessing.human_parser import (
        HumanParserConfig,
        SegFormerHumanParser,
    )
    from ai_engine.tryon.tone_anchor import refine_tryon_output_bytes

    parser = SegFormerHumanParser(
        HumanParserConfig(
            checkpoint_dir=app.config.get("FASHN_HUMAN_PARSER_DIR"),
            device=str(app.config.get("HUMAN_PARSER_DEVICE", "cpu")),
        )
    )
    try:
        return refine_tryon_output_bytes(
            output_image_bytes,
            garment_image_ref=garment_abs_path,
            person_mask_ref=mask_abs_path,
            parser=parser,
            tryon_region=job.tryon_region,
        )
    finally:
        parser.close()


def _execute_tryon_job_worker(app, job_id: str) -> None:
    """Single-worker background task executing one try-on job safely end-to-end."""
    with app.app_context():
        mask_rel_path: str | None = None
        output_rel_path: str | None = None
        last_progress = 5

        try:
            # Atomic claim guard: prevent duplicate execution if already claimed/finished
            now = datetime.now(timezone.utc)
            claimed_rows = db.session.execute(
                sa.update(TryOnJob)
                .where(TryOnJob.id == job_id, TryOnJob.status == "queued")
                .values(
                    status="processing",
                    progress=5,
                    status_message="Initializing try-on pipeline and verifying inputs.",
                    started_at=now,
                    updated_at=now,
                )
            ).rowcount
            db.session.commit()

            if not claimed_rows:
                return

            job = db.session.get(TryOnJob, job_id)
            if job is None:
                return

            if not job.user_photo_id or not job.garment_id:
                raise TryOnServiceError(
                    code="source_missing",
                    message="Source photograph or garment was removed before processing.",
                    status_code=400,
                )

            photo = db.session.get(UserPhoto, job.user_photo_id)
            garment = db.session.get(Garment, job.garment_id)
            if (
                photo is None
                or garment is None
                or photo.user_id != job.user_id
                or garment.user_id != job.user_id
            ):
                raise TryOnServiceError(
                    code="source_missing",
                    message="Source photograph or garment is no longer accessible.",
                    status_code=404,
                )

            person_abs_path = resolve_safe_storage_path(photo.storage_path)
            garment_rel = _resolve_garment_source_rel_path(job.provider, garment)
            garment_abs_path = resolve_safe_storage_path(garment_rel)

            if not os.path.isfile(person_abs_path) or not os.path.isfile(garment_abs_path):
                raise TryOnServiceError(
                    code="source_file_missing",
                    message="Source image files are missing from storage.",
                    status_code=404,
                )

            adapter = _select_adapter_for_job(app, job)
            job.model_name = adapter.model_name
            job.progress = 15
            job.status_message = (
                "Preparing pose & semantic inputs."
                if job.provider == "local_fashn"
                else "Generating garment replacement mask."
            )
            db.session.commit()
            last_progress = 15

            mask_bytes, mask_metadata = _generate_mask_bytes_for_job(
                app=app,
                job=job,
                photo=photo,
                garment=garment,
                person_abs_path=person_abs_path,
            )
            if mask_bytes:
                mask_rel_path = save_user_image(
                    user_id=job.user_id,
                    image_bytes=mask_bytes,
                    extension="png",
                    prefix="tryon_mask",
                    subdir="tryons",
                )
                mask_abs_path: str | None = resolve_safe_storage_path(mask_rel_path)
            else:
                mask_rel_path = None
                mask_abs_path = None
            job.mask_storage_path = mask_rel_path
            job.progress = 25
            job.status_message = "Running virtual try-on synthesis."
            db.session.commit()
            last_progress = 25

            requested_photo_type = (
                (job.result_metadata or {}).get("garment_photo_type_requested")
                or (garment.segmentation_metadata or {}).get("garment_photo_type")
                or "auto"
            )

            artifact = PreprocessingArtifact(
                photo_id=photo.id,
                category=photo.category,
                width=photo.width,
                height=photo.height,
                normalized_image_ref=person_abs_path,
                target_canvas=(job.width, job.height),
                human_parse_mask_ref=mask_abs_path,
                garment_mask_ref=(
                    resolve_safe_storage_path(garment.mask_storage_path)
                    if garment.mask_storage_path
                    else None
                ),
                metadata={
                    "tryon_region": job.tryon_region,
                    "garment_category": garment.category,
                    "garment_photo_type": requested_photo_type,
                    "human_parsing": mask_metadata,
                },
            )
            prep_kwargs: dict[str, Any] = {
                "garment_mask_ref": artifact.garment_mask_ref,
                "garment_category": garment.category,
                "tryon_region": job.tryon_region,
                "target_canvas": (job.width, job.height),
            }
            prep_sig = inspect.signature(adapter.prepare_inputs).parameters
            if "garment_photo_type" in prep_sig or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in prep_sig.values()
            ):
                prep_kwargs["garment_photo_type"] = requested_photo_type
            prepared = adapter.prepare_inputs(
                artifact,
                garment_abs_path,
                **prep_kwargs,
            )
            request_obj = prepared["request"]
            request_obj.num_inference_steps = job.num_inference_steps
            request_obj.guidance_scale = job.guidance_scale
            request_obj.seed = job.seed
            if hasattr(request_obj, "garment_photo_type"):
                request_obj.garment_photo_type = requested_photo_type

            def _on_progress(step: int, total: int) -> None:
                nonlocal last_progress
                if total <= 0:
                    return
                mapped = 25 + int((step / float(total)) * 65)
                if mapped - last_progress >= 10 or step == total:
                    last_progress = mapped
                    try:
                        db.session.execute(
                            sa.update(TryOnJob)
                            .where(TryOnJob.id == job_id)
                            .values(
                                progress=min(90, mapped),
                                updated_at=datetime.now(timezone.utc),
                            )
                        )
                        db.session.commit()
                    except Exception:
                        db.session.rollback()

            result = adapter.generate(request_obj, progress_callback=_on_progress)

            try:
                db.session.execute(
                    sa.update(TryOnJob)
                    .where(TryOnJob.id == job_id)
                    .values(
                        progress=94,
                        status_message="Refining garment colour fidelity.",
                        updated_at=datetime.now(timezone.utc),
                    )
                )
                db.session.commit()
            except Exception:
                db.session.rollback()

            final_output_bytes, tone_anchor_meta = _refine_output_garment_tone_if_enabled(
                app=app,
                job=job,
                output_image_bytes=result.output_image_bytes,
                garment_abs_path=garment_abs_path,
                mask_abs_path=mask_abs_path,
            )

            output_rel_path = save_user_image(
                user_id=job.user_id,
                image_bytes=final_output_bytes,
                extension="png",
                prefix="tryon",
                subdir="tryons",
            )

            job = db.session.get(TryOnJob, job_id)
            if job is not None:
                job.output_storage_path = output_rel_path
                job.model_name = result.model_name
                job.width = int(result.width)
                job.height = int(result.height)
                if job.seed is None and isinstance((result.metadata or {}).get("seed"), int):
                    job.seed = int(result.metadata["seed"])
                job.status = "completed"
                job.progress = 100
                job.status_message = "Virtual try-on completed successfully."
                job.inference_time_ms = result.inference_time_ms
                combined_metadata = dict(result.metadata or {})
                combined_metadata["human_parsing"] = mask_metadata
                combined_metadata["tone_anchor"] = tone_anchor_meta
                combined_metadata["model_load_time_ms"] = result.model_load_time_ms
                combined_metadata["peak_memory_mb"] = result.peak_memory_mb
                combined_metadata["mps_allocated_mb"] = result.mps_allocated_mb
                combined_metadata["device"] = result.device
                job.result_metadata = combined_metadata
                job.error_code = None
                job.error_message = None
                job.completed_at = datetime.now(timezone.utc)
                db.session.commit()
        except Exception as exc:
            db.session.rollback()
            delete_stored_file(output_rel_path)
            delete_stored_file(mask_rel_path)

            error_code = getattr(exc, "code", None) or type(exc).__name__
            error_msg = str(exc)[:495] or "Virtual try-on job failed unexpectedly."

            try:
                job = db.session.get(TryOnJob, job_id)
                if job is not None:
                    job.status = "failed"
                    job.mask_storage_path = None
                    job.output_storage_path = None
                    job.error_code = str(error_code)[:64]
                    job.error_message = error_msg
                    job.status_message = "Virtual try-on job failed."
                    job.completed_at = datetime.now(timezone.utc)
                    db.session.commit()
            except Exception:
                db.session.rollback()
        finally:
            with _ACTIVE_FUTURES_LOCK:
                _ENQUEUED_JOB_IDS.discard(job_id)
            db.session.remove()


def create_tryon_job(
    user: User,
    payload: dict[str, Any],
    *,
    dispatch_async: bool = True,
) -> TryOnJob:
    """Validate inputs & ownership, create TryOnJob, and enqueue on the single worker."""
    params = _validate_tryon_parameters(payload)

    try:
        photo = get_owned_photo(user, params["photo_id"])
    except ProfileServiceError as exc:
        raise TryOnServiceError(exc.code, exc.message, exc.status_code) from exc

    try:
        garment = get_owned_garment(user, params["garment_id"])
    except GarmentServiceError as exc:
        raise TryOnServiceError(exc.code, exc.message, exc.status_code) from exc

    tryon_region = _check_photo_garment_compatibility(
        photo,
        garment,
        requested_region=params["tryon_region"],
    )

    # Verify source image files exist safely inside private storage before queueing
    try:
        person_abs = resolve_safe_storage_path(photo.storage_path)
        garment_rel = _resolve_garment_source_rel_path(params["provider"], garment)
        garment_abs = resolve_safe_storage_path(garment_rel)
    except ValueError as exc:
        raise TryOnServiceError(
            code="source_file_missing",
            message="Source image paths are invalid.",
            status_code=404,
        ) from exc

    if not os.path.isfile(person_abs) or not os.path.isfile(garment_abs):
        raise TryOnServiceError(
            code="source_file_missing",
            message="Selected photo or garment file is missing from storage.",
            status_code=404,
        )

    if params["provider"] == "hosted" and not current_app.config.get("VTON_HOSTED_API_URL"):
        raise TryOnServiceError(
            code="hosted_provider_not_configured",
            message=(
                "Hosted GPU virtual try-on provider is not configured in this environment. "
                "Select 'local_fashn', 'local_catvton', or 'mock'."
            ),
            status_code=501,
        )

    max_queued = int(current_app.config.get("VTON_MAX_QUEUED_JOBS_PER_USER", 5))
    active_count = db.session.scalar(
        db.select(db.func.count(TryOnJob.id)).filter(
            TryOnJob.user_id == user.id,
            TryOnJob.status.in_(("queued", "processing")),
        )
    )
    if active_count is not None and active_count >= max_queued:
        raise TryOnServiceError(
            code="queue_limit_reached",
            message=(
                f"You already have {max_queued} queued or active try-on jobs. "
                "Wait for an active job to finish before submitting another."
            ),
            status_code=429,
        )

    resolved_photo_type = (
        params["garment_photo_type"]
        or (garment.segmentation_metadata or {}).get("garment_photo_type")
        or "auto"
    )

    job = TryOnJob(
        user_id=user.id,
        user_photo_id=photo.id,
        garment_id=garment.id,
        provider=params["provider"],
        tryon_region=tryon_region,
        status="queued",
        progress=0,
        status_message="Queued for virtual try-on processing.",
        width=params["width"],
        height=params["height"],
        num_inference_steps=params["num_inference_steps"],
        guidance_scale=params["guidance_scale"],
        seed=params["seed"],
        result_metadata={"garment_photo_type_requested": resolved_photo_type},
    )
    db.session.add(job)
    db.session.commit()
    job._initial_snapshot = job.to_dict()

    if dispatch_async:
        enqueue_tryon_job(job.id)

    return job


def enqueue_tryon_job(job_id: str) -> None:
    """Enqueue a queued job ID onto the single worker without duplicating in-flight IDs."""
    app_obj = current_app._get_current_object()
    executor = _get_tryon_executor()
    with _ACTIVE_FUTURES_LOCK:
        if job_id in _ENQUEUED_JOB_IDS:
            return
        _ENQUEUED_JOB_IDS.add(job_id)
        future = executor.submit(_execute_tryon_job_worker, app_obj, job_id)
        _PENDING_FUTURES.append(future)


def get_owned_tryon_job(user: User, job_id: str) -> TryOnJob:
    job = db.session.get(TryOnJob, job_id)
    if job is None or job.user_id != user.id:
        raise TryOnServiceError(
            code="tryon_job_not_found",
            message="Try-on job not found.",
            status_code=404,
        )
    return job


def get_tryon_result_file_details(user: User, job_id: str) -> tuple[str, str]:
    job = get_owned_tryon_job(user, job_id)
    if job.status != "completed" or not job.output_storage_path:
        raise TryOnServiceError(
            code="tryon_result_not_ready",
            message=f"Try-on result is not ready (current status: {job.status}).",
            status_code=409,
        )

    try:
        abs_path = resolve_safe_storage_path(job.output_storage_path)
    except ValueError as exc:
        raise TryOnServiceError(
            code="tryon_result_not_found",
            message="Try-on result file could not be resolved.",
            status_code=404,
        ) from exc

    if not os.path.isfile(abs_path):
        raise TryOnServiceError(
            code="tryon_result_not_found",
            message="Try-on result image is missing from storage.",
            status_code=404,
        )

    return abs_path, "image/png"


def list_user_tryon_history(
    user: User,
    *,
    status_filter: str | None = None,
    limit: int = 20,
) -> tuple[list[TryOnJob], dict[str, Any]]:
    if status_filter is not None and status_filter not in VALID_TRYON_STATUSES:
        raise TryOnServiceError(
            code="invalid_status",
            message=f"Invalid job status filter '{status_filter}'.",
            status_code=400,
        )

    all_user_jobs = db.session.scalars(
        db.select(TryOnJob).filter_by(user_id=user.id)
    ).all()
    counts_by_status = {status: 0 for status in VALID_TRYON_STATUSES}
    for item in all_user_jobs:
        if item.status in counts_by_status:
            counts_by_status[item.status] += 1

    stmt = db.select(TryOnJob).filter_by(user_id=user.id)
    if status_filter is not None:
        stmt = stmt.filter_by(status=status_filter)
    stmt = stmt.order_by(TryOnJob.created_at.desc()).limit(max(1, min(int(limit), 50)))
    jobs = list(db.session.scalars(stmt).all())

    summary = {
        "total_count": len(all_user_jobs),
        "counts_by_status": counts_by_status,
        "default_provider": str(current_app.config.get("VTON_PROVIDER", "local_catvton")),
        "allow_mock_provider": current_app.config.get("ENV_NAME") != "production",
        "provider_defaults": {
            "local_fashn": _resolve_provider_defaults("local_fashn", current_app.config),
            "local_catvton": _resolve_provider_defaults("local_catvton", current_app.config),
            "mock": _resolve_provider_defaults("mock", current_app.config),
        },
    }
    return jobs, summary


def delete_user_tryon_job(user: User, job_id: str) -> None:
    job = get_owned_tryon_job(user, job_id)
    if job.status in {"queued", "processing"}:
        raise TryOnServiceError(
            code="tryon_job_active",
            message="Active or queued try-on jobs cannot be deleted until finished.",
            status_code=409,
        )

    paths = [job.output_storage_path, job.mask_storage_path]
    db.session.delete(job)
    db.session.commit()

    for rel_path in paths:
        delete_stored_file(rel_path)
