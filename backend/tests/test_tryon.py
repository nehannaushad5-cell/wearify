from io import BytesIO
import os
from pathlib import Path
import threading
import time

from PIL import Image, ImageDraw
import pytest

from ai_engine.preprocessing.contracts import VTONModelAdapter
from app.extensions import db
from app.models import Garment, TryOnJob, User, UserPhoto
from app.services.tryon_providers import (
    HostedProviderNotConfiguredError,
    HostedVTONAdapter,
    MockVTONAdapter,
    resolve_vton_adapter,
)
from app.services.tryon_service import (
    enqueue_tryon_job,
    reconcile_interrupted_tryon_jobs,
    wait_for_pending_tryon_jobs,
)

DEMO_DIR = (
    Path(__file__).resolve().parents[2] / "frontend" / "src" / "assets" / "demo"
)
DEMO_PROFILE_IMAGE = DEMO_DIR / "profile-photo.jpg"
DEMO_GARMENT_IMAGE = DEMO_DIR / "garment-photo.jpg"


def _create_user_and_headers(
    client,
    username: str = "tryon_user",
    email: str = "tryon@wearify.ai",
    password: str = "Password123",
) -> dict[str, str]:
    resp = client.post(
        "/api/auth/register",
        json={"username": username, "email": email, "password": password},
    )
    assert resp.status_code == 201, resp.get_json()
    token = resp.get_json()["data"]["access_token"]
    return {"Authorization": f"Bearer {token}"}


def _upload_demo_photo(client, headers, category: str = "full_body_front") -> str:
    if category == "upper_body":
        # Generate a cropped portrait headshot/torso image without legs so pose classifies upper_body
        with Image.open(DEMO_PROFILE_IMAGE) as img:
            w, h = img.size
            cropped = img.crop((0, 0, w, int(h * 0.56)))
            buf = BytesIO()
            cropped.save(buf, format="JPEG", quality=92)
            payload_stream = BytesIO(buf.getvalue())
    else:
        payload_stream = BytesIO(DEMO_PROFILE_IMAGE.read_bytes())

    resp = client.post(
        "/api/profile/photos",
        headers=headers,
        data={"category": category, "image": (payload_stream, "person.jpg")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()["data"]["photo"]["id"]


def _upload_demo_garment(client, headers, category: str = "Jackets") -> str:
    resp = client.post(
        "/api/garments",
        headers=headers,
        data={
            "category": category,
            "name": f"Test {category}",
            "image": (BytesIO(DEMO_GARMENT_IMAGE.read_bytes()), "garment.jpg"),
        },
        content_type="multipart/form-data",
    )
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()["data"]["garment"]["id"]


def test_tryon_endpoints_require_authentication(client):
    assert client.post("/api/tryon", json={}).status_code == 401
    assert client.get("/api/tryon/nonexistent").status_code == 401
    assert client.get("/api/tryon/nonexistent/result").status_code == 401
    assert client.get("/api/tryon/history").status_code == 401
    assert client.delete("/api/tryon/nonexistent").status_code == 401


def test_create_tryon_job_mock_inference_and_result_retrieval(client, app):
    headers = _create_user_and_headers(client)
    photo_id = _upload_demo_photo(client, headers)
    garment_id = _upload_demo_garment(client, headers, category="Jackets")

    resp = client.post(
        "/api/tryon",
        headers=headers,
        json={"photo_id": photo_id, "garment_id": garment_id, "seed": 42},
    )
    assert resp.status_code == 202, resp.get_json()
    job_initial = resp.get_json()["data"]["job"]
    assert job_initial["status"] == "queued"
    assert job_initial["progress"] == 0
    assert job_initial["provider"] == "mock"
    assert job_initial["tryon_region"] == "upper_body"
    assert job_initial["result_url"] is None
    assert "output_storage_path" not in job_initial
    assert "mask_storage_path" not in job_initial

    job_id = job_initial["id"]
    wait_for_pending_tryon_jobs(timeout=15.0)

    detail_resp = client.get(f"/api/tryon/{job_id}", headers=headers)
    assert detail_resp.status_code == 200
    job_done = detail_resp.get_json()["data"]["job"]
    assert job_done["status"] == "completed"
    assert job_done["progress"] == 100
    assert job_done["model_name"] == "wearify-mock-vton-v1"
    assert job_done["started_at"] is not None
    assert job_done["completed_at"] is not None
    assert job_done["inference_time_ms"] >= 0
    assert job_done["result_url"] == f"/api/tryon/{job_id}/result"
    assert "output_storage_path" not in job_done

    result_resp = client.get(job_done["result_url"], headers=headers)
    assert result_resp.status_code == 200
    assert result_resp.mimetype == "image/png"
    assert result_resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert "private" in result_resp.headers.get("Cache-Control", "")

    with Image.open(BytesIO(result_resp.data)) as out_im:
        assert out_im.format == "PNG"
        assert out_im.size == (576, 768)

    with app.app_context():
        db_job = db.session.get(TryOnJob, job_id)
        assert db_job is not None
        upload_root = Path(app.config["UPLOAD_FOLDER"])
        assert (upload_root / db_job.output_storage_path).is_file()
        assert (upload_root / db_job.mask_storage_path).is_file()


def test_job_status_transitions_active_delete_block_and_cleanup(client, app):
    headers = _create_user_and_headers(
        client, username="state_user", email="state@wearify.ai"
    )
    photo_id = _upload_demo_photo(client, headers)
    garment_id = _upload_demo_garment(client, headers)

    entered_generate = threading.Event()
    allow_finish = threading.Event()

    class _GatedMockAdapter(MockVTONAdapter):
        def generate(self, request, progress_callback=None):
            if progress_callback is not None:
                progress_callback(1, 4)
            entered_generate.set()
            assert allow_finish.wait(timeout=10.0)
            return super().generate(request, progress_callback=progress_callback)

    app.extensions["tryon_adapter_factory"] = lambda _p, _j: _GatedMockAdapter()

    try:
        submit = client.post(
            "/api/tryon",
            headers=headers,
            json={"photo_id": photo_id, "garment_id": garment_id},
        )
        assert submit.status_code == 202
        job_id = submit.get_json()["data"]["job"]["id"]

        assert entered_generate.wait(timeout=10.0)
        # Allow throttled progress update inside worker to commit cleanly
        time.sleep(0.05)

        processing_resp = client.get(f"/api/tryon/{job_id}", headers=headers)
        assert processing_resp.status_code == 200
        processing_job = processing_resp.get_json()["data"]["job"]
        assert processing_job["status"] == "processing"
        assert 0 < processing_job["progress"] < 100
        assert processing_job["started_at"] is not None
        assert processing_job["completed_at"] is None

        # Active/incomplete job results cannot be served and active jobs cannot be deleted
        not_ready = client.get(f"/api/tryon/{job_id}/result", headers=headers)
        assert not_ready.status_code == 409
        assert not_ready.get_json()["error"]["code"] == "tryon_result_not_ready"

        active_del = client.delete(f"/api/tryon/{job_id}", headers=headers)
        assert active_del.status_code == 409
        assert active_del.get_json()["error"]["code"] == "tryon_job_active"
    finally:
        allow_finish.set()

    wait_for_pending_tryon_jobs(timeout=15.0)
    app.extensions.pop("tryon_adapter_factory", None)

    done = client.get(f"/api/tryon/{job_id}", headers=headers).get_json()["data"]["job"]
    assert done["status"] == "completed"
    assert done["progress"] == 100

    with app.app_context():
        db_job = db.session.get(TryOnJob, job_id)
        upload_root = Path(app.config["UPLOAD_FOLDER"])
        disk_paths = [
            upload_root / db_job.output_storage_path,
            upload_root / db_job.mask_storage_path,
        ]
        assert all(p.is_file() for p in disk_paths)

    delete_resp = client.delete(f"/api/tryon/{job_id}", headers=headers)
    assert delete_resp.status_code == 200
    assert client.get(f"/api/tryon/{job_id}", headers=headers).status_code == 404
    assert all(not p.exists() for p in disk_paths)


def test_multiple_queued_jobs_run_serially_without_duplicates_and_list_history(
    client, app
):
    headers = _create_user_and_headers(
        client, username="queue_user", email="queue@wearify.ai"
    )
    photo_id = _upload_demo_photo(client, headers)
    garment_id = _upload_demo_garment(client, headers)

    concurrency_lock = threading.Lock()
    state = {"active": 0, "max_active": 0, "executions": 0}

    class _SerializedMockAdapter(MockVTONAdapter):
        def generate(self, request, progress_callback=None):
            with concurrency_lock:
                state["active"] += 1
                state["executions"] += 1
                state["max_active"] = max(state["max_active"], state["active"])
            try:
                time.sleep(0.04)
                return super().generate(request, progress_callback=progress_callback)
            finally:
                with concurrency_lock:
                    state["active"] -= 1

    app.extensions["tryon_adapter_factory"] = lambda _p, _j: _SerializedMockAdapter()

    try:
        job_ids = []
        for idx in range(3):
            resp = client.post(
                "/api/tryon",
                headers=headers,
                json={"photo_id": photo_id, "garment_id": garment_id, "seed": idx + 1},
            )
            assert resp.status_code == 202
            job_ids.append(resp.get_json()["data"]["job"]["id"])

        # Attempting duplicate enqueue for same job ID must not trigger extra execution
        with app.app_context():
            enqueue_tryon_job(job_ids[-1])

        wait_for_pending_tryon_jobs(timeout=15.0)
    finally:
        app.extensions.pop("tryon_adapter_factory", None)

    assert state["max_active"] == 1
    assert state["executions"] == 3

    history_resp = client.get("/api/tryon/history", headers=headers)
    assert history_resp.status_code == 200
    history_data = history_resp.get_json()["data"]
    assert history_data["summary"]["total_count"] == 3
    assert history_data["summary"]["counts_by_status"]["completed"] == 3
    assert [item["id"] for item in history_data["jobs"]] == list(reversed(job_ids))

    filtered = client.get("/api/tryon/history?status=completed&limit=2", headers=headers)
    assert filtered.status_code == 200
    assert len(filtered.get_json()["data"]["jobs"]) == 2

    bad_filter = client.get("/api/tryon/history?status=unknown", headers=headers)
    assert bad_filter.status_code == 400
    assert bad_filter.get_json()["error"]["code"] == "invalid_status"


def test_failed_job_records_error_cleans_partial_files_and_worker_recovers(
    client, app
):
    headers = _create_user_and_headers(
        client, username="fail_user", email="fail@wearify.ai"
    )
    photo_id = _upload_demo_photo(client, headers)
    garment_id = _upload_demo_garment(client, headers)

    app.extensions["tryon_adapter_factory"] = lambda _p, _j: MockVTONAdapter(
        fail_message="Simulated MPS out-of-memory error during UNet pass."
    )

    fail_submit = client.post(
        "/api/tryon",
        headers=headers,
        json={"photo_id": photo_id, "garment_id": garment_id},
    )
    assert fail_submit.status_code == 202
    failed_id = fail_submit.get_json()["data"]["job"]["id"]
    wait_for_pending_tryon_jobs(timeout=15.0)

    failed_detail = client.get(f"/api/tryon/{failed_id}", headers=headers).get_json()[
        "data"
    ]["job"]
    assert failed_detail["status"] == "failed"
    assert "Simulated MPS out-of-memory" in failed_detail["error_message"]
    assert failed_detail["completed_at"] is not None
    assert failed_detail["result_url"] is None
    assert (
        client.get(f"/api/tryon/{failed_id}/result", headers=headers).status_code == 409
    )

    # Confirm no partial mask/output files remained inside tryons/
    user_tryons_dir = Path(app.config["UPLOAD_FOLDER"]) / "users"
    leaked_files = list(user_tryons_dir.glob("*/tryons/*"))
    assert leaked_files == []

    # Worker must remain alive and complete subsequent jobs after restoring healthy provider
    app.extensions.pop("tryon_adapter_factory", None)
    ok_submit = client.post(
        "/api/tryon",
        headers=headers,
        json={"photo_id": photo_id, "garment_id": garment_id},
    )
    assert ok_submit.status_code == 202
    ok_id = ok_submit.get_json()["data"]["job"]["id"]
    wait_for_pending_tryon_jobs(timeout=15.0)

    ok_detail = client.get(f"/api/tryon/{ok_id}", headers=headers).get_json()["data"][
        "job"
    ]
    assert ok_detail["status"] == "completed"

    # Failed jobs are eligible for deletion
    del_failed = client.delete(f"/api/tryon/{failed_id}", headers=headers)
    assert del_failed.status_code == 200


def test_cross_user_isolation_ownership_and_parameter_validation(client, app):
    owner_headers = _create_user_and_headers(
        client, username="alice_tryon", email="alice.t@wearify.ai"
    )
    other_headers = _create_user_and_headers(
        client, username="bob_tryon", email="bob.t@wearify.ai"
    )

    alice_photo_id = _upload_demo_photo(client, owner_headers)
    alice_garment_id = _upload_demo_garment(client, owner_headers, category="Jackets")
    bob_photo_id = _upload_demo_photo(client, other_headers)
    bob_upper_photo_id = _upload_demo_photo(
        client, other_headers, category="upper_body"
    )
    bob_jeans_id = _upload_demo_garment(client, other_headers, category="Jeans")

    # Bob cannot submit using Alice's photo or garment
    cross_photo = client.post(
        "/api/tryon",
        headers=other_headers,
        json={"photo_id": alice_photo_id, "garment_id": bob_jeans_id},
    )
    assert cross_photo.status_code == 404

    cross_garment = client.post(
        "/api/tryon",
        headers=other_headers,
        json={"photo_id": bob_photo_id, "garment_id": alice_garment_id},
    )
    assert cross_garment.status_code == 404

    # Parameter validation & compatibility checks
    bad_dims = client.post(
        "/api/tryon",
        headers=other_headers,
        json={"photo_id": bob_photo_id, "garment_id": bob_jeans_id, "width": 500},
    )
    assert bad_dims.status_code == 400
    assert bad_dims.get_json()["error"]["code"] == "validation_error"

    incompat = client.post(
        "/api/tryon",
        headers=other_headers,
        json={"photo_id": bob_upper_photo_id, "garment_id": bob_jeans_id},
    )
    assert incompat.status_code == 400
    assert incompat.get_json()["error"]["code"] == "incompatible_photo_category"

    hosted = client.post(
        "/api/tryon",
        headers=other_headers,
        json={
            "photo_id": bob_photo_id,
            "garment_id": bob_jeans_id,
            "provider": "hosted",
        },
    )
    assert hosted.status_code == 501
    assert hosted.get_json()["error"]["code"] == "hosted_provider_not_configured"

    # Alice runs a real mock job; Bob cannot inspect, download, list, or delete it
    submit = client.post(
        "/api/tryon",
        headers=owner_headers,
        json={"photo_id": alice_photo_id, "garment_id": alice_garment_id},
    )
    assert submit.status_code == 202
    alice_job_id = submit.get_json()["data"]["job"]["id"]
    wait_for_pending_tryon_jobs(timeout=15.0)

    assert client.get(f"/api/tryon/{alice_job_id}", headers=other_headers).status_code == 404
    assert (
        client.get(f"/api/tryon/{alice_job_id}/result", headers=other_headers).status_code
        == 404
    )
    assert (
        client.delete(f"/api/tryon/{alice_job_id}", headers=other_headers).status_code
        == 404
    )

    bob_history = client.get("/api/tryon/history", headers=other_headers)
    assert bob_history.status_code == 200
    assert bob_history.get_json()["data"]["jobs"] == []

    # Path traversal defense on stored output_storage_path
    with app.app_context():
        db_job = db.session.get(TryOnJob, alice_job_id)
        db_job.output_storage_path = "../../etc/passwd"
        db.session.commit()

    traversal = client.get(f"/api/tryon/{alice_job_id}/result", headers=owner_headers)
    assert traversal.status_code == 404
    assert traversal.get_json()["error"]["code"] == "tryon_result_not_found"


def test_startup_reconciles_interrupted_jobs_and_provider_abstraction(app):
    with app.app_context():
        user = User(username="boot_user", email="boot@wearify.ai", password_hash="x")
        db.session.add(user)
        db.session.flush()

        stale = TryOnJob(
            user_id=user.id,
            provider="local_catvton",
            tryon_region="upper_body",
            status="processing",
            progress=40,
        )
        db.session.add(stale)
        db.session.commit()
        stale_id = stale.id

        reconciled = reconcile_interrupted_tryon_jobs()
        assert reconciled >= 1
        updated = db.session.get(TryOnJob, stale_id)
        assert updated.status == "failed"
        assert updated.error_code == "worker_interrupted"
        assert updated.completed_at is not None

        # Verify all 3 provider configurations conform cleanly to VTONModelAdapter
        mock_adapter = resolve_vton_adapter("mock", app.config)
        local_adapter = resolve_vton_adapter("local_catvton", app.config)
        hosted_adapter = resolve_vton_adapter("hosted", app.config)
        assert isinstance(mock_adapter, VTONModelAdapter)
        assert isinstance(local_adapter, VTONModelAdapter)
        assert isinstance(hosted_adapter, VTONModelAdapter)
        assert isinstance(hosted_adapter, HostedVTONAdapter)
        with pytest.raises(HostedProviderNotConfiguredError):
            hosted_adapter.load()


def test_production_disallows_mock_provider_and_history_records_complete_metadata(client, app, monkeypatch):
    from app import create_app

    monkeypatch.setenv("SECRET_KEY", "x" * 32)
    monkeypatch.setenv("JWT_SECRET_KEY", "y" * 32)
    monkeypatch.setenv("DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("CORS_ORIGINS", "http://localhost:5173")
    monkeypatch.setenv("VTON_PROVIDER", "mock")
    with pytest.raises(RuntimeError, match="VTON_PROVIDER='mock'"):
        create_app(env_name="production")

    headers = _create_user_and_headers(client, username="prod_guard", email="prod@wearify.ai")
    photo_id = _upload_demo_photo(client, headers)
    garment_id = _upload_demo_garment(client, headers, category="Jackets")

    # Simulate production runtime where request attempts provider="mock"
    app.config["ENV_NAME"] = "production"
    mock_rejected = client.post(
        "/api/tryon",
        headers=headers,
        json={"photo_id": photo_id, "garment_id": garment_id, "provider": "mock"},
    )
    assert mock_rejected.status_code == 400
    assert mock_rejected.get_json()["error"]["code"] == "mock_disabled_in_production"

    app.config["ENV_NAME"] = "testing"
    bad_region = client.post(
        "/api/tryon",
        headers=headers,
        json={"photo_id": photo_id, "garment_id": garment_id, "tryon_region": "shoes"},
    )
    assert bad_region.status_code == 400

    # Verify quality presets (14 draft, 20 balanced, 28 detail), tryon_region override, and enriched history metadata
    submit = client.post(
        "/api/tryon",
        headers=headers,
        json={
            "photo_id": photo_id,
            "garment_id": garment_id,
            "tryon_region": "dresses",
            "num_inference_steps": 14,
            "seed": 7,
        },
    )
    assert submit.status_code == 202, submit.get_json()
    job_id = submit.get_json()["data"]["job"]["id"]
    wait_for_pending_tryon_jobs(timeout=15.0)

    hist = client.get("/api/tryon/history", headers=headers)
    assert hist.status_code == 200
    payload = hist.get_json()["data"]
    assert payload["summary"]["allow_mock_provider"] is True
    job = next(item for item in payload["jobs"] if item["id"] == job_id)
    assert job["photo_id"] == photo_id
    assert job["garment_id"] == garment_id
    assert job["person_image_url"] == f"/api/profile/photos/{photo_id}/file"
    assert job["garment_image_url"] == f"/api/garments/{garment_id}/file"
    assert job["garment_category"] == "jackets"
    assert job["garment_name"] == "Test Jackets"
    assert job["tryon_region"] == "dresses"
    assert job["quality_preset"] == "draft"
    assert job["result_url"] == f"/api/tryon/{job_id}/result"
    assert job["status"] == "completed"
    assert job["created_at"] is not None
