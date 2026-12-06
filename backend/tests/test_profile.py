from io import BytesIO
import os
from pathlib import Path
import secrets
import numpy as np
from PIL import Image
import pytest

from app import create_app
from app.extensions import db
from app.models import UserPhoto
from app.services.storage_service import resolve_safe_storage_path


def _create_user_and_headers(
    client,
    username="Alex Rivera",
    email="alex@example.com",
    password="StrongPassword123!",
):
    response = client.post(
        "/api/auth/register",
        json={"username": username, "email": email, "password": password},
    )
    assert response.status_code == 201
    token = response.get_json()["data"]["access_token"]
    return {"Authorization": f"Bearer {token}"}


DEMO_DIR = Path(__file__).resolve().parents[2] / "frontend" / "src" / "assets" / "demo"


def _load_demo_image_bytes(filename: str) -> bytes:
    path = DEMO_DIR / filename
    if not path.is_file():
        pytest.skip(f"Demo image '{filename}' is not present")
    return path.read_bytes()


def _make_dim_cropped_person_bytes() -> bytes:
    """Create a dark, low-resolution landscape crop of a real person photo to test soft warnings."""
    path = DEMO_DIR / "profile-photo.jpg"
    if not path.is_file():
        pytest.skip("Demo image 'profile-photo.jpg' is not present")

    with Image.open(path) as img:
        w, h = img.size
        # Upper-body landscape crop (640x480) darkened to trigger resolution, portrait, and lighting tips
        crop = img.crop((0, 0, w, int(h * 0.56))).resize((640, 480))
        arr = (np.asarray(crop, dtype=np.float32) * 0.22).astype(np.uint8)
        dark_img = Image.fromarray(arr)
        buf = BytesIO()
        dark_img.save(buf, format="JPEG", quality=88)
        return buf.getvalue()


def _make_resized_person_bytes(width: int = 300, height: int = 400) -> bytes:
    path = DEMO_DIR / "profile-photo.jpg"
    if not path.is_file():
        pytest.skip("Demo image 'profile-photo.jpg' is not present")

    with Image.open(path) as img:
        resized = img.resize((width, height))
        buf = BytesIO()
        resized.save(buf, format="JPEG", quality=85)
        return buf.getvalue()


def test_profile_requires_authentication(client):
    assert client.get("/api/profile").status_code == 401
    assert client.patch("/api/profile", json={"username": "New"}).status_code == 401
    assert client.get("/api/profile/photos").status_code == 401


def test_get_and_update_profile(client):
    headers = _create_user_and_headers(client, username="Maya Lin", email="maya@example.com")
    _create_user_and_headers(client, username="Other", email="taken@example.com")

    get_res = client.get("/api/profile", headers=headers)
    assert get_res.status_code == 200
    body = get_res.get_json()["data"]
    assert body["user"]["username"] == "Maya Lin"
    assert body["user"]["email"] == "maya@example.com"
    assert body["user"]["created_at"] is not None
    assert body["photo_summary"]["total_count"] == 0

    update_res = client.patch(
        "/api/profile",
        headers=headers,
        json={
            "username": "Maya Chen",
            "bio": "Tailored outerwear and minimalist silhouettes.",
        },
    )
    assert update_res.status_code == 200
    updated_user = update_res.get_json()["data"]["user"]
    assert updated_user["username"] == "Maya Chen"
    assert updated_user["bio"] == "Tailored outerwear and minimalist silhouettes."

    dup_email_res = client.patch(
        "/api/profile",
        headers=headers,
        json={"email": "TAKEN@example.com"},
    )
    assert dup_email_res.status_code == 409


def test_avatar_upload_serve_and_delete(client):
    headers = _create_user_and_headers(client, email="avatar@example.com")
    img = Image.new("RGB", (500, 500), color=(210, 210, 210))
    buf = BytesIO()
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    upload_res = client.post(
        "/api/profile/avatar",
        headers=headers,
        data={"image": (BytesIO(img_bytes), "avatar.png")},
        content_type="multipart/form-data",
    )
    assert upload_res.status_code == 200
    user_data = upload_res.get_json()["data"]["user"]
    assert user_data["profile_image_url"].startswith("/api/profile/avatar/file")

    # Protected avatar endpoint requires auth
    assert client.get("/api/profile/avatar/file").status_code == 401
    serve_res = client.get("/api/profile/avatar/file", headers=headers)
    assert serve_res.status_code == 200
    assert serve_res.data

    del_res = client.delete("/api/profile/avatar", headers=headers)
    assert del_res.status_code == 200
    assert del_res.get_json()["data"]["user"]["profile_image_url"] is None


def test_upload_valid_full_body_photo_and_quality_report(app, client):
    headers = _create_user_and_headers(client, email="photo@example.com")
    img_bytes = _load_demo_image_bytes("profile-photo.jpg")

    res = client.post(
        "/api/profile/photos",
        headers=headers,
        data={
            "category": "full_body_front",
            "image": (BytesIO(img_bytes), "../../../client_hack_name.jpg"),
        },
        content_type="multipart/form-data",
    )
    assert res.status_code == 201
    data = res.get_json()["data"]
    photo = data["photo"]

    assert photo["category"] == "full_body_front"
    assert photo["is_primary"] is True
    assert photo["width"] == 896
    assert photo["height"] == 1200
    assert photo["validation_report"]["basic_checks"]["meets_min_resolution"] is True
    assert photo["validation_report"]["basic_checks"]["is_blurry"] is False
    assert photo["validation_report"]["basic_checks"]["is_too_dark"] is False
    assert photo["validation_report"]["human_body_analysis"]["analysis_method"] == "mediapipe_pose_landmarker"
    assert photo["validation_report"]["human_body_analysis"]["landmark_visibility"]["visible_count"] == 12
    assert photo["validation_report"]["human_body_analysis"]["framing_classification"] == "full_body"
    assert photo["preprocessing_metadata"]["pose_estimation_pending"] is False
    assert photo["preprocessing_metadata"]["compatible_models"] == ["idm_vton", "catvton"]
    assert "storage_path" not in photo

    # Verify stored file never used client traversal filename
    with app.app_context():
        db_photo = db.session.get(UserPhoto, photo["id"])
        assert "client_hack_name" not in db_photo.storage_path
        abs_path = resolve_safe_storage_path(db_photo.storage_path)
        assert os.path.isfile(abs_path)


def test_soft_quality_warnings_return_actionable_feedback(client):
    headers = _create_user_and_headers(client, email="warn@example.com")
    # Landscape, below 768x1024, dark, and cropped to upper body
    low_res_dark = _make_dim_cropped_person_bytes()

    res = client.post(
        "/api/profile/photos",
        headers=headers,
        data={
            "category": "full_body_front",
            "image": (BytesIO(low_res_dark), "dim_landscape.jpg"),
        },
        content_type="multipart/form-data",
    )
    assert res.status_code == 201
    report = res.get_json()["data"]["validation_report"]
    assert report["status"] == "warning"
    assert report["basic_checks"]["meets_min_resolution"] is False
    assert report["basic_checks"]["is_portrait"] is False
    assert report["basic_checks"]["is_too_dark"] is True
    assert report["human_body_analysis"]["framing_classification"] != "full_body"
    assert len(report["feedback"]) >= 4


def test_garment_only_upload_rejected_for_body_analysis(app, client):
    headers = _create_user_and_headers(client, email="garment_reject@example.com")
    garment_bytes = _load_demo_image_bytes("garment-photo.jpg")

    res = client.post(
        "/api/profile/photos",
        headers=headers,
        data={
            "category": "full_body_front",
            "image": (BytesIO(garment_bytes), "garment.jpg"),
        },
        content_type="multipart/form-data",
    )
    assert res.status_code == 400
    body = res.get_json()
    assert body["status"] == "error"
    assert body["error"]["code"] == "unsuitable_for_body_analysis"
    assert body["error"]["details"]["pose_analysis"]["person_detected"] is False

    with app.app_context():
        assert db.session.scalar(db.select(db.func.count(UserPhoto.id))) == 0


def test_invalid_file_uploads_rejected(client):
    headers = _create_user_and_headers(client, email="invalid@example.com")

    # 1. Fake image bytes with .jpg extension
    spoofed = client.post(
        "/api/profile/photos",
        headers=headers,
        data={
            "category": "full_body_front",
            "image": (BytesIO(b"not really an image payload"), "spoof.jpg"),
        },
        content_type="multipart/form-data",
    )
    assert spoofed.status_code == 400
    assert spoofed.get_json()["error"]["code"] == "invalid_image_content"

    # 2. Disallowed extension
    bad_ext = client.post(
        "/api/profile/photos",
        headers=headers,
        data={
            "category": "full_body_front",
            "image": (BytesIO(b"plain text"), "notes.txt"),
        },
        content_type="multipart/form-data",
    )
    assert bad_ext.status_code == 400
    assert bad_ext.get_json()["error"]["code"] == "unsupported_file_type"

    # 3. Invalid category
    valid_bytes = _load_demo_image_bytes("profile-photo.jpg")
    bad_cat = client.post(
        "/api/profile/photos",
        headers=headers,
        data={
            "category": "shoes_only",
            "image": (BytesIO(valid_bytes), "photo.jpg"),
        },
        content_type="multipart/form-data",
    )
    assert bad_cat.status_code == 400


def test_file_size_and_upload_count_limits(tmp_path):
    app = create_app(
        env_name="testing",
        config_overrides={
            "SECRET_KEY": secrets.token_hex(32),
            "JWT_SECRET_KEY": secrets.token_hex(32),
            "SQLALCHEMY_DATABASE_URI": f"sqlite:///{tmp_path / 'limit_test.db'}",
            "UPLOAD_FOLDER": str(tmp_path / "uploads"),
            "MAX_IMAGE_UPLOAD_BYTES": 2048,
            "MAX_USER_PHOTOS": 1,
        },
    )
    with app.app_context():
        db.create_all()
        client = app.test_client()
        headers = _create_user_and_headers(client, email="limits@example.com")

        big_bytes = _load_demo_image_bytes("profile-photo.jpg")
        assert len(big_bytes) > 2048
        too_big = client.post(
            "/api/profile/photos",
            headers=headers,
            data={
                "category": "full_body_front",
                "image": (BytesIO(big_bytes), "big.jpg"),
            },
            content_type="multipart/form-data",
        )
        assert too_big.status_code == 413

        # Temporarily bump limit to save 1 small image, then verify max_user_photos=1
        app.config["MAX_IMAGE_UPLOAD_BYTES"] = 500000
        app.config["MAX_CONTENT_LENGTH"] = 500000
        small_bytes = _make_resized_person_bytes(width=300, height=400)
        first = client.post(
            "/api/profile/photos",
            headers=headers,
            data={
                "category": "upper_body",
                "image": (BytesIO(small_bytes), "first.jpg"),
            },
            content_type="multipart/form-data",
        )
        assert first.status_code == 201

        second = client.post(
            "/api/profile/photos",
            headers=headers,
            data={
                "category": "upper_body",
                "image": (BytesIO(small_bytes), "second.jpg"),
            },
            content_type="multipart/form-data",
        )
        assert second.status_code == 400
        assert second.get_json()["error"]["code"] == "upload_limit_reached"


def test_ownership_isolation_primary_selection_and_deletion(app, client):
    owner_headers = _create_user_and_headers(client, username="Owner", email="owner@example.com")
    other_headers = _create_user_and_headers(client, username="Other", email="other@example.com")

    img1 = _load_demo_image_bytes("profile-photo.jpg")
    img2 = _load_demo_image_bytes("tryon-result.jpg")
    img_side = _load_demo_image_bytes("profile-photo.jpg")

    r1 = client.post(
        "/api/profile/photos",
        headers=owner_headers,
        data={"category": "full_body_front", "image": (BytesIO(img1), "front1.jpg")},
        content_type="multipart/form-data",
    )
    r2 = client.post(
        "/api/profile/photos",
        headers=owner_headers,
        data={"category": "full_body_front", "image": (BytesIO(img2), "front2.jpg")},
        content_type="multipart/form-data",
    )
    r_side = client.post(
        "/api/profile/photos",
        headers=owner_headers,
        data={"category": "side_angled", "image": (BytesIO(img_side), "side.jpg")},
        content_type="multipart/form-data",
    )
    assert r1.status_code == 201 and r2.status_code == 201 and r_side.status_code == 201

    id1 = r1.get_json()["data"]["photo"]["id"]
    id2 = r2.get_json()["data"]["photo"]["id"]
    id_side = r_side.get_json()["data"]["photo"]["id"]

    # Other user cannot list, view file, set primary, or delete owner's photos
    assert len(client.get("/api/profile/photos", headers=other_headers).get_json()["data"]["photos"]) == 0
    assert client.get(f"/api/profile/photos/{id1}/file").status_code == 401
    assert client.get(f"/api/profile/photos/{id1}/file", headers=other_headers).status_code == 404
    assert client.patch(f"/api/profile/photos/{id2}/primary", headers=other_headers).status_code == 404
    assert client.delete(f"/api/profile/photos/{id1}", headers=other_headers).status_code == 404

    # Owner can view their own photo bytes
    file_res = client.get(f"/api/profile/photos/{id1}/file", headers=owner_headers)
    assert file_res.status_code == 200
    assert file_res.data

    # Non-full-body cannot be set as primary
    side_primary_res = client.patch(
        f"/api/profile/photos/{id_side}/primary",
        headers=owner_headers,
    )
    assert side_primary_res.status_code == 400
    assert side_primary_res.get_json()["error"]["code"] == "invalid_primary_category"

    # Switch primary to photo 2
    switch_res = client.patch(
        f"/api/profile/photos/{id2}/primary",
        headers=owner_headers,
    )
    assert switch_res.status_code == 200
    assert switch_res.get_json()["data"]["photo"]["is_primary"] is True

    listing = client.get("/api/profile/photos", headers=owner_headers).get_json()["data"]["photos"]
    primary_ids = [p["id"] for p in listing if p["is_primary"]]
    assert primary_ids == [id2]

    # Delete photo 1 and verify file on disk is removed
    with app.app_context():
        p1_storage = db.session.get(UserPhoto, id1).storage_path
        p1_abs = resolve_safe_storage_path(p1_storage)
        assert os.path.isfile(p1_abs)

    del_res = client.delete(f"/api/profile/photos/{id1}", headers=owner_headers)
    assert del_res.status_code == 200
    assert not os.path.exists(p1_abs)
    assert client.get(f"/api/profile/photos/{id1}/file", headers=owner_headers).status_code == 404


def test_storage_service_blocks_path_traversal(app):
    with app.app_context():
        with pytest.raises(ValueError):
            resolve_safe_storage_path("../../etc/passwd")
        with pytest.raises(ValueError):
            resolve_safe_storage_path("/tmp/absolute.jpg")


def test_real_full_body_photo_passes_cv_and_quality_checks(client):
    demo_photo = (
        Path(__file__).resolve().parents[2]
        / "frontend"
        / "src"
        / "assets"
        / "demo"
        / "profile-photo.jpg"
    )
    if not demo_photo.is_file():
        pytest.skip("Demo profile photograph not present in workspace")

    headers = _create_user_and_headers(client, email="realcv@example.com")
    res = client.post(
        "/api/profile/photos",
        headers=headers,
        data={
            "category": "full_body_front",
            "image": (BytesIO(demo_photo.read_bytes()), "profile-photo.jpg"),
        },
        content_type="multipart/form-data",
    )
    assert res.status_code == 201
    report = res.get_json()["data"]["validation_report"]
    assert report["status"] == "passed"
    assert report["human_body_analysis"]["human_detected"] is True
    assert report["human_body_analysis"]["full_body_visibility"] == "full_body"
