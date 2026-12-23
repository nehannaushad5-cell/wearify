from io import BytesIO
import os
from pathlib import Path

from PIL import Image, ImageDraw
import pytest

from app.extensions import db
from app.models import Garment
from app.services.garment_service import wait_for_pending_garment_jobs

DEMO_DIR = (
    Path(__file__).resolve().parents[2] / "frontend" / "src" / "assets" / "demo"
)
DEMO_GARMENT_IMAGE = DEMO_DIR / "garment-photo.jpg"


def _create_user_and_headers(
    client,
    username: str = "wardrobe_owner",
    email: str = "wardrobe@wearify.ai",
    password: str = "Password123",
) -> dict[str, str]:
    resp = client.post(
        "/api/auth/register",
        json={"username": username, "email": email, "password": password},
    )
    assert resp.status_code == 201, resp.get_json()
    token = resp.get_json()["data"]["access_token"]
    return {"Authorization": f"Bearer {token}"}


def _make_garment_png_bytes(
    width: int = 768,
    height: int = 1024,
    garment_color: tuple[int, ...] = (38, 84, 112),
    bg_color: tuple[int, ...] = (242, 240, 236),
    transparent_bg: bool = False,
    add_texture: bool = True,
) -> bytes:
    """Create a realistic flat-lay garment silhouette PNG for deterministic tests."""
    mode = "RGBA" if transparent_bg else "RGB"
    bg = (0, 0, 0, 0) if transparent_bg else bg_color
    fg = (*garment_color[:3], 255) if transparent_bg else garment_color[:3]

    img = Image.new(mode, (width, height), bg)
    draw = ImageDraw.Draw(img)

    # Centered torso/jacket silhouette so foreground ratio is ~30-45%
    x0 = int(width * 0.24)
    x1 = int(width * 0.76)
    y0 = int(height * 0.14)
    y1 = int(height * 0.84)
    draw.rectangle([x0, y0, x1, y1], fill=fg)

    # Sleeves
    draw.polygon(
        [
            (x0, y0 + 20),
            (int(width * 0.10), int(height * 0.44)),
            (int(width * 0.18), int(height * 0.50)),
            (x0, int(height * 0.36)),
        ],
        fill=fg,
    )
    draw.polygon(
        [
            (x1, y0 + 20),
            (int(width * 0.90), int(height * 0.44)),
            (int(width * 0.82), int(height * 0.50)),
            (x1, int(height * 0.36)),
        ],
        fill=fg,
    )

    if add_texture:
        seam_color = (225, 228, 230, 255) if transparent_bg else (225, 228, 230)
        mid_x = width // 2
        draw.line([(mid_x, y0 + 12), (mid_x, y1 - 12)], fill=seam_color, width=3)
        for offset in range(y0 + 30, y1 - 30, 48):
            draw.rectangle(
                [x0 + 24, offset, x0 + 64, offset + 18],
                outline=seam_color,
                width=2,
            )

    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_garment_endpoints_require_authentication(client):
    assert client.get("/api/garments").status_code == 401
    assert client.post("/api/garments").status_code == 401
    assert client.get("/api/garments/nonexistent").status_code == 401
    assert client.delete("/api/garments/nonexistent").status_code == 401
    assert client.get("/api/garments/nonexistent/file").status_code == 401
    assert client.get("/api/garments/nonexistent/thumbnail").status_code == 401
    assert client.get("/api/garments/nonexistent/segmented").status_code == 401
    assert client.get("/api/garments/nonexistent/mask").status_code == 401


def test_upload_valid_garment_processes_thumbnail_segmentation_and_skips_pose_estimator(
    client, app, monkeypatch
):
    assert DEMO_GARMENT_IMAGE.exists(), f"Missing demo garment fixture at {DEMO_GARMENT_IMAGE}"

    # Architectural guarantee: garments MUST NOT pass through MediaPipe human pose validation.
    def _forbid_pose(*args, **kwargs):
        raise AssertionError("Human pose validation must never run for garment uploads!")

    monkeypatch.setattr(
        "app.services.image_validation_service.validate_and_normalize_image",
        _forbid_pose,
    )
    monkeypatch.setattr(
        "ai_engine.preprocessing.pose_estimator.MediaPipePoseEstimator.estimate_pose",
        _forbid_pose,
    )
    monkeypatch.setattr(
        "ai_engine.preprocessing.pose_estimator.MediaPipePoseEstimator.estimate_pose_from_bytes",
        _forbid_pose,
    )
    monkeypatch.setattr(
        "ai_engine.preprocessing.pose_estimator.MediaPipePoseEstimator.estimate_pose_from_rgb",
        _forbid_pose,
    )

    headers = _create_user_and_headers(client)

    with open(DEMO_GARMENT_IMAGE, "rb") as fh:
        resp = client.post(
            "/api/garments",
            headers=headers,
            data={
                "category": "Jackets",
                "name": "Charcoal Olive Overshirt",
                "image": (fh, "garment-photo.jpg"),
            },
            content_type="multipart/form-data",
        )

    assert resp.status_code == 201, resp.get_json()
    payload = resp.get_json()["data"]
    garment = payload["garment"]
    report = payload["validation_report"]

    assert garment["name"] == "Charcoal Olive Overshirt"
    assert garment["category"] == "jackets"
    assert garment["category_label"] == "Jackets"
    assert garment["tryon_region"] == "upper_body"
    assert garment["validation_status"] == "passed"
    assert garment["processing_status"] == "completed"
    assert garment["width"] == 896
    assert garment["height"] == 1200
    assert "storage_path" not in garment
    assert "thumbnail_storage_path" not in garment
    assert "segmented_storage_path" not in garment
    assert "mask_storage_path" not in garment

    assert report["status"] == "passed"
    assert report["basic_checks"]["meets_min_resolution"] is True
    assert report["basic_checks"]["is_good_aspect"] is True

    seg_meta = garment["segmentation_metadata"]
    assert seg_meta is not None
    assert seg_meta["segmentation_method"] in {"opencv_grabcut_lab", "otsu_fallback"}
    assert 0.05 <= seg_meta["foreground_coverage"] <= 0.95
    assert len(seg_meta["dominant_colors"]) >= 1
    assert seg_meta["tryon_region"] == "upper_body"

    garment_id = garment["id"]
    with app.app_context():
        db_garment = db.session.get(Garment, garment_id)
        assert db_garment is not None
        upload_root = Path(app.config["UPLOAD_FOLDER"])
        for rel in (
            db_garment.storage_path,
            db_garment.thumbnail_storage_path,
            db_garment.segmented_storage_path,
            db_garment.mask_storage_path,
        ):
            assert rel is not None
            assert (upload_root / rel).is_file(), f"Missing garment asset: {rel}"

    # Verify private serving of all 4 variants
    for suffix, expected_mime in [
        ("file", "image/jpeg"),
        ("thumbnail", "image/webp"),
        ("segmented", "image/png"),
        ("mask", "image/png"),
    ]:
        asset_resp = client.get(f"/api/garments/{garment_id}/{suffix}", headers=headers)
        assert asset_resp.status_code == 200
        assert asset_resp.mimetype == expected_mime
        assert asset_resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert "private" in asset_resp.headers.get("Cache-Control", "")

        with Image.open(BytesIO(asset_resp.data)) as img:
            if suffix == "thumbnail":
                assert img.format == "WEBP"
                assert img.width <= 420 and img.height <= 560
            elif suffix == "segmented":
                assert img.format == "PNG"
                assert img.mode == "RGBA"
            elif suffix == "mask":
                assert img.format == "PNG"


def test_all_six_garment_categories_and_filtering(client):
    headers = _create_user_and_headers(client, username="cat_user", email="cat@wearify.ai")
    png_bytes = _make_garment_png_bytes(width=640, height=840)

    categories = [
        ("T-Shirts", "t_shirts", "upper_body"),
        ("Shirts", "shirts", "upper_body"),
        ("Trousers", "trousers", "lower_body"),
        ("Jeans", "jeans", "lower_body"),
        ("Dresses", "dresses", "dresses"),
        ("Jackets", "jackets", "upper_body"),
    ]

    for label, expected_key, expected_region in categories:
        resp = client.post(
            "/api/garments",
            headers=headers,
            data={
                "category": label,
                "name": f"Test {label}",
                "image": (BytesIO(png_bytes), f"{expected_key}.png"),
            },
            content_type="multipart/form-data",
        )
        assert resp.status_code == 201, resp.get_json()
        garment = resp.get_json()["data"]["garment"]
        assert garment["category"] == expected_key
        assert garment["category_label"] == label
        assert garment["tryon_region"] == expected_region

    list_resp = client.get("/api/garments", headers=headers)
    assert list_resp.status_code == 200
    summary = list_resp.get_json()["data"]["garment_summary"]
    assert summary["total_count"] == 6
    assert summary["counts_by_category"] == {
        "t_shirts": 1,
        "shirts": 1,
        "trousers": 1,
        "jeans": 1,
        "dresses": 1,
        "jackets": 1,
    }

    filtered = client.get("/api/garments?category=Jeans", headers=headers)
    assert filtered.status_code == 200
    filtered_items = filtered.get_json()["data"]["garments"]
    assert len(filtered_items) == 1
    assert filtered_items[0]["category"] == "jeans"

    invalid_filter = client.get("/api/garments?category=Shoes", headers=headers)
    assert invalid_filter.status_code == 400
    assert invalid_filter.get_json()["error"]["code"] == "invalid_category"


def test_rgba_cutout_png_preserves_alpha_channel(client):
    headers = _create_user_and_headers(client, username="rgba_user", email="rgba@wearify.ai")
    rgba_bytes = _make_garment_png_bytes(
        width=600,
        height=780,
        transparent_bg=True,
    )

    resp = client.post(
        "/api/garments",
        headers=headers,
        data={
            "category": "T-Shirts",
            "name": "Transparent Cutout Tee",
            "image": (BytesIO(rgba_bytes), "cutout.png"),
        },
        content_type="multipart/form-data",
    )
    assert resp.status_code == 201, resp.get_json()
    garment = resp.get_json()["data"]["garment"]
    assert garment["segmentation_metadata"]["segmentation_method"] == "alpha_channel_preserved"


def test_soft_quality_warnings_on_low_res_dark_and_wide_garment(client):
    headers = _create_user_and_headers(client, username="warn_user", email="warn@wearify.ai")
    # Meets hard floor (>=200x200), but triggers soft warnings for <512px, wide aspect (>1.45), and dark exposure
    dark_low_res = _make_garment_png_bytes(
        width=360,
        height=220,
        garment_color=(18, 20, 22),
        bg_color=(24, 24, 26),
        add_texture=False,
    )

    resp = client.post(
        "/api/garments",
        headers=headers,
        data={
            "category": "Shirts",
            "image": (BytesIO(dark_low_res), "dark_shirt.png"),
        },
        content_type="multipart/form-data",
    )
    assert resp.status_code == 201, resp.get_json()
    data = resp.get_json()["data"]
    assert data["garment"]["validation_status"] == "warning"
    report = data["validation_report"]
    assert report["status"] == "warning"
    assert len(report["feedback"]) >= 2
    assert report["basic_checks"]["meets_min_resolution"] is False
    assert report["basic_checks"]["is_good_aspect"] is False
    assert report["basic_checks"]["is_too_dark"] is True


def test_garment_upload_rejects_invalid_inputs_and_enforces_limits(client, app):
    headers = _create_user_and_headers(client, username="bad_user", email="bad@wearify.ai")
    valid_bytes = _make_garment_png_bytes(width=600, height=760)

    # 1. Invalid category
    bad_cat = client.post(
        "/api/garments",
        headers=headers,
        data={"category": "Sneakers", "image": (BytesIO(valid_bytes), "shoe.png")},
        content_type="multipart/form-data",
    )
    assert bad_cat.status_code == 400
    assert bad_cat.get_json()["error"]["code"] == "validation_error"

    # 2. Missing category
    missing_cat = client.post(
        "/api/garments",
        headers=headers,
        data={"image": (BytesIO(valid_bytes), "shirt.png")},
        content_type="multipart/form-data",
    )
    assert missing_cat.status_code == 400
    assert missing_cat.get_json()["error"]["code"] == "validation_error"

    # 3. Missing file
    missing_file = client.post(
        "/api/garments",
        headers=headers,
        data={"category": "Dresses"},
        content_type="multipart/form-data",
    )
    assert missing_file.status_code == 400
    assert missing_file.get_json()["error"]["code"] == "missing_file"

    # 4. Unsupported extension
    bad_ext = client.post(
        "/api/garments",
        headers=headers,
        data={"category": "Jackets", "image": (BytesIO(b"hello world"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert bad_ext.status_code == 400
    assert bad_ext.get_json()["error"]["code"] == "unsupported_file_type"

    # 5. Spoofed image bytes with valid extension
    spoofed = client.post(
        "/api/garments",
        headers=headers,
        data={
            "category": "Jackets",
            "image": (BytesIO(b"definitely-not-a-valid-jpeg"), "fake.jpg"),
        },
        content_type="multipart/form-data",
    )
    assert spoofed.status_code == 400
    assert spoofed.get_json()["error"]["code"] == "invalid_image_content"

    # 6. Below hard minimum dimension (200x200)
    tiny_img = Image.new("RGB", (140, 140), (120, 120, 120))
    tiny_buf = BytesIO()
    tiny_img.save(tiny_buf, format="PNG")
    too_small = client.post(
        "/api/garments",
        headers=headers,
        data={"category": "Trousers", "image": (BytesIO(tiny_buf.getvalue()), "tiny.png")},
        content_type="multipart/form-data",
    )
    assert too_small.status_code == 400
    assert too_small.get_json()["error"]["code"] == "image_too_small"

    # 7. Large high-resolution garment image (1600x2100) still succeeds cleanly
    large_valid = _make_garment_png_bytes(width=1600, height=2100)
    large_resp = client.post(
        "/api/garments",
        headers=headers,
        data={
            "category": "Dresses",
            "name": "High Res Dress",
            "image": (BytesIO(large_valid), "dress_hi.png"),
        },
        content_type="multipart/form-data",
    )
    assert large_resp.status_code == 201, large_resp.get_json()
    assert large_resp.get_json()["data"]["garment"]["width"] == 1600

    # 8. Oversized byte payload triggers 413 file_too_large
    original_max_bytes = app.config["MAX_IMAGE_UPLOAD_BYTES"]
    app.config["MAX_IMAGE_UPLOAD_BYTES"] = 4096
    try:
        too_large = client.post(
            "/api/garments",
            headers=headers,
            data={"category": "Jackets", "image": (BytesIO(valid_bytes), "big.png")},
            content_type="multipart/form-data",
        )
        assert too_large.status_code == 413
        assert too_large.get_json()["error"]["code"] == "file_too_large"
    finally:
        app.config["MAX_IMAGE_UPLOAD_BYTES"] = original_max_bytes

    # 9. Wardrobe limit enforcement (user already has 1 saved garment)
    original_limit = app.config["MAX_USER_GARMENTS"]
    app.config["MAX_USER_GARMENTS"] = 1
    try:
        limit_resp = client.post(
            "/api/garments",
            headers=headers,
            data={"category": "Shirts", "image": (BytesIO(valid_bytes), "second.png")},
            content_type="multipart/form-data",
        )
        assert limit_resp.status_code == 400
        assert limit_resp.get_json()["error"]["code"] == "upload_limit_reached"
    finally:
        app.config["MAX_USER_GARMENTS"] = original_limit


def test_garment_user_ownership_isolation(client):
    owner_headers = _create_user_and_headers(
        client, username="alice_garment", email="alice.g@wearify.ai"
    )
    other_headers = _create_user_and_headers(
        client, username="bob_garment", email="bob.g@wearify.ai"
    )

    png_bytes = _make_garment_png_bytes(width=640, height=820)
    upload = client.post(
        "/api/garments",
        headers=owner_headers,
        data={
            "category": "Jeans",
            "name": "Alice Denim",
            "image": (BytesIO(png_bytes), "jeans.png"),
        },
        content_type="multipart/form-data",
    )
    assert upload.status_code == 201
    garment_id = upload.get_json()["data"]["garment"]["id"]

    # Bob sees empty wardrobe and 404 on every resource owned by Alice
    bob_list = client.get("/api/garments", headers=other_headers)
    assert bob_list.status_code == 200
    assert bob_list.get_json()["data"]["garments"] == []

    assert client.get(f"/api/garments/{garment_id}", headers=other_headers).status_code == 404
    assert client.get(f"/api/garments/{garment_id}/file", headers=other_headers).status_code == 404
    assert (
        client.get(f"/api/garments/{garment_id}/thumbnail", headers=other_headers).status_code
        == 404
    )
    assert (
        client.get(f"/api/garments/{garment_id}/segmented", headers=other_headers).status_code
        == 404
    )
    assert client.get(f"/api/garments/{garment_id}/mask", headers=other_headers).status_code == 404
    assert (
        client.delete(f"/api/garments/{garment_id}", headers=other_headers).status_code == 404
    )

    # Alice still owns and can read her garment
    alice_detail = client.get(f"/api/garments/{garment_id}", headers=owner_headers)
    assert alice_detail.status_code == 200
    assert alice_detail.get_json()["data"]["garment"]["name"] == "Alice Denim"


def test_garment_deletion_cleans_database_and_all_storage_files(client, app):
    headers = _create_user_and_headers(
        client, username="cleanup_user", email="cleanup@wearify.ai"
    )
    png_bytes = _make_garment_png_bytes(width=640, height=820)

    upload = client.post(
        "/api/garments",
        headers=headers,
        data={"category": "Trousers", "image": (BytesIO(png_bytes), "trousers.png")},
        content_type="multipart/form-data",
    )
    assert upload.status_code == 201
    garment_id = upload.get_json()["data"]["garment"]["id"]

    upload_root = Path(app.config["UPLOAD_FOLDER"])
    with app.app_context():
        db_garment = db.session.get(Garment, garment_id)
        assert db_garment is not None
        disk_paths = [
            upload_root / db_garment.storage_path,
            upload_root / db_garment.thumbnail_storage_path,
            upload_root / db_garment.segmented_storage_path,
            upload_root / db_garment.mask_storage_path,
        ]
        assert all(p.is_file() for p in disk_paths)

    delete_resp = client.delete(f"/api/garments/{garment_id}", headers=headers)
    assert delete_resp.status_code == 200

    assert client.get(f"/api/garments/{garment_id}", headers=headers).status_code == 404
    assert all(not os.path.exists(p) for p in disk_paths)

    with app.app_context():
        assert db.session.get(Garment, garment_id) is None


def test_garment_background_processing_pipeline(client, app):
    headers = _create_user_and_headers(
        client, username="async_user", email="async@wearify.ai"
    )

    with open(DEMO_GARMENT_IMAGE, "rb") as fh:
        resp = client.post(
            "/api/garments",
            headers=headers,
            data={
                "category": "Jackets",
                "name": "Async Jacket",
                "process_async": "true",
                "image": (fh, "garment-photo.jpg"),
            },
            content_type="multipart/form-data",
        )

    assert resp.status_code == 202, resp.get_json()
    initial = resp.get_json()["data"]["garment"]
    assert initial["processing_status"] == "processing"
    assert initial["thumbnail_url"] is None
    assert initial["segmented_url"] is None
    garment_id = initial["id"]

    wait_for_pending_garment_jobs(timeout=15.0)

    detail_resp = client.get(f"/api/garments/{garment_id}", headers=headers)
    assert detail_resp.status_code == 200
    completed = detail_resp.get_json()["data"]["garment"]
    assert completed["processing_status"] == "completed"
    assert completed["thumbnail_url"] == f"/api/garments/{garment_id}/thumbnail"
    assert completed["segmented_url"] == f"/api/garments/{garment_id}/segmented"
    assert completed["mask_url"] == f"/api/garments/{garment_id}/mask"
    assert completed["segmentation_metadata"]["dominant_colors"]

    thumb_resp = client.get(completed["thumbnail_url"], headers=headers)
    assert thumb_resp.status_code == 200
    assert thumb_resp.mimetype == "image/webp"


def test_path_traversal_and_invalid_variant_rejected(client, app):
    headers = _create_user_and_headers(
        client, username="sec_user", email="sec@wearify.ai"
    )
    png_bytes = _make_garment_png_bytes(width=600, height=760)
    upload = client.post(
        "/api/garments",
        headers=headers,
        data={"category": "Shirts", "image": (BytesIO(png_bytes), "shirt.png")},
        content_type="multipart/form-data",
    )
    assert upload.status_code == 201
    garment_id = upload.get_json()["data"]["garment"]["id"]

    bad_variant = client.get(
        f"/api/garments/{garment_id}/file?variant=../secret",
        headers=headers,
    )
    assert bad_variant.status_code == 400
    assert bad_variant.get_json()["error"]["code"] == "invalid_variant"

    with app.app_context():
        db_garment = db.session.get(Garment, garment_id)
        db_garment.storage_path = "../../etc/passwd"
        db.session.commit()

    traversal = client.get(f"/api/garments/{garment_id}/file", headers=headers)
    assert traversal.status_code == 404
    assert traversal.get_json()["error"]["code"] == "garment_not_found"


def test_garment_cutout_clears_trapped_sleeve_gap_and_decontaminates_edges():
    from ai_engine.preprocessing.garment_processor import GarmentProcessor

    raw = DEMO_GARMENT_IMAGE.read_bytes()
    res = GarmentProcessor().segment_garment(raw)
    rgba = Image.open(BytesIO(res["segmented_bytes"])).convert("RGBA")
    import numpy as np

    arr = np.array(rgba)
    # Verify enclosed gap between right waist hem & sleeve suppresses bright studio background pixels
    gap_patch = arr[760:830, 635:685]
    bright_opaque = (gap_patch[:, :, 0] > 200) & (gap_patch[:, :, 3] > 127)
    assert int(np.sum(bright_opaque)) <= 40
    # Verify fully transparent pixels carry clean zeroed RGB without off-white studio bleed
    transparent = arr[:, :, 3] == 0
    assert np.all(arr[transparent][:, :3] == 0)


def test_garment_cutout_preserves_white_text_inside_black_chest_graphics():
    import numpy as np
    from ai_engine.preprocessing.garment_processor import GarmentProcessor

    # 1. Dark tee with crisp white chest banner text on white studio backdrop
    width, height = 420, 480
    dark_img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(dark_img)
    draw.rectangle([100, 65, 320, 420], fill=(24, 24, 28))
    draw.polygon([(100, 65), (42, 170), (75, 195), (100, 145)], fill=(24, 24, 28))
    draw.polygon([(320, 65), (378, 170), (345, 195), (320, 145)], fill=(24, 24, 28))
    # Crisp white chest logo block/letters in center chest
    draw.rectangle([165, 170, 255, 192], fill=(255, 255, 255))
    buf_dark = BytesIO()
    dark_img.save(buf_dark, format="PNG")
    res_dark = GarmentProcessor().segment_garment(buf_dark.getvalue())
    arr_dark = np.array(Image.open(BytesIO(res_dark["segmented_bytes"])).convert("RGBA"))
    assert int(np.min(arr_dark[174:188, 170:250, 3])) == 255

    # 2. Light tee with high-contrast black graphic framing white lettering
    light_img = Image.new("RGB", (width, height), (255, 255, 255))
    draw_l = ImageDraw.Draw(light_img)
    draw_l.rectangle([100, 65, 320, 420], fill=(246, 246, 248))
    draw_l.polygon([(100, 65), (42, 170), (75, 195), (100, 145)], fill=(246, 246, 248))
    draw_l.polygon([(320, 65), (378, 170), (345, 195), (320, 145)], fill=(246, 246, 248))
    draw_l.rectangle([140, 150, 280, 210], fill=(12, 12, 12))
    draw_l.rectangle([165, 168, 255, 192], fill=(255, 255, 255))
    buf_light = BytesIO()
    light_img.save(buf_light, format="PNG")
    res_light = GarmentProcessor().segment_garment(buf_light.getvalue())
    arr_light = np.array(Image.open(BytesIO(res_light["segmented_bytes"])).convert("RGBA"))
    assert int(np.min(arr_light[172:188, 170:250, 3])) == 255
