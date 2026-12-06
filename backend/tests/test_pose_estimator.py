from io import BytesIO
from pathlib import Path
from PIL import Image
import pytest

from ai_engine.preprocessing import (
    DEFAULT_MODEL_PATH,
    REQUIRED_POSE_LANDMARKS,
    MediaPipePoseEstimator,
    PoseEstimationConfig,
    PoseEstimationHook,
    PoseEstimatorError,
    PreprocessingArtifact,
)

DEMO_DIR = Path(__file__).resolve().parents[2] / "frontend" / "src" / "assets" / "demo"


def _require_demo_file(filename: str) -> Path:
    path = DEMO_DIR / filename
    if not path.is_file():
        pytest.skip(f"Demo image '{filename}' is not present")
    return path


def test_estimator_implements_pose_estimation_hook():
    estimator = MediaPipePoseEstimator()
    assert isinstance(estimator, PoseEstimationHook)


def test_full_body_pose_landmarks_visibility_and_bounding_geometry():
    profile_path = _require_demo_file("profile-photo.jpg")
    with Image.open(profile_path) as img:
        width, height = img.size

    artifact = PreprocessingArtifact(
        photo_id="test-photo-1",
        category="full_body_front",
        width=width,
        height=height,
        normalized_image_ref=str(profile_path),
    )

    estimator = MediaPipePoseEstimator()
    result = estimator.estimate_pose(artifact)

    assert result["model"] == "mediapipe_pose_landmarker_full"
    assert result["device"] == "cpu"
    assert result["person_detected"] is True
    assert result["suitable_for_body_analysis"] is True
    assert result["suitable_for_category"] is True
    assert result["framing_classification"] == "full_body"
    assert result["rejection_reason"] is None
    assert result["inference_time_ms"] > 0

    # Verify all 12 required landmarks are extracted cleanly
    landmarks = result["landmarks"]
    assert set(landmarks.keys()) == set(REQUIRED_POSE_LANDMARKS.keys())
    for coords in landmarks.values():
        assert 0.0 <= coords["x"] <= 1.0
        assert 0.0 <= coords["y"] <= 1.0
        assert coords["visible"] is True
        assert coords["visibility"] >= 0.5

    vis = result["landmark_visibility"]
    assert vis["visible_count"] == 12
    assert vis["total_required"] == 12
    assert vis["upper_body_visible"] is True
    assert vis["torso_hips_visible"] is True
    assert vis["lower_body_visible"] is True
    assert vis["full_body_visible"] is True
    assert vis["full_body_visibility_score"] == 1.0

    bbox = result["bounding_geometry"]
    assert bbox is not None
    assert bbox["vertical_coverage"] > 0.65
    assert bbox["pixels"]["width"] > 0
    assert bbox["pixels"]["height"] > 0
    assert artifact.metadata["pose_analysis"] == result


def test_partial_and_upper_body_detection():
    profile_path = _require_demo_file("profile-photo.jpg")
    with Image.open(profile_path) as img:
        w, h = img.size
        # Waist-up crop removes hips/knees/ankles
        upper_crop = img.crop((0, 0, w, int(h * 0.55)))
        upper_buf = BytesIO()
        upper_crop.save(upper_buf, format="JPEG")

    estimator = MediaPipePoseEstimator()

    upper_result = estimator.estimate_pose_from_bytes(
        upper_buf.getvalue(), category="upper_body"
    )
    assert upper_result["person_detected"] is True
    assert upper_result["framing_classification"] == "upper_body"
    assert upper_result["landmark_visibility"]["full_body_visible"] is False
    assert upper_result["landmark_visibility"]["upper_body_visible"] is True
    assert upper_result["suitable_for_category"] is True

    # Same waist-up image evaluated as full_body_front is marked unsuitable for full-body
    as_full_body = estimator.estimate_pose_from_bytes(
        upper_buf.getvalue(), category="full_body_front"
    )
    assert as_full_body["framing_classification"] == "upper_body"
    assert as_full_body["suitable_for_category"] is False


def test_garment_only_image_marked_unsuitable_for_body_analysis():
    garment_path = _require_demo_file("garment-photo.jpg")
    estimator = MediaPipePoseEstimator()

    result = estimator.estimate_pose_from_bytes(
        garment_path.read_bytes(), category="full_body_front"
    )
    assert result["person_detected"] is False
    assert result["suitable_for_body_analysis"] is False
    assert result["framing_classification"] == "no_person_detected"
    assert result["rejection_reason"] == "no_human_pose_detected"
    assert result["landmarks"] == {}
    assert result["bounding_geometry"] is None


def test_missing_model_path_raises_pose_estimator_error(tmp_path):
    estimator = MediaPipePoseEstimator(
        PoseEstimationConfig(model_path=str(tmp_path / "does_not_exist.task"))
    )
    garment_path = _require_demo_file("garment-photo.jpg")
    with pytest.raises(PoseEstimatorError, match="not found"):
        estimator.estimate_pose_from_bytes(garment_path.read_bytes())


def test_default_pose_model_file_exists():
    assert Path(DEFAULT_MODEL_PATH).is_file()
