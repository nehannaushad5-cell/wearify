"""Selective checkpoint manifest, disk-space safety guard, and downloader for CatVTON.

Only the minimal inference files required by the official CatVTON architecture
(SD 1.5 inpainting FP16 UNet + scheduler, SD VAE ft-mse FP32, and CatVTON
mix-48k-1024 self-attention weights) are included. Auxiliary weights such as CLIP
text encoders, safety checkers, monolithic .ckpt files, DensePose, and SCHP are
deliberately excluded to respect tight Apple Silicon disk and memory budgets.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from typing import Any, Callable

GIB_BYTES = 1024**3
MIB_BYTES = 1024**2
MIN_SAFETY_FREE_GIB = 10.0
DEFAULT_SAFETY_BUFFER_BYTES = 256 * MIB_BYTES


class CheckpointDownloadError(RuntimeError):
    """Base error for checkpoint validation or selective download failures."""


class InsufficientDiskSpaceError(CheckpointDownloadError):
    """Raised when downloading weights would violate the minimum free disk threshold."""

    def __init__(self, message: str, report: DiskSpaceReport | None = None) -> None:
        super().__init__(message)
        self.report = report


@dataclass(frozen=True, slots=True)
class CheckpointArtifactSpec:
    component: str
    repo_id: str
    revision: str
    filename: str
    local_subdir: str
    expected_bytes: int
    license_id: str
    notes: str = ""

    def target_path(self, root: Path) -> Path:
        root_resolved = root.resolve()
        candidate = (root_resolved / self.local_subdir / self.filename).resolve()
        if root_resolved not in candidate.parents:
            raise ValueError(f"Unsafe checkpoint path outside root: {self.filename}")
        return candidate


CATVTON_SELECTIVE_MANIFEST: tuple[CheckpointArtifactSpec, ...] = (
    CheckpointArtifactSpec(
        component="catvton_attention",
        repo_id="zhengchong/CatVTON",
        revision="main",
        filename="mix-48k-1024/attention/model.safetensors",
        local_subdir="catvton",
        expected_bytes=198_303_368,
        license_id="cc-by-nc-sa-4.0",
        notes="CatVTON self-attention adapter weights (upper, lower, overall/dresses, non-commercial).",
    ),
    CheckpointArtifactSpec(
        component="sd15_inpainting_index",
        repo_id="stable-diffusion-v1-5/stable-diffusion-inpainting",
        revision="main",
        filename="model_index.json",
        local_subdir="sd15-inpainting",
        expected_bytes=548,
        license_id="creativeml-openrail-m",
        notes="SD 1.5 inpainting pipeline metadata.",
    ),
    CheckpointArtifactSpec(
        component="sd15_inpainting_scheduler",
        repo_id="stable-diffusion-v1-5/stable-diffusion-inpainting",
        revision="main",
        filename="scheduler/scheduler_config.json",
        local_subdir="sd15-inpainting",
        expected_bytes=313,
        license_id="creativeml-openrail-m",
        notes="DDIMScheduler configuration.",
    ),
    CheckpointArtifactSpec(
        component="sd15_inpainting_unet_config",
        repo_id="stable-diffusion-v1-5/stable-diffusion-inpainting",
        revision="main",
        filename="unet/config.json",
        local_subdir="sd15-inpainting",
        expected_bytes=748,
        license_id="creativeml-openrail-m",
        notes="9-channel inpainting UNet architecture config.",
    ),
    CheckpointArtifactSpec(
        component="sd15_inpainting_unet_fp16",
        repo_id="stable-diffusion-v1-5/stable-diffusion-inpainting",
        revision="main",
        filename="unet/diffusion_pytorch_model.fp16.safetensors",
        local_subdir="sd15-inpainting",
        expected_bytes=1_719_154_104,
        license_id="creativeml-openrail-m",
        notes="9-channel SD 1.5 inpainting UNet FP16 safetensors (~1.60 GiB).",
    ),
    CheckpointArtifactSpec(
        component="sd_vae_ft_mse_config",
        repo_id="stabilityai/sd-vae-ft-mse",
        revision="main",
        filename="config.json",
        local_subdir="sd-vae-ft-mse",
        expected_bytes=547,
        license_id="mit",
        notes="MSE-finetuned AutoencoderKL config referenced by official CatVTONPipeline.",
    ),
    CheckpointArtifactSpec(
        component="sd_vae_ft_mse_weights",
        repo_id="stabilityai/sd-vae-ft-mse",
        revision="main",
        filename="diffusion_pytorch_model.safetensors",
        local_subdir="sd-vae-ft-mse",
        expected_bytes=334_643_276,
        license_id="mit",
        notes="Full-precision FP32 VAE safetensors (~319.1 MiB) for MPS decoding stability.",
    ),
)


HUMAN_PARSER_SELECTIVE_MANIFEST: tuple[CheckpointArtifactSpec, ...] = (
    CheckpointArtifactSpec(
        component="fashn_human_parser_config",
        repo_id="fashn-ai/fashn-human-parser",
        revision="main",
        filename="config.json",
        local_subdir="fashn-human-parser",
        expected_bytes=1_654,
        license_id="nvidia-segformer-noncommercial",
        notes="SegFormer-B4 18-class human parsing architecture config.",
    ),
    CheckpointArtifactSpec(
        component="fashn_human_parser_preprocessor",
        repo_id="fashn-ai/fashn-human-parser",
        revision="main",
        filename="preprocessor_config.json",
        local_subdir="fashn-human-parser",
        expected_bytes=340,
        license_id="nvidia-segformer-noncommercial",
        notes="SegFormer image normalization & 384x576 preprocessing config.",
    ),
    CheckpointArtifactSpec(
        component="fashn_human_parser_weights",
        repo_id="fashn-ai/fashn-human-parser",
        revision="main",
        filename="model.safetensors",
        local_subdir="fashn-human-parser",
        expected_bytes=256_146_352,
        license_id="nvidia-segformer-noncommercial",
        notes="fashn-ai/fashn-human-parser safetensors weights (~244.3 MiB, non-commercial).",
    ),
)

FASHN_VTON_SELECTIVE_MANIFEST: tuple[CheckpointArtifactSpec, ...] = (
    CheckpointArtifactSpec(
        component="fashn_vton_weights",
        repo_id="fashn-ai/fashn-vton-1.5",
        revision="main",
        filename="model.safetensors",
        local_subdir="fashn-vton",
        expected_bytes=1_943_668_048,
        license_id="apache-2.0",
        notes="FASHN VTON v1.5 BF16 pixel-space MMDiT weights (~1.81 GiB).",
    ),
    CheckpointArtifactSpec(
        component="fashn_dwpose_yolox",
        repo_id="fashn-ai/fashn-vton-1.5",
        revision="main",
        filename="dwpose/yolox_l.onnx",
        local_subdir="fashn-vton",
        expected_bytes=216_746_733,
        license_id="apache-2.0",
        notes="DWPose YOLOX-L human detector ONNX weights (~206.7 MiB).",
    ),
    CheckpointArtifactSpec(
        component="fashn_dwpose_pose",
        repo_id="fashn-ai/fashn-vton-1.5",
        revision="main",
        filename="dwpose/dw-ll_ucoco_384.onnx",
        local_subdir="fashn-vton",
        expected_bytes=134_399_116,
        license_id="apache-2.0",
        notes="DWPose wholebody keypoint ONNX weights (~128.2 MiB).",
    ),
)


@dataclass(frozen=True, slots=True)
class DiskSpaceReport:
    target_root: str
    probe_path: str
    total_bytes: int
    current_free_bytes: int
    min_safety_free_bytes: int
    remaining_download_bytes: int
    safety_buffer_bytes: int
    max_single_file_bytes: int
    projected_free_bytes: int
    passed: bool

    @property
    def current_free_gib(self) -> float:
        return round(self.current_free_bytes / GIB_BYTES, 2)

    @property
    def projected_free_gib(self) -> float:
        return round(self.projected_free_bytes / GIB_BYTES, 2)

    @property
    def remaining_download_gib(self) -> float:
        return round(self.remaining_download_bytes / GIB_BYTES, 2)

    @property
    def min_safety_free_gib(self) -> float:
        return round(self.min_safety_free_bytes / GIB_BYTES, 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_root": self.target_root,
            "probe_path": self.probe_path,
            "total_gib": round(self.total_bytes / GIB_BYTES, 2),
            "current_free_bytes": self.current_free_bytes,
            "current_free_gib": self.current_free_gib,
            "min_safety_free_bytes": self.min_safety_free_bytes,
            "min_safety_free_gib": self.min_safety_free_gib,
            "remaining_download_bytes": self.remaining_download_bytes,
            "remaining_download_gib": self.remaining_download_gib,
            "safety_buffer_bytes": self.safety_buffer_bytes,
            "max_single_file_bytes": self.max_single_file_bytes,
            "projected_free_bytes": self.projected_free_bytes,
            "projected_free_gib": self.projected_free_gib,
            "passed": self.passed,
        }


def default_checkpoints_root() -> Path:
    configured = os.getenv("WEARIFY_VTON_CHECKPOINTS_DIR", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    repo_root = Path(__file__).resolve().parents[2]
    return (repo_root / "ai_engine" / "checkpoints").resolve()


def _nearest_existing_directory(path: Path) -> Path:
    candidate = path.resolve()
    while not candidate.exists():
        parent = candidate.parent
        if parent == candidate:
            return Path("/")
        candidate = parent
    return candidate if candidate.is_dir() else candidate.parent


def inspect_local_checkpoints(
    target_root: str | Path | None = None,
    manifest: tuple[CheckpointArtifactSpec, ...] = CATVTON_SELECTIVE_MANIFEST,
) -> dict[str, Any]:
    root = Path(target_root).expanduser().resolve() if target_root else default_checkpoints_root()

    files_status: list[dict[str, Any]] = []
    present_bytes = 0
    missing_bytes = 0
    licenses: dict[str, str] = {}

    for spec in manifest:
        licenses[spec.repo_id] = spec.license_id
        local_path = spec.target_path(root)
        exists = local_path.is_file()
        actual_size = local_path.stat().st_size if exists else 0
        size_matches = exists and (actual_size == spec.expected_bytes)

        if size_matches:
            present_bytes += spec.expected_bytes
        else:
            missing_bytes += spec.expected_bytes

        files_status.append(
            {
                "component": spec.component,
                "repo_id": spec.repo_id,
                "revision": spec.revision,
                "filename": spec.filename,
                "local_path": str(local_path),
                "expected_bytes": spec.expected_bytes,
                "actual_bytes": actual_size,
                "ready": size_matches,
                "license_id": spec.license_id,
            }
        )

    total_expected_bytes = sum(spec.expected_bytes for spec in manifest)
    all_ready = all(item["ready"] for item in files_status)

    return {
        "target_root": str(root),
        "all_ready": all_ready,
        "total_expected_bytes": total_expected_bytes,
        "total_expected_gib": round(total_expected_bytes / GIB_BYTES, 3),
        "present_bytes": present_bytes,
        "missing_bytes": missing_bytes,
        "licenses_by_repo": licenses,
        "files": files_status,
    }


def validate_disk_space(
    target_root: str | Path | None = None,
    *,
    min_free_gib: float = MIN_SAFETY_FREE_GIB,
    manifest: tuple[CheckpointArtifactSpec, ...] = CATVTON_SELECTIVE_MANIFEST,
    safety_buffer_bytes: int = DEFAULT_SAFETY_BUFFER_BYTES,
) -> DiskSpaceReport:
    """Verify current and projected post-download free space both stay >= min_free_gib."""
    if min_free_gib < MIN_SAFETY_FREE_GIB:
        raise ValueError(
            f"Safety threshold cannot be lowered below {MIN_SAFETY_FREE_GIB:.1f} GiB."
        )

    root = Path(target_root).expanduser().resolve() if target_root else default_checkpoints_root()
    probe = _nearest_existing_directory(root)
    usage = shutil.disk_usage(probe)

    inventory = inspect_local_checkpoints(root, manifest=manifest)
    missing_specs = [
        spec
        for spec, item in zip(manifest, inventory["files"])
        if not item["ready"]
    ]
    remaining_bytes = sum(spec.expected_bytes for spec in missing_specs)
    max_single = max((spec.expected_bytes for spec in missing_specs), default=0)
    effective_buffer = safety_buffer_bytes if remaining_bytes > 0 else 0

    min_bytes = int(min_free_gib * GIB_BYTES)
    projected_free = usage.free - remaining_bytes - effective_buffer
    passed = usage.free >= min_bytes and projected_free >= min_bytes

    report = DiskSpaceReport(
        target_root=str(root),
        probe_path=str(probe),
        total_bytes=usage.total,
        current_free_bytes=usage.free,
        min_safety_free_bytes=min_bytes,
        remaining_download_bytes=remaining_bytes,
        safety_buffer_bytes=effective_buffer,
        max_single_file_bytes=max_single,
        projected_free_bytes=projected_free,
        passed=passed,
    )

    if not passed:
        raise InsufficientDiskSpaceError(
            (
                f"Disk safety check failed at '{probe}': "
                f"{report.current_free_gib:.2f} GiB free now, "
                f"{report.remaining_download_gib:.2f} GiB pending checkpoints + "
                f"{effective_buffer / MIB_BYTES:.0f} MiB safety buffer would leave "
                f"{report.projected_free_gib:.2f} GiB free (< {min_free_gib:.2f} GiB threshold)."
            ),
            report=report,
        )

    return report


def _cleanup_hf_download_cache(local_dir: Path) -> None:
    """Remove transient .cache metadata directory inside local_dir once download succeeds."""
    hf_cache_dir = local_dir / ".cache"
    if hf_cache_dir.is_dir():
        shutil.rmtree(hf_cache_dir, ignore_errors=True)


def download_selective_checkpoints(
    target_root: str | Path | None = None,
    *,
    min_free_gib: float = MIN_SAFETY_FREE_GIB,
    manifest: tuple[CheckpointArtifactSpec, ...] = CATVTON_SELECTIVE_MANIFEST,
    safety_buffer_bytes: int = DEFAULT_SAFETY_BUFFER_BYTES,
    dry_run: bool = False,
    verify_remote_sizes: bool = False,
    downloader: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Selectively download verified CatVTON / SD 1.5 / VAE files with disk-space guard.

    When dry_run=True and verify_remote_sizes=False, performs disk validation and local
    manifest inspection cleanly with zero network calls.
    """
    root = Path(target_root).expanduser().resolve() if target_root else default_checkpoints_root()
    disk_report = validate_disk_space(
        root,
        min_free_gib=min_free_gib,
        manifest=manifest,
        safety_buffer_bytes=safety_buffer_bytes,
    )

    if downloader is None:
        from huggingface_hub import hf_hub_download

        downloader = hf_hub_download

    inventory = inspect_local_checkpoints(root, manifest=manifest)
    results: list[dict[str, Any]] = []

    if dry_run:
        for spec, status in zip(manifest, inventory["files"]):
            entry: dict[str, Any] = {
                "component": spec.component,
                "repo_id": spec.repo_id,
                "filename": spec.filename,
                "expected_bytes": spec.expected_bytes,
                "already_ready": status["ready"],
                "action": "skip_ready" if status["ready"] else "would_download",
            }
            if verify_remote_sizes:
                local_subdir = root / spec.local_subdir
                dry_info = downloader(
                    repo_id=spec.repo_id,
                    filename=spec.filename,
                    revision=spec.revision,
                    local_dir=str(local_subdir),
                    dry_run=True,
                )
                remote_size = getattr(dry_info, "file_size", None)
                entry["remote_file_size"] = remote_size
                entry["commit_hash"] = getattr(dry_info, "commit_hash", None)
                if remote_size is not None and int(remote_size) != spec.expected_bytes:
                    raise CheckpointDownloadError(
                        f"Remote size mismatch for {spec.repo_id}/{spec.filename}: "
                        f"expected {spec.expected_bytes} B, got {remote_size} B."
                    )
            results.append(entry)

        return {
            "mode": "dry_run",
            "disk_report": disk_report.to_dict(),
            "inventory": inventory,
            "files": results,
        }

    root.mkdir(parents=True, exist_ok=True)
    touched_subdirs: set[Path] = set()

    for spec, status in zip(manifest, inventory["files"]):
        dest_path = spec.target_path(root)
        if status["ready"]:
            results.append(
                {
                    "component": spec.component,
                    "path": str(dest_path),
                    "bytes": spec.expected_bytes,
                    "action": "cached_ready",
                }
            )
            continue

        # Re-check remaining free space dynamically before each large file transfer
        validate_disk_space(
            root,
            min_free_gib=min_free_gib,
            manifest=(spec,),
            safety_buffer_bytes=min(safety_buffer_bytes, spec.expected_bytes),
        )

        local_subdir = (root / spec.local_subdir).resolve()
        local_subdir.mkdir(parents=True, exist_ok=True)
        touched_subdirs.add(local_subdir)

        downloaded = Path(
            downloader(
                repo_id=spec.repo_id,
                filename=spec.filename,
                revision=spec.revision,
                local_dir=str(local_subdir),
            )
        ).resolve()

        if not downloaded.is_file():
            raise CheckpointDownloadError(
                f"Downloaded checkpoint missing at expected path '{downloaded}'."
            )

        actual_size = downloaded.stat().st_size
        if actual_size != spec.expected_bytes:
            raise CheckpointDownloadError(
                f"Integrity check failed for {spec.filename}: "
                f"expected {spec.expected_bytes} B, got {actual_size} B."
            )

        results.append(
            {
                "component": spec.component,
                "path": str(downloaded),
                "bytes": actual_size,
                "action": "downloaded",
            }
        )

    for subdir in touched_subdirs:
        _cleanup_hf_download_cache(subdir)

    return {
        "mode": "download",
        "disk_report": validate_disk_space(
            root,
            min_free_gib=min_free_gib,
            manifest=manifest,
            safety_buffer_bytes=0,
        ).to_dict(),
        "inventory": inspect_local_checkpoints(root, manifest=manifest),
        "files": results,
    }


def _main() -> int:
    parser = argparse.ArgumentParser(
        description="Wearify Phase 4A selective CatVTON checkpoint validator & downloader."
    )
    parser.add_argument("--target-dir", default=None, help="Target checkpoint directory.")
    parser.add_argument(
        "--min-free-gib",
        type=float,
        default=MIN_SAFETY_FREE_GIB,
        help="Minimum free disk space threshold in GiB (default: 10.0).",
    )
    parser.add_argument(
        "--component",
        choices=("catvton", "human-parser", "fashn", "all"),
        default="catvton",
        help="Checkpoint manifest subset to inspect or download (default: catvton).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate disk space and manifest without saving model weights.",
    )
    parser.add_argument(
        "--verify-remote",
        action="store_true",
        help="Verify exact remote file sizes via Hugging Face Hub during dry-run.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Execute selective checkpoint download after passing disk-space guard.",
    )
    args = parser.parse_args()

    import json

    if args.download and args.dry_run:
        parser.error("Use either --dry-run or --download, not both.")

    if args.component == "catvton":
        selected_manifest = CATVTON_SELECTIVE_MANIFEST
    elif args.component == "human-parser":
        selected_manifest = HUMAN_PARSER_SELECTIVE_MANIFEST
    elif args.component == "fashn":
        selected_manifest = FASHN_VTON_SELECTIVE_MANIFEST
    else:
        selected_manifest = (
            CATVTON_SELECTIVE_MANIFEST
            + HUMAN_PARSER_SELECTIVE_MANIFEST
            + FASHN_VTON_SELECTIVE_MANIFEST
        )

    if not args.download:
        output = download_selective_checkpoints(
            args.target_dir,
            min_free_gib=args.min_free_gib,
            manifest=selected_manifest,
            dry_run=True,
            verify_remote_sizes=args.verify_remote,
        )
    else:
        output = download_selective_checkpoints(
            args.target_dir,
            min_free_gib=args.min_free_gib,
            manifest=selected_manifest,
            dry_run=False,
        )

    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
