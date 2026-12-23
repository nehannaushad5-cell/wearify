"""Offline fashn-human-parser compatibility wrapper backed by Wearify checkpoints.

Reuses Wearify's already-cached SegFormer weights under ``default_human_parser_dir()``
with exact upstream normalization (`INTER_AREA` resize to 384x576 + ImageNet mean/std)
so FASHN VTON v1.5 preprocessing and identity compositing operate 100% offline with
zero duplicate checkpoint downloads.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Dict, List, Union

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from transformers import SegformerForSemanticSegmentation

from ai_engine.preprocessing.human_parser import (
    FASHN_ID_TO_LABEL,
    FASHN_LABEL_TO_ID,
    HumanParserCheckpointMissingError,
    default_human_parser_dir,
)

IDS_TO_LABELS: Dict[int, str] = dict(FASHN_ID_TO_LABEL)
LABELS_TO_IDS: Dict[str, int] = dict(FASHN_LABEL_TO_ID)

CATEGORY_TO_BODY_COVERAGE: Dict[str, str] = {
    "tops": "upper",
    "bottoms": "lower",
    "one-pieces": "full",
}

BODY_COVERAGE_TO_LABELS: Dict[str, List[str]] = {
    "upper": ["top", "dress", "scarf"],
    "lower": ["skirt", "pants", "belt"],
    "full": ["top", "dress", "scarf", "skirt", "pants", "belt"],
}

IDENTITY_LABELS: List[str] = ["face", "hair", "jewelry", "bag", "glasses", "hat"]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
INPUT_HEIGHT = 576
INPUT_WIDTH = 384


class FashnHumanParser:
    """SegFormer human parser loading strictly from Wearify's local checkpoint cache."""

    def __init__(self, model_id: str | Path | None = None, device: str = "cpu") -> None:
        if model_id is None or str(model_id).strip() in {"", "fashn-ai/fashn-human-parser"}:
            ckpt_dir = default_human_parser_dir()
        else:
            ckpt_dir = Path(model_id).expanduser().resolve()

        required = ("config.json", "preprocessor_config.json", "model.safetensors")
        missing = [fn for fn in required if not (ckpt_dir / fn).is_file()]
        if missing:
            raise HumanParserCheckpointMissingError(
                f"Missing fashn-human-parser files in '{ckpt_dir}': {missing}."
            )

        self.checkpoint_dir = str(ckpt_dir)
        self.device = device or "cpu"
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            self.checkpoint_dir,
            local_files_only=True,
        )
        self.model.to(self.device)
        self.model.eval()

    def _preprocess_single(self, image: np.ndarray) -> torch.Tensor:
        resized = cv2.resize(image, (INPUT_WIDTH, INPUT_HEIGHT), interpolation=cv2.INTER_AREA)
        normalized = resized.astype(np.float32) / 255.0
        normalized = (normalized - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(normalized.transpose(2, 0, 1))

    def _to_numpy(self, image: Union[Image.Image, np.ndarray, str]) -> np.ndarray:
        if isinstance(image, str):
            with Image.open(image) as pil_img:
                pil_img = ImageOps.exif_transpose(pil_img)
                arr = np.array(pil_img.convert("RGB"))
        elif isinstance(image, Image.Image):
            arr = np.array(ImageOps.exif_transpose(image).convert("RGB"))
        else:
            arr = image

        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
        if arr.dtype in (np.float32, np.float64):
            arr = (arr * 255).clip(0, 255).astype(np.uint8)
        return arr

    @torch.inference_mode()
    def predict(
        self, image: Union[Image.Image, np.ndarray, str, List]
    ) -> Union[np.ndarray, List[np.ndarray]]:
        is_batch = isinstance(image, list)
        images = image if is_batch else [image]
        images_np = [self._to_numpy(img) for img in images]
        original_sizes = [(img.shape[0], img.shape[1]) for img in images_np]
        pixel_values = torch.stack([self._preprocess_single(img) for img in images_np]).to(
            self.device
        )
        model_dtype = next(self.model.parameters()).dtype
        logits = self.model(pixel_values=pixel_values.to(dtype=model_dtype)).logits
        results: List[np.ndarray] = []
        for i, size in enumerate(original_sizes):
            upsampled = torch.nn.functional.interpolate(
                logits[i : i + 1].float(),
                size=size,
                mode="bilinear",
                align_corners=False,
            )
            results.append(upsampled.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8))
        return results if is_batch else results[0]

    def close(self) -> None:
        if getattr(self, "model", None) is not None:
            try:
                self.model.to("cpu")
            except Exception:
                pass
            self.model = None
        gc.collect()

    @staticmethod
    def get_label_name(label_id: int) -> str:
        return IDS_TO_LABELS.get(int(label_id), "unknown")
