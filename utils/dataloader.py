"""Paired sketch / photo dataset with validation and consistent preprocessing."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms


class SketchPhotoDataset(Dataset):
    def __init__(
        self,
        sketch_dir: str | Path,
        photo_dir: str | Path,
        image_size: int = 128,
        max_samples: int | None = None,
        require_matching_names: bool = True,
    ) -> None:
        self.sketch_dir = Path(sketch_dir)
        self.photo_dir = Path(photo_dir)
        self.image_size = int(image_size)

        if not self.sketch_dir.is_dir():
            raise FileNotFoundError(f"Sketch directory not found: {self.sketch_dir}")
        if not self.photo_dir.is_dir():
            raise FileNotFoundError(f"Photo directory not found: {self.photo_dir}")

        sketch_set = {f.name for f in self.sketch_dir.iterdir() if f.is_file()}
        photo_set = {f.name for f in self.photo_dir.iterdir() if f.is_file()}
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        sketch_set = {n for n in sketch_set if Path(n).suffix.lower() in exts}
        photo_set = {n for n in photo_set if Path(n).suffix.lower() in exts}

        if require_matching_names:
            names = sorted(sketch_set & photo_set)
        else:
            names = sorted(sketch_set)

        if not names:
            raise RuntimeError(
                f"No paired images under sketch={self.sketch_dir} photo={self.photo_dir}. "
                "Run utils/create_sketches.py to build sketches from photos."
            )

        self.names: list[str] = names
        if max_samples is not None:
            self.names = self.names[: int(max_samples)]

        self.transform_sketch = transforms.Compose(
            [
                transforms.Grayscale(),
                transforms.Resize((self.image_size, self.image_size), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
            ]
        )
        self.transform_photo = transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
            ]
        )

    def __len__(self) -> int:
        return len(self.names)

    def _load_image_safe(self, path: Path) -> Image.Image:
        try:
            img = Image.open(path)
            img.load()
            return img.convert("RGB") if img.mode != "RGB" else img
        except OSError as e:
            raise OSError(f"Corrupt or unreadable image: {path}") from e

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        name = self.names[idx]
        sketch_path = self.sketch_dir / name
        photo_path = self.photo_dir / name
        if not sketch_path.is_file() or not photo_path.is_file():
            raise FileNotFoundError(f"Missing pair for {name}")

        sketch_img = self._load_image_safe(sketch_path)
        photo_img = self._load_image_safe(photo_path)

        sketch = self.transform_sketch(sketch_img)
        photo = self.transform_photo(photo_img)
        return sketch, photo, name

    def get_raw_pil(self, idx: int) -> tuple[Image.Image, Image.Image, str]:
        name = self.names[idx]
        sketch = self._load_image_safe(self.sketch_dir / name)
        photo = self._load_image_safe(self.photo_dir / name)
        return sketch, photo, name
