"""Generate edge-based sketches from RGB photos (paired filenames for training)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import cv2
import numpy as np

import config as cfg


def photo_to_sketch(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    canny = cv2.Canny(gray, 50, 150)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
    sobel = cv2.convertScaleAbs(sobelx + sobely)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    laplacian = cv2.convertScaleAbs(laplacian)
    combined = cv2.addWeighted(canny, 0.4, sobel, 0.3, 0)
    combined = cv2.addWeighted(combined, 1.0, laplacian, 0.3, 0)
    return combined


def main() -> None:
    p = argparse.ArgumentParser(description="Create paired sketch images from photos.")
    p.add_argument(
        "--input-dir",
        type=Path,
        default=cfg.PHOTO_DIR,
        help="Directory of RGB face images (same basenames as sketches).",
    )
    p.add_argument("--output-dir", type=Path, default=cfg.SKETCH_DIR, help="Where to write sketch PNG/JPG.")
    p.add_argument("--size", type=int, default=cfg.IMAGE_SIZE, help="Resize shorter edge to this size.")
    args = p.parse_args()

    input_dir: Path = args.input_dir
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    names = sorted(n.name for n in input_dir.iterdir() if n.is_file() and n.suffix.lower() in exts)
    if not names:
        raise SystemExit(f"No images found in {input_dir}")

    for name in names:
        path = input_dir / name
        img = cv2.imread(str(path))
        if img is None:
            print(f"Skip (unreadable): {path}")
            continue
        img = cv2.resize(img, (args.size, args.size), interpolation=cv2.INTER_AREA)
        sketch = photo_to_sketch(img)
        out_path = output_dir / name
        cv2.imwrite(str(out_path), sketch)

    print(f"Wrote {len(names)} sketches to {output_dir}")


if __name__ == "__main__":
    main()
