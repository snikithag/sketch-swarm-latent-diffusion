"""Quick dataset sanity check."""
from __future__ import annotations

import config as cfg
from utils.dataloader import SketchPhotoDataset


def main() -> None:
    dataset = SketchPhotoDataset(cfg.SKETCH_DIR, cfg.PHOTO_DIR, image_size=cfg.IMAGE_SIZE)
    print("Dataset size:", len(dataset))
    sketch, photo, name = dataset[0]
    print("name:", name)
    print("Sketch shape:", sketch.shape)
    print("Photo shape:", photo.shape)


if __name__ == "__main__":
    main()
