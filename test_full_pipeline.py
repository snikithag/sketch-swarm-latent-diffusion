"""Full pipeline visualization using shared inference class."""
from __future__ import annotations

import matplotlib.pyplot as plt
import torch

import config as cfg
from inference import SketchToFacePipeline
from utils.dataloader import SketchPhotoDataset


def main() -> None:
    dataset = SketchPhotoDataset(cfg.SKETCH_DIR, cfg.PHOTO_DIR, image_size=cfg.IMAGE_SIZE)
    sketch, photo, _ = dataset[0]
    pipe = SketchToFacePipeline()
    sketch_b = sketch.unsqueeze(0).to(pipe.device)

    with torch.no_grad():
        vae_out, refined = pipe.generate_tensor(sketch_b)

    plt.figure(figsize=(12, 3))
    plt.subplot(1, 4, 1)
    plt.title("Sketch")
    plt.imshow(sketch.squeeze(), cmap="gray")
    plt.axis("off")
    plt.subplot(1, 4, 2)
    plt.title("Original")
    plt.imshow(photo.permute(1, 2, 0))
    plt.axis("off")
    plt.subplot(1, 4, 3)
    plt.title("VAE")
    plt.imshow(vae_out.squeeze(0).cpu().permute(1, 2, 0).clamp(0, 1))
    plt.axis("off")
    plt.subplot(1, 4, 4)
    plt.title("VAE + DDPM")
    plt.imshow(refined.squeeze(0).cpu().permute(1, 2, 0).clamp(0, 1))
    plt.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
