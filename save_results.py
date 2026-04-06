"""Save side-by-side result PNGs: Sketch | Original | VAE | DDPM-refined."""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

import config as cfg
from inference import SketchToFacePipeline
from utils.dataloader import SketchPhotoDataset


def main() -> None:
    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)

    dataset = SketchPhotoDataset(
        cfg.SKETCH_DIR,
        cfg.PHOTO_DIR,
        image_size=cfg.IMAGE_SIZE,
        max_samples=10,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    infer = SketchToFacePipeline()

    for i, (sketch, photo, _) in enumerate(loader):
        sketch = sketch.to(infer.device)

        vae_out, refined = infer.generate_tensor(sketch)

        sketch_np = sketch.squeeze().cpu().numpy()
        photo_np = photo.squeeze(0).cpu().permute(1, 2, 0)
        vae_np = vae_out.squeeze(0).cpu().permute(1, 2, 0).clamp(0, 1)
        refined_np = refined.squeeze(0).cpu().permute(1, 2, 0).clamp(0, 1)

        plt.figure(figsize=(14, 4))

        plt.subplot(1, 4, 1)
        plt.title("Sketch")
        plt.imshow(sketch_np, cmap="gray")
        plt.axis("off")

        plt.subplot(1, 4, 2)
        plt.title("Original")
        plt.imshow(photo_np)
        plt.axis("off")

        plt.subplot(1, 4, 3)
        plt.title("VAE")
        plt.imshow(vae_np)
        plt.axis("off")

        plt.subplot(1, 4, 4)
        plt.title("VAE + Latent DDPM")
        plt.imshow(refined_np)
        plt.axis("off")

        plt.tight_layout()
        out_path = os.path.join(cfg.RESULTS_DIR, f"comparison_{i+1:03d}.png")
        plt.savefig(out_path, dpi=180, bbox_inches="tight")
        plt.close()

        print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
