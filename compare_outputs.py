"""4-panel comparison: Sketch | Original | VAE | DDPM-refined. Show and/or save PNG."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

import config as cfg
from inference import SketchToFacePipeline
from utils.dataloader import SketchPhotoDataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare VAE vs latent DDPM on one paired sample.")
    p.add_argument("--index", type=int, default=0, help="Dataset index (sorted filenames).")
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="If set, save figure to this path instead of opening an interactive window.",
    )
    p.add_argument("--dpi", type=int, default=160)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.output is not None:
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    dataset = SketchPhotoDataset(
        cfg.SKETCH_DIR,
        cfg.PHOTO_DIR,
        image_size=cfg.IMAGE_SIZE,
        max_samples=None,
    )
    sketch, photo, name = dataset[args.index]

    infer = SketchToFacePipeline()
    sketch_tensor = sketch.unsqueeze(0).to(infer.device)

    vae_out, refined = infer.generate_tensor(sketch_tensor)

    plt.figure(figsize=(14, 4))

    plt.subplot(1, 4, 1)
    plt.title("Sketch")
    plt.imshow(sketch.squeeze().numpy(), cmap="gray")
    plt.axis("off")

    plt.subplot(1, 4, 2)
    plt.title("Original")
    plt.imshow(photo.permute(1, 2, 0).numpy())
    plt.axis("off")

    plt.subplot(1, 4, 3)
    plt.title("VAE")
    plt.imshow(vae_out.squeeze(0).cpu().permute(1, 2, 0).clamp(0, 1).numpy())
    plt.axis("off")

    plt.subplot(1, 4, 4)
    plt.title("VAE + Latent DDPM")
    plt.imshow(refined.squeeze(0).cpu().permute(1, 2, 0).clamp(0, 1).numpy())
    plt.axis("off")

    plt.suptitle(f"Sample: {name}", fontsize=10)
    plt.tight_layout()

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
        plt.close()
        print(f"Saved {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
