"""Visual smoke test for trained VAE."""
from __future__ import annotations

import matplotlib.pyplot as plt
import torch

import config as cfg
from models.residual_vae import ResidualVAE
from utils.dataloader import SketchPhotoDataset


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae_path = cfg.resolve_vae_ckpt_for_inference()
    if not vae_path.is_file():
        raise FileNotFoundError(f"Missing {vae_path} — run python train_vae.py")

    dataset = SketchPhotoDataset(cfg.SKETCH_DIR, cfg.PHOTO_DIR, image_size=cfg.IMAGE_SIZE)
    model = ResidualVAE(latent_dim=cfg.load_vae_latent_dim(), photo_channels=cfg.PHOTO_CHANNELS).to(device)
    model.load_state_dict(torch.load(vae_path, map_location=device), strict=True)
    model.eval()

    sketch, photo, _ = dataset[0]
    sketch_b = sketch.unsqueeze(0).to(device)

    with torch.no_grad():
        recon, _, _ = model(sketch_b)

    recon = recon.squeeze(0).cpu()
    plt.figure(figsize=(9, 3))
    plt.subplot(1, 3, 1)
    plt.title("Sketch")
    plt.imshow(sketch.squeeze(), cmap="gray")
    plt.axis("off")
    plt.subplot(1, 3, 2)
    plt.title("Original")
    plt.imshow(photo.permute(1, 2, 0))
    plt.axis("off")
    plt.subplot(1, 3, 3)
    plt.title("VAE")
    plt.imshow(recon.permute(1, 2, 0).clamp(0, 1))
    plt.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
