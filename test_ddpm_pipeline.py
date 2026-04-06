"""Visual smoke test: VAE encode → latent DDPM refine → decode."""
from __future__ import annotations

import matplotlib.pyplot as plt
import torch

import config as cfg
from models.ddpm_latent import LatentDDPM
from models.residual_vae import ResidualVAE
from utils.dataloader import SketchPhotoDataset


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae_p = cfg.resolve_vae_ckpt_for_inference()
    ddpm_p = cfg.resolve_ddpm_ckpt_for_inference()
    if not vae_p.is_file() or not ddpm_p.is_file():
        raise FileNotFoundError(f"Need VAE+DDPM checkpoints:\n{vae_p}\n{ddpm_p}")

    dataset = SketchPhotoDataset(cfg.SKETCH_DIR, cfg.PHOTO_DIR, image_size=cfg.IMAGE_SIZE)
    vae = ResidualVAE(latent_dim=cfg.load_vae_latent_dim(), photo_channels=cfg.PHOTO_CHANNELS).to(device)
    vae.load_state_dict(torch.load(vae_p, map_location=device), strict=True)
    vae.eval()

    ts, b0, b1 = cfg.load_ddpm_schedule()
    ddpm = LatentDDPM(
        latent_dim=cfg.load_vae_latent_dim(),
        timesteps=ts,
        beta_start=b0,
        beta_end=b1,
    ).to(device)
    ddpm.load_state_dict(torch.load(ddpm_p, map_location=device), strict=True)
    ddpm.eval()

    sketch, photo, _ = dataset[0]
    sketch_input = sketch.unsqueeze(0).to(device)

    with torch.no_grad():
        latent = vae.encode(sketch_input)
        z_ref = ddpm.refine_latent(latent, noise_scale=cfg.load_whale_noise_scale())
        generated = vae.decode(z_ref)

    generated = generated.squeeze(0).cpu()
    plt.figure(figsize=(10, 3))
    plt.subplot(1, 3, 1)
    plt.title("Sketch")
    plt.imshow(sketch.squeeze(), cmap="gray")
    plt.axis("off")
    plt.subplot(1, 3, 2)
    plt.title("Original")
    plt.imshow(photo.permute(1, 2, 0))
    plt.axis("off")
    plt.subplot(1, 3, 3)
    plt.title("DDPM refined")
    plt.imshow(generated.permute(1, 2, 0).clamp(0, 1))
    plt.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
