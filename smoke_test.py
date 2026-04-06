"""Fast sanity check: VAE + latent DDPM forward passes (no dataset, no checkpoints)."""
from __future__ import annotations

import sys

import torch

import config as cfg
from models.ddpm_latent import LatentDDPM
from models.residual_vae import ResidualVAE


def main() -> int:
    cfg.set_seed(cfg.GLOBAL_SEED)
    device = torch.device("cpu")
    b = 2
    sketch = torch.rand(b, 1, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE, device=device)

    vae = ResidualVAE(
        latent_dim=cfg.LATENT_DIM,
        photo_channels=cfg.PHOTO_CHANNELS,
        logvar_min=cfg.VAE_LOGVAR_MIN,
        logvar_max=cfg.VAE_LOGVAR_MAX,
    ).to(device)
    vae.eval()
    ddpm = LatentDDPM(
        latent_dim=cfg.LATENT_DIM,
        timesteps=10,
        beta_start=cfg.DDPM_BETA_START,
        beta_end=cfg.DDPM_BETA_END,
    ).to(device)
    ddpm.eval()
    with torch.no_grad():
        recon, _, _ = vae(sketch)
        z = vae.encode(sketch)
        loss = ddpm.training_step_loss(z)
        z2 = ddpm.refine_latent(z, noise_scale=1.0)
    assert recon.shape == (b, 3, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE)
    assert z2.shape == z.shape
    assert loss.ndim == 0
    print("smoke_test OK:", recon.shape, "noise_loss", float(loss))
    return 0


if __name__ == "__main__":
    sys.exit(main())
