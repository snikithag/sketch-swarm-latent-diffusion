"""Legacy single-step latent denoiser (not a DDPM). Prefer `ddpm_latent.LatentDDPM`."""
import torch
import torch.nn as nn


class LatentDiffusion(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )

    def forward(self, z):
        return self.net(z)

    def add_noise(self, z, beta=0.05):
        noise = torch.randn_like(z)
        return z + beta * noise