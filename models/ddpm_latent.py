"""
Latent DDPM: epsilon prediction on VAE latents with correct forward/reverse diffusion.
Buffers are registered so .to(device) keeps schedules on the right device.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _extract(a: torch.Tensor, t: torch.Tensor, x_shape: tuple[int, ...]) -> torch.Tensor:
    """Extract coefficients for batch timesteps and reshape for broadcasting."""
    out = a.gather(0, t.clamp(0, a.numel() - 1))
    while out.dim() < len(x_shape):
        out = out.unsqueeze(-1)
    return out


class SinusoidalTimeEmbedding(nn.Module):
    """Transformer-style sinusoidal embedding projected to model width."""

    def __init__(self, dim: int, max_period: int = 10_000) -> None:
        super().__init__()
        self.dim = dim
        self.max_period = max_period
        self.proj = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period) * torch.arange(0, half, device=t.device, dtype=torch.float32) / half
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.proj(emb)


class DenoiseMLP(nn.Module):
    """CPU-friendly MLP with residual blocks; conditions on time via FiLM-style scale/shift."""

    def __init__(self, latent_dim: int, hidden_dim: int = 256, num_blocks: int = 4) -> None:
        super().__init__()
        self.time_emb = SinusoidalTimeEmbedding(hidden_dim)
        self.in_proj = nn.Linear(latent_dim, hidden_dim)
        self.blocks = nn.ModuleList()
        for _ in range(num_blocks):
            self.blocks.append(
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
            )
        self.time_to_scale = nn.Linear(hidden_dim, hidden_dim)
        self.time_to_shift = nn.Linear(hidden_dim, hidden_dim)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        te = self.time_emb(t)
        scale = self.time_to_scale(te)
        shift = self.time_to_shift(te)
        h = self.in_proj(x)
        h = h * (1 + scale) + shift
        for blk in self.blocks:
            h = h + blk(h)
        h = self.out_norm(h)
        return self.out_proj(h)


class LatentDDPM(nn.Module):
    def __init__(
        self,
        latent_dim: int = 64,
        timesteps: int = 100,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        hidden_dim: int = 256,
        denoise_blocks: int = 4,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.timesteps = timesteps

        betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        alpha_hat = torch.cumprod(alphas, dim=0)
        alpha_hat_prev = F.pad(alpha_hat[:-1], (1, 0), value=1.0)

        posterior_variance = betas * (1.0 - alpha_hat_prev) / (1.0 - alpha_hat).clamp(min=1e-20)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_hat", alpha_hat)
        self.register_buffer("sqrt_alpha_hat", torch.sqrt(alpha_hat))
        self.register_buffer("sqrt_one_minus_alpha_hat", torch.sqrt((1.0 - alpha_hat).clamp(min=1e-20)))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas.clamp(min=1e-20)))
        self.register_buffer("posterior_variance", posterior_variance.clamp(min=1e-20))

        self.denoiser = DenoiseMLP(latent_dim, hidden_dim=hidden_dim, num_blocks=denoise_blocks)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.denoiser(x_t, t)

    def q_sample(
        self, x0: torch.Tensor, t: torch.Tensor, noise_scale: float = 1.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward diffusion q(x_t | x_0). noise_scale scales stochastic term (WOA-tunable at inference)."""
        noise = torch.randn_like(x0)
        sqrt_ab = _extract(self.sqrt_alpha_hat, t, x0.shape)
        sqrt_om = _extract(self.sqrt_one_minus_alpha_hat, t, x0.shape)
        x_t = sqrt_ab * x0 + float(noise_scale) * sqrt_om * noise
        return x_t, noise

    def training_step_loss(self, x0: torch.Tensor) -> torch.Tensor:
        """Random timestep noise prediction loss (standard DDPM)."""
        b = x0.shape[0]
        device = x0.device
        t = torch.randint(0, self.timesteps, (b,), device=device, dtype=torch.long)
        x_t, noise = self.q_sample(x0, t, noise_scale=1.0)
        pred = self.forward(x_t, t)
        return F.mse_loss(pred, noise)

    def p_sample_step(self, x: torch.Tensor, t: int) -> torch.Tensor:
        """One reverse DDPM step from timestep t to t-1 (Ho et al., discrete)."""
        b = x.shape[0]
        device = x.device
        t_b = torch.full((b,), t, device=device, dtype=torch.long)
        beta_t = _extract(self.betas, t_b, x.shape)
        sqrt_recip_alpha = _extract(self.sqrt_recip_alphas, t_b, x.shape)
        alpha_bar_t = _extract(self.alpha_hat, t_b, x.shape)

        eps = self.forward(x, t_b)
        mean = sqrt_recip_alpha * (x - beta_t / torch.sqrt((1.0 - alpha_bar_t).clamp(min=1e-20)) * eps)

        if t == 0:
            return mean

        post_var = _extract(self.posterior_variance, t_b, x.shape)
        noise = torch.randn_like(x)
        return mean + torch.sqrt(post_var) * noise

    @torch.no_grad()
    def refine_latent(
        self,
        z0: torch.Tensor,
        noise_scale: float = 1.0,
        start_t: int | None = None,
    ) -> torch.Tensor:
        """
        Sketch-conditioned refinement: diffuse z0 to start_t, then reverse to 0.
        noise_scale is optimized by WOA to trade stochasticity vs fidelity.
        """
        b = z0.shape[0]
        device = z0.device
        t0 = self.timesteps - 1 if start_t is None else int(start_t)
        t0 = max(0, min(self.timesteps - 1, t0))
        t_vec = torch.full((b,), t0, device=device, dtype=torch.long)
        z, _ = self.q_sample(z0, t_vec, noise_scale=noise_scale)
        for t in range(t0, -1, -1):
            z = self.p_sample_step(z, t)
        return z


# Backward-compatible name used in older scripts
DDPM = LatentDDPM
