"""End-to-end sketch-to-face inference: VAE + latent DDPM + whale-tuned noise scale."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
import torchvision.transforms as transforms
from PIL import Image

import config as cfg
from models.ddpm_latent import LatentDDPM
from models.residual_vae import ResidualVAE


class SketchToFacePipeline:
    """
    Sketch -> VAE encoder -> latent DDPM refinement (whale-optimized noise scale) -> decoder.
    Returns both plain VAE reconstruction and diffusion-refined output for comparison.
    """

    def __init__(
        self,
        vae_ckpt: str | Path | None = None,
        ddpm_ckpt: str | Path | None = None,
        whale_noise_scale: float | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        vae_ckpt = Path(vae_ckpt or cfg.resolve_vae_ckpt_for_inference())
        ddpm_ckpt = Path(ddpm_ckpt or cfg.resolve_ddpm_ckpt_for_inference())

        if not vae_ckpt.is_file():
            raise FileNotFoundError(f"VAE checkpoint missing: {vae_ckpt}")
        if not ddpm_ckpt.is_file():
            raise FileNotFoundError(f"DDPM checkpoint missing: {ddpm_ckpt}")

        latent_d = cfg.load_vae_latent_dim()
        ddpm_ts, ddpm_b0, ddpm_b1 = cfg.load_ddpm_schedule()

        self.vae = ResidualVAE(latent_dim=latent_d, photo_channels=cfg.PHOTO_CHANNELS).to(self.device)
        state = torch.load(vae_ckpt, map_location=self.device)
        self.vae.load_state_dict(state, strict=True)
        self.vae.eval()

        self.ddpm = LatentDDPM(
            latent_dim=latent_d,
            timesteps=ddpm_ts,
            beta_start=ddpm_b0,
            beta_end=ddpm_b1,
        ).to(self.device)
        state_d = torch.load(ddpm_ckpt, map_location=self.device)
        self.ddpm.load_state_dict(state_d, strict=True)
        self.ddpm.eval()

        if whale_noise_scale is None:
            whale_noise_scale = cfg.load_whale_noise_scale()
        self.whale_noise_scale = float(whale_noise_scale)

        self.sketch_transform = transforms.Compose(
            [
                transforms.Grayscale(),
                transforms.Resize((cfg.IMAGE_SIZE, cfg.IMAGE_SIZE)),
                transforms.ToTensor(),
            ]
        )
        self.to_pil = transforms.ToPILImage()

    def preprocess_sketch(self, image: Image.Image) -> torch.Tensor:
        if image.mode != "RGB":
            image = image.convert("RGB")
        return self.sketch_transform(image).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def generate_tensor(
        self,
        sketch_tensor: torch.Tensor,
        whale_noise_scale: float | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        scale = float(self.whale_noise_scale if whale_noise_scale is None else whale_noise_scale)
        vae_out, _, _ = self.vae(sketch_tensor)
        z0 = self.vae.encode(sketch_tensor)
        z_ref = self.ddpm.refine_latent(z0, noise_scale=scale)
        refined = self.vae.decode(z_ref)
        return vae_out, refined

    @torch.no_grad()
    def generate_from_pil(
        self,
        sketch_image: Image.Image,
        whale_noise_scale: float | None = None,
    ) -> Tuple[Image.Image, Image.Image]:
        x = self.preprocess_sketch(sketch_image)
        vae_t, out_t = self.generate_tensor(x, whale_noise_scale=whale_noise_scale)
        vae_img = self.to_pil(vae_t.squeeze(0).cpu().clamp(0, 1))
        out_img = self.to_pil(out_t.squeeze(0).cpu().clamp(0, 1))
        return vae_img, out_img


# Backward-compatible alias
SOLDSInference = SketchToFacePipeline

# Legacy constant used by older scripts
BEST_BETA = cfg.DEFAULT_WHALE_NOISE_SCALE
IMAGE_SIZE = cfg.IMAGE_SIZE
LATENT_DIM = cfg.load_vae_latent_dim()
TIMESTEPS, _, _ = cfg.load_ddpm_schedule()
