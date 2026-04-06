"""
Whale Optimization: tune latent forward noise scale for DDPM refinement.

The objective is validation MSE between the refined RGB output and the paired photo,
so the optimizer directly targets perceptual fidelity of the full pipeline.
"""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F

import config as cfg
from models.ddpm_latent import LatentDDPM
from models.residual_vae import ResidualVAE
from models.whale_optimizer import WhaleOptimizer
from utils.dataloader import SketchPhotoDataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="WOA hyperparameter search for latent noise scale.")
    p.add_argument("--whales", type=int, default=cfg.WOA_WHALES)
    p.add_argument("--iterations", type=int, default=cfg.WOA_ITERATIONS)
    p.add_argument("--low", type=float, default=cfg.WOA_NOISE_SCALE_LOW)
    p.add_argument("--high", type=float, default=cfg.WOA_NOISE_SCALE_HIGH)
    p.add_argument("--val-samples", type=int, default=cfg.WOA_VAL_SAMPLES)
    p.add_argument("--seed", type=int, default=cfg.GLOBAL_SEED, help="RNG seed (PyTorch + NumPy + WOA).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg.set_seed(args.seed)
    cfg.ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vae_p = cfg.resolve_vae_ckpt_for_inference()
    ddpm_p = cfg.resolve_ddpm_ckpt_for_inference()
    if not vae_p.is_file() or not ddpm_p.is_file():
        raise FileNotFoundError(
            f"Need VAE+DDPM checkpoints (train_vae then train_ddpm). Tried:\n  {vae_p}\n  {ddpm_p}"
        )

    ddpm_ts, ddpm_b0, ddpm_b1 = cfg.load_ddpm_schedule()
    latent_d = cfg.load_vae_latent_dim()

    dataset = SketchPhotoDataset(
        cfg.SKETCH_DIR,
        cfg.PHOTO_DIR,
        image_size=cfg.IMAGE_SIZE,
        max_samples=max(args.val_samples * 4, args.val_samples),
    )

    vae = ResidualVAE(latent_dim=latent_d, photo_channels=cfg.PHOTO_CHANNELS).to(device)
    vae.load_state_dict(torch.load(vae_p, map_location=device), strict=True)
    vae.eval()

    ddpm = LatentDDPM(
        latent_dim=latent_d,
        timesteps=ddpm_ts,
        beta_start=ddpm_b0,
        beta_end=ddpm_b1,
    ).to(device)
    ddpm.load_state_dict(torch.load(ddpm_p, map_location=device), strict=True)
    ddpm.eval()

    # Fixed validation batch tensors (deterministic encode for fair comparison)
    sketches: list[torch.Tensor] = []
    photos: list[torch.Tensor] = []
    for i in range(min(args.val_samples, len(dataset))):
        sk, ph, _ = dataset[i]
        sketches.append(sk)
        photos.append(ph)
    sketch_batch = torch.stack(sketches, dim=0).to(device)
    photo_batch = torch.stack(photos, dim=0).to(device)

    with torch.no_grad():
        z0_batch = vae.encode(sketch_batch)

    def objective(noise_scale: float) -> float:
        with torch.no_grad():
            z_ref = ddpm.refine_latent(z0_batch, noise_scale=float(noise_scale))
            out = vae.decode(z_ref)
            return float(F.mse_loss(out, photo_batch).item())

    woa = WhaleOptimizer(
        objective_function=objective,
        bounds=(args.low, args.high),
        whales=args.whales,
        iterations=args.iterations,
        seed=args.seed,
    )
    best_noise_scale, best_score = woa.optimize()

    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = cfg.WHALE_PARAMS_JSON
    payload = {
        "best_noise_scale": best_noise_scale,
        "best_mse": best_score,
        "bounds": [args.low, args.high],
        "whales": args.whales,
        "iterations": args.iterations,
        "val_samples": len(sketches),
        "seed": args.seed,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("=== Whale Optimization (latent DDPM noise scale) ===")
    print(f"Best noise_scale: {best_noise_scale:.6f}")
    print(f"Best validation MSE: {best_score:.6f}")
    print(f"Saved parameters to {out_json}")


if __name__ == "__main__":
    main()
