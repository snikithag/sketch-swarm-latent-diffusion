"""Compute MSE, PSNR, SSIM on a paired slice; report VAE vs DDPM refinement."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity as ssim
from torch.utils.data import DataLoader

import config as cfg
from inference import SketchToFacePipeline
from utils.dataloader import SketchPhotoDataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate sketch-to-face pipeline (VAE + latent DDPM).")
    p.add_argument("--max-samples", type=int, default=50)
    p.add_argument("--seed", type=int, default=cfg.GLOBAL_SEED)
    p.add_argument(
        "--save-json",
        type=Path,
        default=None,
        help="Optional path to write summary JSON (default: results/eval_summary.json if flag passed with no value).",
        nargs="?",
        const=cfg.RESULTS_DIR / "eval_summary.json",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg.set_seed(args.seed)
    cfg.ensure_dirs()

    dataset = SketchPhotoDataset(
        cfg.SKETCH_DIR,
        cfg.PHOTO_DIR,
        image_size=cfg.IMAGE_SIZE,
        max_samples=args.max_samples,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    infer = SketchToFacePipeline()

    mse_vae: list[float] = []
    mse_ref: list[float] = []
    psnr_ref: list[float] = []
    ssim_ref: list[float] = []

    for sketch, photo, _ in loader:
        sketch = sketch.to(infer.device)
        photo = photo.to(infer.device)

        vae_out, refined = infer.generate_tensor(sketch)

        m_v = F.mse_loss(vae_out, photo).item()
        m_r = F.mse_loss(refined, photo).item()
        mse_vae.append(m_v)
        mse_ref.append(m_r)
        psnr_ref.append(10 * math.log10(1.0 / (m_r + 1e-8)))

        pred_np = refined.squeeze(0).detach().cpu().permute(1, 2, 0).numpy()
        gt_np = photo.squeeze(0).detach().cpu().permute(1, 2, 0).numpy()
        ssim_ref.append(ssim(pred_np, gt_np, channel_axis=2, data_range=1.0))

    mean_vae = float(np.mean(mse_vae))
    mean_ref = float(np.mean(mse_ref))
    summary = {
        "n_samples": len(mse_ref),
        "mse_vae_mean": mean_vae,
        "mse_refined_mean": mean_ref,
        "mse_delta_vae_minus_refined": mean_vae - mean_ref,
        "psnr_refined_mean": float(np.mean(psnr_ref)),
        "ssim_refined_mean": float(np.mean(ssim_ref)),
        "whale_noise_scale": infer.whale_noise_scale,
    }

    print(f"Samples      : {summary['n_samples']}")
    print(f"Avg MSE (VAE): {mean_vae:.4f}")
    print(f"Avg MSE (VAE+DDPM): {mean_ref:.4f}")
    print(f"MSE improvement (VAE - refined): {summary['mse_delta_vae_minus_refined']:.4f}  (>0 means DDPM helped)")
    print(f"Avg PSNR (refined): {summary['psnr_refined_mean']:.4f}")
    print(f"Avg SSIM (refined): {summary['ssim_refined_mean']:.4f}")

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"Wrote {args.save_json}")


if __name__ == "__main__":
    main()
