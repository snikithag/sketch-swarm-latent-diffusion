"""Train latent DDPM on VAE latents (noise prediction objective)."""
from __future__ import annotations

import argparse
import json

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import config as cfg
from models.ddpm_latent import LatentDDPM
from models.residual_vae import ResidualVAE
from utils.dataloader import SketchPhotoDataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train latent DDPM conditioned on sketch latents.")
    p.add_argument("--epochs", type=int, default=cfg.DDPM_EPOCHS)
    p.add_argument("--batch-size", type=int, default=cfg.DDPM_BATCH_SIZE)
    p.add_argument("--lr", type=float, default=cfg.DDPM_LR)
    p.add_argument("--timesteps", type=int, default=cfg.DDPM_TIMESTEPS)
    p.add_argument("--seed", type=int, default=cfg.GLOBAL_SEED)
    p.add_argument("--resume", type=str, default="")
    return p.parse_args()


def train() -> None:
    args = parse_args()
    cfg.set_seed(args.seed)
    cfg.ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vae_path = cfg.resolve_vae_ckpt_for_inference()
    if not vae_path.is_file():
        raise FileNotFoundError(f"Train VAE first; missing {vae_path}")

    dataset = SketchPhotoDataset(
        cfg.SKETCH_DIR,
        cfg.PHOTO_DIR,
        image_size=cfg.IMAGE_SIZE,
        max_samples=cfg.MAX_DATASET_SAMPLES,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=cfg.DATALOADER_NUM_WORKERS,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )

    latent_d = cfg.load_vae_latent_dim()
    vae = ResidualVAE(latent_dim=latent_d, photo_channels=cfg.PHOTO_CHANNELS).to(device)
    vae.load_state_dict(torch.load(vae_path, map_location=device), strict=True)
    vae.eval()

    ddpm = LatentDDPM(
        latent_dim=latent_d,
        timesteps=args.timesteps,
        beta_start=cfg.DDPM_BETA_START,
        beta_end=cfg.DDPM_BETA_END,
    ).to(device)

    optimizer = torch.optim.AdamW(ddpm.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        ddpm.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt.get("epoch", -1)) + 1

    best_loss = float("inf")
    out_path = cfg.CHECKPOINT_DIR / "ddpm.pth"
    train_ckpt = cfg.CHECKPOINT_DIR / "ddpm_train.pt"

    for epoch in range(start_epoch, args.epochs):
        ddpm.train()
        total = 0.0
        pbar = tqdm(loader, desc=f"DDPM epoch {epoch+1}/{args.epochs}")
        for sketch, _, _ in pbar:
            sketch = sketch.to(device, non_blocking=True)
            with torch.no_grad():
                mu, logvar = vae.encode_distribution(sketch)
                z0 = vae.reparameterize(mu, logvar)

            loss = ddpm.training_step_loss(z0)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddpm.parameters(), max_norm=1.0)
            optimizer.step()
            total += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.5f}")

        scheduler.step()
        avg = total / max(1, len(loader))
        lr_now = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch+1}/{args.epochs} | noise_mse={avg:.6f} | lr={lr_now:.2e}")

        cfg.append_metrics_csv(
            "ddpm",
            {
                "epoch": epoch + 1,
                "lr": lr_now,
                "noise_mse_mean": round(avg, 8),
                "timesteps": args.timesteps,
                "seed": args.seed,
            },
        )

        torch.save(ddpm.state_dict(), out_path)
        torch.save(
            {"epoch": epoch, "model": ddpm.state_dict(), "optimizer": optimizer.state_dict()},
            train_ckpt,
        )
        if avg < best_loss:
            best_loss = avg
            torch.save(ddpm.state_dict(), cfg.CHECKPOINT_DIR / "ddpm_best.pth")

    hparams = {
        "latent_dim": latent_d,
        "timesteps": args.timesteps,
        "beta_start": cfg.DDPM_BETA_START,
        "beta_end": cfg.DDPM_BETA_END,
        "seed": args.seed,
    }
    with open(cfg.DDPM_HPARAMS_JSON, "w", encoding="utf-8") as f:
        json.dump(hparams, f, indent=2)

    print(f"Saved DDPM weights to {out_path}")
    print(f"Inference will load DDPM from: {cfg.resolve_ddpm_ckpt_for_inference()}")


if __name__ == "__main__":
    train()
