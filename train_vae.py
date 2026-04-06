"""Train residual VAE: sketch -> RGB face reconstruction with KL + L1/MSE (+ optional VGG perceptual)."""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

import config as cfg
from models.perceptual_loss import VGGPerceptualLoss
from models.residual_vae import ResidualVAE
from utils.dataloader import SketchPhotoDataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Residual VAE for sketch-to-face.")
    p.add_argument("--epochs", type=int, default=cfg.VAE_EPOCHS)
    p.add_argument("--batch-size", type=int, default=cfg.VAE_BATCH_SIZE)
    p.add_argument("--lr", type=float, default=cfg.VAE_LR)
    p.add_argument("--kl-weight", type=float, default=cfg.VAE_KL_WEIGHT)
    p.add_argument("--kl-warmup-epochs", type=int, default=cfg.VAE_KL_WARMUP_EPOCHS)
    p.add_argument("--latent-dim", type=int, default=cfg.LATENT_DIM)
    p.add_argument("--seed", type=int, default=cfg.GLOBAL_SEED)
    p.add_argument("--l1-weight", type=float, default=0.6, help="Pixel L1 weight (sharper edges).")
    p.add_argument("--mse-weight", type=float, default=0.4, help="Pixel MSE weight.")
    p.add_argument(
        "--perceptual-weight",
        type=float,
        default=0.06,
        help="VGG perceptual term (0 disables extra network; needs torchvision).",
    )
    p.add_argument(
        "--no-logvar-clamp",
        action="store_true",
        help="Disable encoder log-variance clamping (less stable; not recommended).",
    )
    p.add_argument("--resume", type=str, default="", help="Path to vae_train.pt.")
    return p.parse_args()


def train() -> None:
    args = parse_args()
    cfg.set_seed(args.seed)
    cfg.ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    lv_min = None if args.no_logvar_clamp else cfg.VAE_LOGVAR_MIN
    lv_max = None if args.no_logvar_clamp else cfg.VAE_LOGVAR_MAX
    model = ResidualVAE(
        latent_dim=args.latent_dim,
        photo_channels=cfg.PHOTO_CHANNELS,
        logvar_min=lv_min,
        logvar_max=lv_max,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    perc_loss_fn: VGGPerceptualLoss | None = None
    if args.perceptual_weight > 0:
        print("Using VGG perceptual loss (downloads ImageNet weights on first run).")
        perc_loss_fn = VGGPerceptualLoss(device)

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt.get("epoch", -1)) + 1

    best_recon_combined = float("inf")
    ckpt_path = cfg.CHECKPOINT_DIR / "vae.pth"
    train_ckpt = cfg.CHECKPOINT_DIR / "vae_train.pt"

    for epoch in range(start_epoch, args.epochs):
        if args.kl_warmup_epochs > 0:
            kl_scale = min(1.0, (epoch + 1) / float(args.kl_warmup_epochs))
        else:
            kl_scale = 1.0
        kl_w_eff = args.kl_weight * kl_scale

        model.train()
        total_loss = 0.0
        total_recon_c = 0.0
        total_kl = 0.0
        total_perc = 0.0
        n_batches = 0
        pbar = tqdm(loader, desc=f"VAE epoch {epoch+1}/{args.epochs}")
        for sketch, photo, _ in pbar:
            sketch = sketch.to(device, non_blocking=True)
            photo = photo.to(device, non_blocking=True)

            recon, mu, logvar = model(sketch)
            l1 = F.l1_loss(recon, photo)
            mse = F.mse_loss(recon, photo)
            recon_combined = args.l1_weight * l1 + args.mse_weight * mse
            if perc_loss_fn is not None:
                p_loss = perc_loss_fn(recon, photo)
                recon_combined = recon_combined + args.perceptual_weight * p_loss
            else:
                p_loss = torch.zeros((), device=device)

            kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_combined + kl_w_eff * kl_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            total_recon_c += recon_combined.item()
            total_kl += kl_loss.item()
            total_perc += float(p_loss.item())
            n_batches += 1
            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                recon=f"{recon_combined.item():.4f}",
                kl=f"{kl_loss.item():.2f}",
                kl_w=f"{kl_w_eff:.2e}",
            )

        scheduler.step()
        denom = max(1, n_batches)
        avg_loss = total_loss / denom
        avg_recon_c = total_recon_c / denom
        avg_kl = total_kl / denom
        avg_perc = total_perc / denom
        lr_now = scheduler.get_last_lr()[0]
        print(
            f"Epoch {epoch+1}/{args.epochs} | loss={avg_loss:.5f} recon*={avg_recon_c:.5f} "
            f"kl={avg_kl:.3f} perc_mean={avg_perc:.4f} kl_w_eff={kl_w_eff:.2e} lr={lr_now:.2e}"
        )

        cfg.append_metrics_csv(
            "vae",
            {
                "epoch": epoch + 1,
                "lr": lr_now,
                "loss_mean": round(avg_loss, 6),
                "recon_combined_mean": round(avg_recon_c, 6),
                "kl_mean": round(avg_kl, 4),
                "perc_mean": round(avg_perc, 6),
                "kl_weight_effective": kl_w_eff,
                "kl_scale": kl_scale,
            },
        )

        torch.save(model.state_dict(), ckpt_path)
        torch.save(
            {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict()},
            train_ckpt,
        )
        if avg_recon_c < best_recon_combined:
            best_recon_combined = avg_recon_c
            torch.save(model.state_dict(), cfg.VAE_BEST_CKPT)
            print(f"  -> new best recon* {best_recon_combined:.5f} -> {cfg.VAE_BEST_CKPT.name}")

    vae_hp = {
        "latent_dim": args.latent_dim,
        "image_size": cfg.IMAGE_SIZE,
        "photo_channels": cfg.PHOTO_CHANNELS,
        "logvar_clamp": None if args.no_logvar_clamp else [cfg.VAE_LOGVAR_MIN, cfg.VAE_LOGVAR_MAX],
        "kl_warmup_epochs": args.kl_warmup_epochs,
        "seed": args.seed,
        "l1_weight": args.l1_weight,
        "mse_weight": args.mse_weight,
        "perceptual_weight": args.perceptual_weight,
    }
    with open(cfg.VAE_HPARAMS_JSON, "w", encoding="utf-8") as f:
        json.dump(vae_hp, f, indent=2)

    infer_path = cfg.resolve_vae_ckpt_for_inference()
    print(f"Saved last epoch to {ckpt_path}")
    print(f"Best recon* checkpoint: {cfg.VAE_BEST_CKPT} (inference uses: {infer_path.name})")


if __name__ == "__main__":
    train()
