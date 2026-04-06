"""
Central configuration for sketch-to-face training, optimization, and inference.
Override paths via environment variables for different machines.
"""
from __future__ import annotations

import csv
import json
import os
import random
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

# -----------------------------------------------------------------------------
# Paths (project root = parent of this file)
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("SKETCH_SWARM_DATA", PROJECT_ROOT / "data"))
SKETCH_DIR = Path(os.environ.get("SKETCH_SWARM_SKETCHES", DATA_DIR / "sketches"))
PHOTO_DIR = Path(os.environ.get("SKETCH_SWARM_PHOTOS", DATA_DIR / "photos"))
CHECKPOINT_DIR = Path(os.environ.get("SKETCH_SWARM_CKPT", PROJECT_ROOT / "checkpoints"))
RESULTS_DIR = Path(os.environ.get("SKETCH_SWARM_RESULTS", PROJECT_ROOT / "results"))

VAE_CKPT = CHECKPOINT_DIR / "vae.pth"
VAE_BEST_CKPT = CHECKPOINT_DIR / "vae_best.pth"
VAE_HPARAMS_JSON = CHECKPOINT_DIR / "vae_hparams.json"
DDPM_CKPT = CHECKPOINT_DIR / "ddpm.pth"
DDPM_BEST_CKPT = CHECKPOINT_DIR / "ddpm_best.pth"
DDPM_HPARAMS_JSON = CHECKPOINT_DIR / "ddpm_hparams.json"
# Inference: prefer best-val checkpoints (lower recon / noise MSE during training).
USE_BEST_CKPT_INFERENCE = os.environ.get("USE_BEST_CKPT_INFERENCE", "1").strip().lower() in ("1", "true", "yes")
WHALE_PARAMS_JSON = RESULTS_DIR / "best_whale_params.json"

# -----------------------------------------------------------------------------
# Image / model shape
# -----------------------------------------------------------------------------
IMAGE_SIZE = 128
SKETCH_CHANNELS = 1
PHOTO_CHANNELS = 3
LATENT_DIM = 64

# -----------------------------------------------------------------------------
# Training defaults (CPU-friendly; increase on GPU)
# -----------------------------------------------------------------------------
VAE_BATCH_SIZE = int(os.environ.get("VAE_BATCH_SIZE", "8"))
VAE_LR = 1e-3
VAE_EPOCHS = int(os.environ.get("VAE_EPOCHS", "15"))
VAE_KL_WEIGHT = 1e-4
# Linear KL ramp: 0 disables (full KL weight from epoch 1). Helps early training stability.
VAE_KL_WARMUP_EPOCHS = int(os.environ.get("VAE_KL_WARMUP_EPOCHS", "5"))
# Clamp Gaussian log-variance in the encoder (prevents exp() blow-ups during training).
VAE_LOGVAR_MIN = float(os.environ.get("VAE_LOGVAR_MIN", "-8.0"))
VAE_LOGVAR_MAX = float(os.environ.get("VAE_LOGVAR_MAX", "8.0"))

GLOBAL_SEED = int(os.environ.get("SEED", "42"))

DDPM_TIMESTEPS = int(os.environ.get("DDPM_TIMESTEPS", "100"))
DDPM_BATCH_SIZE = int(os.environ.get("DDPM_BATCH_SIZE", "16"))
DDPM_LR = 2e-4
DDPM_EPOCHS = int(os.environ.get("DDPM_EPOCHS", "20"))

# Beta schedule (linear); DDPM registers derived tensors as buffers
DDPM_BETA_START = 1e-4
DDPM_BETA_END = 2e-2

DATALOADER_NUM_WORKERS = int(os.environ.get("DATALOADER_NUM_WORKERS", "0"))
_ms = os.environ.get("MAX_DATASET_SAMPLES", "").strip()
MAX_DATASET_SAMPLES: int | None = int(_ms) if _ms.isdigit() else None  # cap dataset size for quick runs

# -----------------------------------------------------------------------------
# Whale optimization (noise scale on forward diffusion / refinement)
# -----------------------------------------------------------------------------
WOA_WHALES = int(os.environ.get("WOA_WHALES", "8"))
WOA_ITERATIONS = int(os.environ.get("WOA_ITERATIONS", "12"))
WOA_NOISE_SCALE_LOW = float(os.environ.get("WOA_NOISE_LOW", "0.3"))
WOA_NOISE_SCALE_HIGH = float(os.environ.get("WOA_NOISE_HIGH", "1.8"))
WOA_VAL_SAMPLES = int(os.environ.get("WOA_VAL_SAMPLES", "12"))

# Fallback if JSON missing (must lie in search bounds used by optimize_beta)
DEFAULT_WHALE_NOISE_SCALE = float(os.environ.get("DEFAULT_WHALE_NOISE_SCALE", "1.0"))


def load_vae_latent_dim() -> int:
    ld = LATENT_DIM
    if VAE_HPARAMS_JSON.is_file():
        try:
            with open(VAE_HPARAMS_JSON, encoding="utf-8") as f:
                vh = json.load(f)
            ld = int(vh.get("latent_dim", ld))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass
    return ld


def load_ddpm_schedule() -> tuple[int, float, float]:
    """(timesteps, beta_start, beta_end) matching trained checkpoint."""
    ts, b0, b1 = DDPM_TIMESTEPS, DDPM_BETA_START, DDPM_BETA_END
    if DDPM_HPARAMS_JSON.is_file():
        try:
            with open(DDPM_HPARAMS_JSON, encoding="utf-8") as f:
                h = json.load(f)
            ts = int(h.get("timesteps", ts))
            b0 = float(h.get("beta_start", b0))
            b1 = float(h.get("beta_end", b1))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass
    return ts, b0, b1


def resolve_vae_ckpt_for_inference() -> Path:
    if USE_BEST_CKPT_INFERENCE and VAE_BEST_CKPT.is_file():
        return VAE_BEST_CKPT
    return VAE_CKPT


def resolve_ddpm_ckpt_for_inference() -> Path:
    if USE_BEST_CKPT_INFERENCE and DDPM_BEST_CKPT.is_file():
        return DDPM_BEST_CKPT
    return DDPM_CKPT


def load_whale_noise_scale() -> float:
    """Load WOA-optimized latent noise scale; fall back to DEFAULT_WHALE_NOISE_SCALE."""
    path = WHALE_PARAMS_JSON
    if not path.is_file():
        return DEFAULT_WHALE_NOISE_SCALE
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return float(data.get("best_noise_scale", DEFAULT_WHALE_NOISE_SCALE))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return DEFAULT_WHALE_NOISE_SCALE


def ensure_dirs() -> None:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int | None = None) -> int:
    """Make runs reproducible within typical PyTorch + NumPy limits (not bit-identical across all ops)."""
    s = GLOBAL_SEED if seed is None else int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    return s


def append_metrics_csv(stem: str, row: Mapping[str, Any]) -> None:
    """Append one training row to results/{stem}_metrics.csv (creates header on first write)."""
    ensure_dirs()
    path = RESULTS_DIR / f"{stem}_metrics.csv"
    fieldnames = list(row.keys())
    new_file = not path.is_file()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if new_file:
            w.writeheader()
        w.writerow({k: row[k] for k in fieldnames})
