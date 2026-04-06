"""
Legacy one-step latent denoiser trainer (not DDPM).

This project standardizes on `train_ddpm.py` + `models/ddpm_latent.py`.
Kept only so older references fail loudly with guidance.
"""
from __future__ import annotations

import sys


def main() -> None:
    print(
        "train_diffusion.py is deprecated.\n"
        "Use: python train_ddpm.py\n"
        "The latent DDPM implements proper forward/reverse diffusion with noise prediction."
    )
    sys.exit(1)


if __name__ == "__main__":
    main()
