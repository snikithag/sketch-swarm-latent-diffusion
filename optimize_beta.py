import torch
import numpy as np
from models.residual_vae import ResidualVAE
from models.ddpm_latent import DDPM
from models.whale_optimizer import WhaleOptimizer
from utils.dataloader import SketchPhotoDataset
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load dataset (small subset)
dataset = SketchPhotoDataset("data/sketches", "data/photos")
sketch, photo = dataset[0]
sketch = sketch.unsqueeze(0).to(device)
photo = photo.unsqueeze(0).to(device)

# Load models
vae = ResidualVAE(latent_dim=64).to(device)
vae.load_state_dict(torch.load("checkpoints/vae.pth", map_location=device))
vae.eval()

ddpm = DDPM(latent_dim=64, timesteps=100).to(device)
ddpm.load_state_dict(torch.load("checkpoints/ddpm.pth", map_location=device))
ddpm.eval()


# Objective: minimize reconstruction error after refinement
def objective(beta_value):
    beta_value = float(beta_value)

    with torch.no_grad():
        latent = vae.encode(sketch)

        z = latent + beta_value * torch.randn_like(latent)

        for t in reversed(range(ddpm.timesteps)):
            t_tensor = torch.full((z.shape[0],), t, device=device, dtype=torch.long)
            predicted_noise = ddpm(z, t_tensor)

            alpha = ddpm.alpha[t]
            alpha_hat = ddpm.alpha_hat[t]
            beta = ddpm.beta[t]

            z = (1 / torch.sqrt(alpha)) * (
                z - ((1 - alpha) / torch.sqrt(1 - alpha_hat)) * predicted_noise
            )

        refined = vae.decode(z)

        loss = F.mse_loss(refined, photo)

    return loss.item()


# Run Whale Optimization
optimizer = WhaleOptimizer(
    objective_function=objective,
    bounds=(0.05, 0.5),   # Search range for beta scaling
    whales=6,
    iterations=6
)

best_beta, best_score = optimizer.optimize()

print("Best Beta Found:", best_beta)
print("Best Score:", best_score)