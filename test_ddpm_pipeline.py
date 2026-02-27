import torch
from models.residual_vae import ResidualVAE
from models.ddpm_latent import DDPM
from utils.dataloader import SketchPhotoDataset
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load dataset
dataset = SketchPhotoDataset("data/sketches", "data/photos")

# Load VAE
vae = ResidualVAE(latent_dim=64).to(device)
vae.load_state_dict(torch.load("checkpoints/vae.pth", map_location=device))
vae.eval()

# Load DDPM
ddpm = DDPM(latent_dim=64, timesteps=100).to(device)
ddpm.load_state_dict(torch.load("checkpoints/ddpm.pth", map_location=device))
ddpm.eval()

# Pick sample
sketch, photo = dataset[0]
sketch_input = sketch.unsqueeze(0).to(device)

with torch.no_grad():
    # Encode to latent
    latent = vae.encode(sketch_input)

    # Start from noisy latent (strong noise)
    z = latent + 0.3 * torch.randn_like(latent)

    # Reverse diffusion process
    for t in reversed(range(ddpm.timesteps)):
        t_tensor = torch.full((z.shape[0],), t, device=device, dtype=torch.long)

        predicted_noise = ddpm(z, t_tensor)

        alpha = ddpm.alpha[t]
        alpha_hat = ddpm.alpha_hat[t]
        beta = ddpm.beta[t]

        z = (1 / torch.sqrt(alpha)) * (
            z - ((1 - alpha) / torch.sqrt(1 - alpha_hat)) * predicted_noise
        )

        if t > 0:
            noise = torch.randn_like(z)
            z += torch.sqrt(beta) * noise

    refined_latent = z

    # Decode refined latent
    generated = vae.decode(refined_latent)

# Move to CPU
generated = generated.squeeze().cpu()
photo = photo

plt.figure(figsize=(10,4))

plt.subplot(1,3,1)
plt.title("Sketch")
plt.imshow(sketch.squeeze(), cmap="gray")

plt.subplot(1,3,2)
plt.title("Original")
plt.imshow(photo.permute(1,2,0))

plt.subplot(1,3,3)
plt.title("DDPM Output")
plt.imshow(generated.permute(1,2,0))

plt.show()