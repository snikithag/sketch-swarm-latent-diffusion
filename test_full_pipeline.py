import torch
from models.residual_vae import ResidualVAE
from models.latent_diffusion import LatentDiffusion
from utils.dataloader import SketchPhotoDataset
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load dataset
dataset = SketchPhotoDataset("data/sketches", "data/photos")

# Load VAE
vae = ResidualVAE(latent_dim=64).to(device)
vae.load_state_dict(torch.load("checkpoints/vae.pth", map_location=device))
vae.eval()

# Load Diffusion
diffusion = LatentDiffusion(latent_dim=64).to(device)
diffusion.load_state_dict(torch.load("checkpoints/diffusion.pth", map_location=device))
diffusion.eval()

# Pick sample
sketch, photo = dataset[0]
sketch_input = sketch.unsqueeze(0).to(device)

with torch.no_grad():
    # Original VAE output
    recon_vae, _, _ = vae(sketch_input)

    # Latent extraction
    latent = vae.encode(sketch_input)

    # Add noise
    noisy_latent = diffusion.add_noise(latent, beta=0.05)

    # Denoise
    refined_latent = diffusion(noisy_latent)

    # Decode refined latent
    refined_output = vae.decode(refined_latent)

# Move to CPU
recon_vae = recon_vae.squeeze().cpu()
refined_output = refined_output.squeeze().cpu()
photo = photo

# Plot
plt.figure(figsize=(12,4))

plt.subplot(1,4,1)
plt.title("Sketch")
plt.imshow(sketch.squeeze(), cmap="gray")

plt.subplot(1,4,2)
plt.title("Original")
plt.imshow(photo.permute(1,2,0))

plt.subplot(1,4,3)
plt.title("VAE Output")
plt.imshow(recon_vae.permute(1,2,0))

plt.subplot(1,4,4)
plt.title("VAE + Diffusion")
plt.imshow(refined_output.permute(1,2,0))

plt.show()