import torch
from torch.utils.data import DataLoader
from models.residual_vae import ResidualVAE
from models.ddpm_latent import DDPM
from utils.dataloader import SketchPhotoDataset
from tqdm import tqdm
import os

def train():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = SketchPhotoDataset("data/sketches", "data/photos")
    loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)

    # Load trained VAE
    vae = ResidualVAE(latent_dim=64).to(device)
    vae.load_state_dict(torch.load("checkpoints/vae.pth", map_location=device))
    vae.eval()

    ddpm = DDPM(latent_dim=64, timesteps=100).to(device)

    optimizer = torch.optim.Adam(ddpm.parameters(), lr=0.001)

    epochs = 3

    for epoch in range(epochs):
        total_loss = 0

        for sketch, _ in tqdm(loader):
            sketch = sketch.to(device)

            with torch.no_grad():
                latent = vae.encode(sketch)

            t = torch.randint(0, ddpm.timesteps, (latent.shape[0],), device=device)

            noisy_latent, noise = ddpm.add_noise(latent, t)

            predicted_noise = ddpm(noisy_latent, t)

            loss = torch.nn.functional.mse_loss(predicted_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(loader)}")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(ddpm.state_dict(), "checkpoints/ddpm.pth")

    print("DDPM training complete.")

if __name__ == "__main__":
    train()