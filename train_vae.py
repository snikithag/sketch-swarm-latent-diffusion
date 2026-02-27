import torch
from torch.utils.data import DataLoader
from models.residual_vae import ResidualVAE
from utils.dataloader import SketchPhotoDataset
from tqdm import tqdm
import os

def train():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading dataset...")
    dataset = SketchPhotoDataset("data/sketches", "data/photos")

    print("Dataset size:", len(dataset))

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0   # Windows safe
    )

    model = ResidualVAE(latent_dim=64).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
    criterion = torch.nn.MSELoss()

    epochs = 3

    for epoch in range(epochs):
        total_loss = 0

        for sketch, photo in tqdm(loader):
            sketch = sketch.to(device)
            photo = photo.to(device)

            recon, mu, logvar = model(sketch)

            recon_loss = criterion(recon, photo)
            kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

            loss = recon_loss + 0.0001 * kl_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(loader)}")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/vae.pth")

    print("Training complete and model saved.")

if __name__ == "__main__":
    train()