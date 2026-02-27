import torch
from models.residual_vae import ResidualVAE
from utils.dataloader import SketchPhotoDataset
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dataset = SketchPhotoDataset("data/sketches", "data/photos")

model = ResidualVAE(latent_dim=64).to(device)
model.load_state_dict(torch.load("checkpoints/vae.pth", map_location=device))
model.eval()

sketch, photo = dataset[0]
sketch = sketch.unsqueeze(0).to(device)

with torch.no_grad():
    recon, _, _ = model(sketch)

recon = recon.squeeze().cpu()
photo = photo

plt.figure(figsize=(8,4))

plt.subplot(1,3,1)
plt.title("Sketch")
plt.imshow(sketch.squeeze().cpu(), cmap="gray")

plt.subplot(1,3,2)
plt.title("Original")
plt.imshow(photo.permute(1,2,0))

plt.subplot(1,3,3)
plt.title("Reconstruction")
plt.imshow(recon.permute(1,2,0))

plt.show()