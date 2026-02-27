import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels)
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x + self.block(x))


class ResidualVAE(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()

        # ---------- ENCODER ----------
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1),   # 128 → 64
            nn.ReLU(),
            ResidualBlock(32),

            nn.Conv2d(32, 64, 4, 2, 1),  # 64 → 32
            nn.ReLU(),
            ResidualBlock(64),

            nn.Conv2d(64, 128, 4, 2, 1), # 32 → 16
            nn.ReLU(),
            nn.Flatten()
        )

        self.fc_mu = nn.Linear(128 * 16 * 16, latent_dim)
        self.fc_logvar = nn.Linear(128 * 16 * 16, latent_dim)

        # ---------- DECODER ----------
        self.fc_decode = nn.Linear(latent_dim, 128 * 16 * 16)

        self.decoder = nn.Sequential(
            nn.Unflatten(1, (128, 16, 16)),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),  # 16 → 32
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),   # 32 → 64
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1),    # 64 → 128
            nn.Sigmoid()
        )

    # ---------- LATENT SAMPLING ----------
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    # ---------- NEW ENCODE METHOD ----------
    def encode(self, x):
        encoded = self.encoder(x)
        mu = self.fc_mu(encoded)
        return mu  # return mean latent

    # ---------- DECODE METHOD ----------
    def decode(self, z):
        decoded = self.fc_decode(z)
        output = self.decoder(decoded)
        return output

    # ---------- FULL FORWARD ----------
    def forward(self, x):
        encoded = self.encoder(x)
        mu = self.fc_mu(encoded)
        logvar = self.fc_logvar(encoded)

        z = self.reparameterize(mu, logvar)
        output = self.decode(z)

        return output, mu, logvar