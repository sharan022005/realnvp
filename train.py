# ==========================================
# PART 0: SETUP & DRIVE
# ==========================================
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

# Mount Drive to save models and access data
from google.colab import drive
drive.mount('/content/drive')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# PART 1: RealNVP MODEL
# ==========================================
class AffineCoupling(nn.Module):
    def __init__(self, dim, hidden_dim, mask):
        super().__init__()
        self.mask = mask
        self.s_net = nn.Sequential(nn.Linear(dim, hidden_dim), nn.LeakyReLU(), nn.Linear(hidden_dim, dim), nn.Tanh())
        self.t_net = nn.Sequential(nn.Linear(dim, hidden_dim), nn.LeakyReLU(), nn.Linear(hidden_dim, dim))

    def forward(self, x):
        x_m = x * self.mask
        s = self.s_net(x_m) * (1 - self.mask)
        t = self.t_net(x_m) * (1 - self.mask)
        z = x_m + (1 - self.mask) * (x * torch.exp(s) + t)
        return z, torch.sum(s, dim=1)

    def inverse(self, z):
        z_m = z * self.mask
        s = self.s_net(z_m) * (1 - self.mask)
        t = self.t_net(z_m) * (1 - self.mask)
        x = z_m + (1 - self.mask) * ((z - t) * torch.exp(-s))
        return x

class RealNVP(nn.Module):
    def __init__(self, dim, hidden_dim, num_layers):
        super().__init__()
        self.prior = torch.distributions.Normal(torch.zeros(dim).to(device), torch.ones(dim).to(device))
        self.layers = nn.ModuleList([
            AffineCoupling(dim, hidden_dim, (torch.arange(dim).float() % 2 if i % 2 == 0 else 1 - torch.arange(dim).float() % 2).to(device))
            for i in range(num_layers)
        ])

    def forward(self, x):
        log_det_tot = 0
        for layer in self.layers:
            x, log_det = layer(x)
            log_det_tot += log_det
        return x, log_det_tot

    def inverse(self, z):
        for layer in reversed(self.layers):
            z = layer.inverse(z)
        return z

# ==========================================
# PART 2: EBM MODEL
# ==========================================
class EBM(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 512), nn.LeakyReLU(0.2),
            nn.Linear(512, 256), nn.LeakyReLU(0.2),
            nn.Linear(256, 1)
        )
    def forward(self, x):
        return self.net(x.view(x.size(0), -1))

def sample_langevin(model, x, steps=60, step_size=0.1, noise_scale=0.01):
    x.requires_grad = True
    for _ in range(steps):
        energy = model(x)
        grad = torch.autograd.grad(energy.sum(), x)[0]
        x.data = x.data - 0.5 * step_size * grad + noise_scale * torch.randn_like(x)
    return x.detach()

# ==========================================
# PART 3: DATA & TRAINING
# ==========================================
transform = transforms.Compose([transforms.ToTensor(), transforms.Lambda(lambda x: x.view(-1))])
train_loader = DataLoader(datasets.MNIST(root='./data', train=True, download=True, transform=transform), batch_size=128, shuffle=True)

# Initialize Models
nvp = RealNVP(784, 512, 8).to(device)
ebm = EBM().to(device)

opt_nvp = optim.Adam(nvp.parameters(), lr=1e-3)
opt_ebm = optim.Adam(ebm.parameters(), lr=1e-4)

# Combined Training Loop
for epoch in range(1, 31):
    nvp.train(); ebm.train()
    pbar = tqdm(train_loader)
    for imgs, _ in pbar:
        imgs = imgs.to(device)
        
        # Train RealNVP
        z, log_det = nvp(imgs)
        loss_nvp = -(nvp.prior.log_prob(z).sum(dim=1) + log_det).mean()
        opt_nvp.zero_grad(); loss_nvp.backward(); opt_nvp.step()
        
        # Train EBM (Every other batch to save time if needed)
        fake_imgs = sample_langevin(ebm, torch.randn_like(imgs))
        loss_ebm = ebm(imgs).mean() - ebm(fake_imgs).mean()
        opt_ebm.zero_grad(); loss_ebm.backward(); opt_ebm.step()
        
        pbar.set_description(f"Epoch {epoch} | NVP Loss: {loss_nvp.item():.2f} | EBM Loss: {loss_ebm.item():.2f}")

# Save Weights
torch.save(nvp.state_dict(), 'realnvp_mnist.pth')
torch.save(ebm.state_dict(), 'ebm_mnist.pth')
