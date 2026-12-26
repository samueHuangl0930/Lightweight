"""Network definitions (Section IV-C-2 of the paper)."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def mlp(sizes: list[int]) -> nn.Sequential:
    """Fully connected layers with ReLU between them and a linear output."""
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class VAE(nn.Module):
    """Encoder 64-32 -> (mu, log variance); decoder 32-64 -> input.

    ``cond_dim > 0`` feeds a one-hot class to the decoder, which the CVAE-EVT baseline needs.
    """

    def __init__(self, in_dim: int, hidden: list[int], latent_dim: int, cond_dim: int = 0):
        super().__init__()
        self.backbone = nn.Sequential(mlp([in_dim, *hidden]), nn.ReLU())
        self.mu = nn.Linear(hidden[-1], latent_dim)
        self.logvar = nn.Linear(hidden[-1], latent_dim)
        self.decoder = mlp([latent_dim + cond_dim, *reversed(hidden), in_dim])
        self.latent_dim = latent_dim

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        h = self.backbone(x)
        return self.mu(h), self.logvar(h).clamp(-10, 10)

    @staticmethod
    def sample(mu: Tensor, logvar: Tensor) -> Tensor:
        """Reparameterisation trick, Eq. (5)."""
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

    def decode(self, z: Tensor, cond: Tensor | None = None) -> Tensor:
        return self.decoder(z if cond is None else torch.cat([z, cond], dim=1))


class TeacherHead(nn.Sequential):
    """C(z): four hidden layers of 128 and an output layer."""

    def __init__(self, latent_dim: int, hidden: list[int], n_classes: int):
        super().__init__(*mlp([latent_dim, *hidden, n_classes]))
        self.n_classes = n_classes


class StudentHead(nn.Sequential):
    """C_new(z): 128 -> n_classes -> n_classes.

    The middle layer has only ``n_classes`` units. With ReLU some of them die early in training
    and the head then merges whole classes for good, so that layer uses LeakyReLU. The paper
    does not name its activation.
    """

    def __init__(self, latent_dim: int, hidden: int, n_classes: int):
        super().__init__(
            nn.Linear(latent_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_classes),
            nn.LeakyReLU(0.1),
            nn.Linear(n_classes, n_classes),
        )
        self.n_classes = n_classes

    def init_from(self, teacher: nn.Sequential) -> None:
        """Start from the teacher's first layer, the only one with a matching shape."""
        source = teacher[0]
        if source.weight.shape == self[0].weight.shape:
            self[0].load_state_dict(source.state_dict())


class VAEClassifier(nn.Module):
    """The complete model: a VAE and a classification head on its latent space."""

    def __init__(self, vae: VAE, head: nn.Module):
        super().__init__()
        self.vae = vae
        self.head = head

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        mu, logvar = self.vae.encode(x)
        z = self.vae.sample(mu, logvar) if self.training else mu
        return self.head(z), self.vae.decode(z), mu, logvar


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
