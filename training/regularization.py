"""SIGReg from Stable Deep RL via Isotropic Gaussian Representations.

Vectorized equivalent of the author's PQN implementation at the pinned commit:
https://github.com/asahebpa/IsoGaussian-DRL/blob/26486bc5158ec716a6f38105f2a8687270ff6b6d/pqn.py
Matches the empirical characteristic function to exp(-t^2/2), averaged over
random unit projections and the frequency grid, with both real/imaginary parts.
"""

from runtime.paths import PROJECT_ROOT, resource_path

import torch
from torch import nn

SIGREG_REPOSITORY = "https://github.com/asahebpa/IsoGaussian-DRL"
SIGREG_COMMIT = "26486bc5158ec716a6f38105f2a8687270ff6b6d"
SIGREG_PAPER = "https://arxiv.org/abs/2602.19373"


class SIGReg(nn.Module):
    def __init__(self, embedding_dim, num_slices=16, num_t=8, t_max=5.0):
        super().__init__()
        if embedding_dim < 1 or num_slices < 1 or num_t < 2 or t_max <= 0:
            raise ValueError("Invalid SIGReg dimensions or frequency grid")
        self.embedding_dim = embedding_dim
        self.num_slices = num_slices
        self.register_buffer("t_grid", torch.linspace(-t_max, t_max, steps=num_t))

    def forward(self, embeddings):
        if (embeddings.ndim != 2 or embeddings.shape[1] != self.embedding_dim
                or embeddings.shape[0] == 0):
            raise ValueError("SIGReg expects a nonempty (batch, embedding_dim) tensor")
        directions = torch.randn(self.num_slices, self.embedding_dim,
                                 device=embeddings.device, dtype=embeddings.dtype)
        directions = directions / (directions.norm(dim=1, keepdim=True) + 1e-12)
        projected = (embeddings @ directions.t()).t()  # (slices, batch)
        frequencies = self.t_grid.to(embeddings)
        phase = frequencies[:, None, None] * projected[None, :, :]
        empirical_real = phase.cos().mean(dim=-1)
        empirical_imaginary = phase.sin().mean(dim=-1)
        target = torch.exp(-0.5 * frequencies.square())[:, None]
        real_loss = (empirical_real - target).square().mean()
        imaginary_loss = empirical_imaginary.square().mean()
        return real_loss + imaginary_loss, real_loss, imaginary_loss
