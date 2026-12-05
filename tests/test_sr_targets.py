"""lambda = 1: discounted sum to the segment end, then bootstrap; lambda = 0: one-step bootstrap; no bootstrap past episode end."""
import torch

from par.train import sr_targets


def test_sr_targets():
    torch.manual_seed(0)
    T, B, C, g = 6, 2, 3, 0.8
    phi, psi = torch.randn(T, B, C), torch.randn(T, B, C)
    done = torch.zeros(T, B, dtype=torch.bool)
    G1 = sr_targets(phi, psi, done, g, 1.0)
    want = sum((1 - g) * g ** k * phi[2 + k] for k in range(T - 2)) + g ** (T - 2) * psi[-1]
    assert torch.allclose(G1[2], want, atol=1e-5)
    G0 = sr_targets(phi, psi, done, g, 0.0)
    assert torch.allclose(G0[2], (1 - g) * phi[2] + g * psi[2], atol=1e-6)
    done[3, 0] = True
    Gd = sr_targets(phi, psi, done, g, 1.0)
    assert torch.allclose(Gd[3, 0], (1 - g) * phi[3, 0], atol=1e-6)
