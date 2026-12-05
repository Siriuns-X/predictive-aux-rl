"""A minimal Kimi Delta Attention (KDA) block, stepped one token at a time (pure PyTorch).

Per head, a K x V fast-weight state S is updated with a gated delta rule:
    S <- diag(alpha_t) S                         (per-key-channel decay, alpha_t = exp(g_t))
    S <- S + beta_t k_t (v_t - S^T k_t)^T        (delta rule: erase what was stored along k, write v)
    o_t = S^T q_t / sqrt(K)
q, k, v pass through a short causal depthwise convolution (SiLU); q, k are L2-normalised per head.
g_t = -exp(A_log) * softplus(f(x_t) + dt_bias). Output: per-head RMSNorm, sigmoid gate, projection.
Reference: Kimi Linear (Moonshot AI, 2025). The agent only ever runs T = 1 steps, so the naive
recurrence is all we need (no fused kernel).
"""
import math

import torch
import torch.nn.functional as F


class RMSNorm(torch.nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()).to(dt)


def l2n(x, eps=1e-6):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + eps)


def naive_kda(q, k, v, g, beta, S0=None):
    """q/k (B, T, H, K) already L2-normalised, v (B, T, H, V), g (B, T, H, K), beta (B, T, H) -> o (B, T, H, V), S (B, H, K, V)."""
    B, T, H, K = q.shape
    with torch.autocast(q.device.type, enabled=False):
        q, k, v, g, beta = (t.float() for t in (q, k, v, g, beta))
        S = q.new_zeros(B, H, K, v.shape[-1]) if S0 is None else S0.float()
        q = q * K ** -0.5
        out = []
        for t in range(T):
            S = S * g[:, t, ..., None].exp()
            kt = k[:, t]
            S = S + torch.einsum("bhk,bhv->bhkv", beta[:, t, :, None] * kt, v[:, t] - torch.einsum("bhk,bhkv->bhv", kt, S))
            out.append(torch.einsum("bhk,bhkv->bhv", q[:, t], S))
        return torch.stack(out, 1), S


class KDAMixer(torch.nn.Module):
    def __init__(self, d, heads, head_dim, conv=4):
        super().__init__()
        H, K = heads, head_dim
        self.H, self.K, self.ks = H, K, conv
        hk = H * K
        self.q, self.k, self.v = (torch.nn.Linear(d, hk, bias=False) for _ in range(3))
        self.conv = torch.nn.Conv1d(3 * hk, 3 * hk, conv, groups=3 * hk, bias=False)
        self.f = torch.nn.Sequential(torch.nn.Linear(d, K, bias=False), torch.nn.Linear(K, hk, bias=False))   # decay (low rank)
        self.b = torch.nn.Linear(d, H, bias=False)
        self.A_log = torch.nn.Parameter(torch.log(torch.empty(H).uniform_(1, 16)))
        dt = torch.exp(torch.empty(H, K).uniform_(math.log(1e-3), math.log(0.1)))
        self.dt_bias = torch.nn.Parameter((dt + torch.log(-torch.expm1(-dt))).flatten())   # inverse softplus: dt starts in [0.001, 0.1]
        self.gate = torch.nn.Sequential(torch.nn.Linear(d, K, bias=False), torch.nn.Linear(K, hk, bias=True))
        self.o_norm = torch.nn.Parameter(torch.ones(K))
        self.o = torch.nn.Linear(hk, d, bias=False)

    def init_weights(self, n_layers):
        for m in (self.q, self.k, self.v, self.b, self.f[0], self.f[1], self.gate[0], self.gate[1]):
            torch.nn.init.normal_(m.weight, std=0.02)
        torch.nn.init.zeros_(self.gate[1].bias)
        torch.nn.init.normal_(self.o.weight, std=0.02 / math.sqrt(2 * n_layers))

    def forward(self, x, st=None):
        """x (B, T, d); st = {"conv": (B, conv-1, 3HK), "S": (B, H, K, V)} or None (zeros)."""
        B, T, _ = x.shape
        H, K = self.H, self.K
        hk = H * K
        u = torch.cat([self.q(x), self.k(x), self.v(x)], -1)
        prev = st["conv"].to(u.dtype) if st is not None else u.new_zeros(B, self.ks - 1, 3 * hk)
        uc = torch.cat([prev, u], 1)
        y = F.silu(F.conv1d(uc.transpose(1, 2), self.conv.weight.to(u.dtype), groups=3 * hk).transpose(1, 2))
        q, k, v = (t.unflatten(-1, (H, K)) for t in y.split(hk, -1))
        f = self.f(x).float().unflatten(-1, (H, K))
        g = -self.A_log.exp()[:, None] * F.softplus(f + self.dt_bias.view(H, K))
        beta = torch.sigmoid(self.b(x).float())
        o, S = naive_kda(l2n(q), l2n(k), v, g, beta, st["S"].float() if st is not None else None)
        o = o.float()
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-5) * self.o_norm.float()
        o = o * torch.sigmoid(self.gate(x).float().unflatten(-1, (H, K)))
        return self.o(o.flatten(-2).to(x.dtype)), {"conv": uc[:, -(self.ks - 1):], "S": S}


class KDABlock(torch.nn.Module):
    """Pre-norm residual block: KDA mixer, then SwiGLU MLP."""

    def __init__(self, d, heads, head_dim, mlp):
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)
        self.mixer = KDAMixer(d, heads, head_dim)
        self.up = torch.nn.Linear(d, 2 * mlp, bias=False)
        self.down = torch.nn.Linear(mlp, d, bias=False)

    def forward(self, h, st=None):
        y, new = self.mixer(self.norm1(h), st)
        h = h + y
        a, b = self.up(self.norm2(h)).chunk(2, -1)
        return h + self.down(F.silu(a) * b), new
