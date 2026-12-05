"""The agent: a small recurrent pixel-based actor-critic, trained from scratch.

    z_t   = CNN(obs_t)                         (eye, 32x32 -> d_z)
    x_t   = W_v z_t + E[a_{t-1}]               (visual part + read-back of the previous action)
    h_t   = KDA core (2 blocks), stepped once per environment step, state carried across steps
    m_t   = RMSNorm(h_t)                       ("core output")
    pi(a | m_t) linear, V(m_t) MLP
Auxiliary prediction heads take c_t = m_t + E'[a_t] (core output + embedding of the chosen action):
    next head : c_t -> phi_{t+1}               (next visual feature, cosine loss)
    SR head   : c_t -> psi_t ~ E[sum_k (1-g) g^k phi_{t+1+k}]   (successor features, built in train.py)
All heads share the trunk: auxiliary gradients flow into the core, eye and read-back.
"""
import torch
import torch.nn.functional as F

from par.kda import KDABlock, RMSNorm


class Agent(torch.nn.Module):
    def __init__(self, d=256, d_z=128, layers=2, heads=4, head_dim=64, n_act=4, hid=512):
        super().__init__()
        self.eye = torch.nn.Sequential(torch.nn.Conv2d(1, 32, 3, 1, 1), torch.nn.ReLU(), torch.nn.Conv2d(32, 64, 3, 2, 1), torch.nn.ReLU(),
                                       torch.nn.Conv2d(64, 64, 3, 2, 1), torch.nn.ReLU(), torch.nn.Flatten(), torch.nn.Linear(64 * 8 * 8, d_z))
        self.vis = torch.nn.Linear(d_z, d)
        self.readback = torch.nn.Embedding(n_act + 1, d)              # previous action; index n_act = "none" (episode start)
        self.core = torch.nn.ModuleList(KDABlock(d, heads, head_dim, 2 * d) for _ in range(layers))
        for b in self.core:
            b.mixer.init_weights(layers)
        self.norm = RMSNorm(d)
        self.pi = torch.nn.Linear(d, n_act)
        self.v = torch.nn.Sequential(torch.nn.Linear(d, 256), torch.nn.SiLU(), torch.nn.Linear(256, 1))
        self.act_emb = torch.nn.Embedding(n_act, d)                   # chosen action, conditions the prediction heads
        self.next_head = torch.nn.Sequential(torch.nn.Linear(d, hid), torch.nn.SiLU(), torch.nn.Linear(hid, hid), torch.nn.SiLU(), torch.nn.Linear(hid, d))
        torch.nn.init.zeros_(self.pi.weight)
        torch.nn.init.zeros_(self.pi.bias)
        self.n_act = n_act

    def encode(self, obs):
        z = self.eye((obs - 0.1) / 0.2)                              # rough standardisation (frames are mostly 0)
        return z, self.vis(z)

    def step(self, obs, prev_a, st):
        """obs (B, 1, 32, 32), prev_a (B,) long, st = per-block state list (None = zeros)
        -> logits, value, core output m, visual input W_v z, z, new state."""
        z, xv = self.encode(obs)
        h = (xv + self.readback(prev_a))[:, None]
        new = []
        for i, b in enumerate(self.core):
            h, s_ = b(h, None if st is None else st[i])
            new.append(s_)
        m = self.norm(h[:, 0])
        return self.pi(m), self.v(m)[:, 0], m, xv, z, new


def mlp(d, hid=512, out=None):
    return torch.nn.Sequential(torch.nn.Linear(d, hid), torch.nn.SiLU(), torch.nn.Linear(hid, hid), torch.nn.SiLU(), torch.nn.Linear(hid, out or d))


def zero_state(ag, B, dev):
    with torch.no_grad():
        _, _, _, _, _, st = ag.step(torch.zeros(B, 1, 32, 32, device=dev), torch.full((B,), ag.n_act, dtype=torch.long, device=dev), None)
    return [{k: torch.zeros_like(v) for k, v in s.items()} for s in st]


def mask_state(st, keep):
    """keep (B,) in {0, 1}: zero the state of finished episodes."""
    if st is None:
        return None
    return [{k: v * keep.view(-1, *([1] * (v.dim() - 1))).to(v.dtype) for k, v in s.items()} for s in st]


def rms_(x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


def eff_dim(X):
    """Participation ratio of the covariance spectrum, (sum l)^2 / sum l^2: how many dimensions are in use (collapse -> ~1)."""
    Xc = X.float() - X.float().mean(0, keepdim=True)
    ev = torch.linalg.eigvalsh(Xc.T @ Xc / max(1, X.shape[0] - 1)).clamp(min=0)
    return ev.sum() ** 2 / (ev.pow(2).sum() + 1e-12)


def cos_loss(pred, tgt):
    return 1 - F.cosine_similarity(pred, tgt, -1)
