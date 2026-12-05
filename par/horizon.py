"""How far ahead does the learned representation look?

No training. Each trained agent plays in its own environment; we record the core output m_t and the visual
feature phi_t (centred, RMS-normalised as in training), then:
  1. ridge-regress phi_{t+k} (same episode) from [m_t, E'[a_t]] and report held-out R^2, minus the baseline
     "predict phi_{t+k} from phi_t alone". The excess is future information the core holds beyond the frame.
     k = 1, 2, 4, 8, 16.
  2. SR arms: R^2 of the SR head's psi_t against the true discounted future average of phi (gamma from the run).
Usage: python -m par.horizon --tag snake --seed 0
"""
import argparse
import json
import os

import torch

from par.envs import DelaySwitch, Game2048, Snake
from par.model import Agent, mask_state, mlp, rms_, zero_state


def ridge_r2(X, Y, lam=1e-2):
    """Fit on the first half, report R^2 (all dimensions pooled) on the second half."""
    n = len(X) // 2
    Xa = torch.cat([X, torch.ones(len(X), 1, dtype=X.dtype)], 1)
    W = torch.linalg.solve(Xa[:n].T @ Xa[:n] + lam * torch.eye(Xa.shape[1], dtype=X.dtype), Xa[:n].T @ Y[:n])
    P, T = Xa[n:] @ W, Y[n:]
    return float(1 - ((P - T) ** 2).sum() / ((T - T.mean(0)) ** 2).sum())


def rollout(path, n_env, steps, seed):
    S = torch.load(os.path.join(path, "agent.pt"), map_location="cpu", weights_only=False)
    args = S["args"]
    ag = Agent()
    ag.load_state_dict(S["agent"])
    ag.eval()
    sr = None
    if args.get("aux") in ("sr", "srw"):
        sr = mlp(ag.vis.out_features)
        sr.load_state_dict(S["sr_head"])
        sr.eval()
    env = {"2048": lambda: Game2048(n_env, seed), "snake": lambda: Snake(n_env, seed),
           "delay": lambda: DelaySwitch(n_env, seed, delay=tuple(args.get("delay", (3, 9))), grid=args.get("grid", 6), life=args.get("life", 60))}[args.get("env", "2048")]()
    torch.manual_seed(seed)
    obs = torch.from_numpy(env.obs())
    prev = torch.full((n_env,), ag.n_act, dtype=torch.long)
    st = zero_state(ag, n_env, "cpu")
    MO, XV, A, D, PSI = [], [], [], [], []
    with torch.no_grad():
        for _ in range(steps):
            lg, v, mo, xv, z, st = ag.step(obs, prev, st)
            act = torch.distributions.Categorical(logits=lg.float()).sample()
            if sr is not None:
                PSI.append(sr(mo + ag.act_emb(act)))
            r, dn, _, _ = env.step(act.numpy())
            MO.append(mo); XV.append(xv.float()); A.append(act); D.append(torch.from_numpy(dn))
            obs = torch.from_numpy(env.obs())
            st = mask_state(st, torch.from_numpy(~dn).float())
            prev = torch.where(torch.from_numpy(dn), torch.full_like(act, ag.n_act), act)
    MO, XV, A, D = torch.stack(MO), torch.stack(XV), torch.stack(A), torch.stack(D)
    PHI = rms_(XV - XV.flatten(0, 1).mean(0))
    return ag, args, MO, PHI, A, D, (torch.stack(PSI) if PSI else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--tag", default="snake")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--envs", type=int, default=32)
    a = ap.parse_args()
    ks = (1, 2, 4, 8, 16)
    res = {}
    for arm in ("none", "next", "sr", "srw"):
        p = os.path.join(a.runs, f"{a.tag}_{arm}_s{a.seed}")
        if not os.path.exists(os.path.join(p, "agent.pt")):
            continue
        ag, args, MO, PHI, A, D, PSI = rollout(p, a.envs, a.steps, 1000 + a.seed)
        T, N = D.shape
        ok_until = torch.zeros(T, N, dtype=torch.long)                # steps from t until the episode ends
        run = torch.zeros(N, dtype=torch.long)
        for t in reversed(range(T)):
            run = torch.where(D[t], torch.zeros_like(run), run + 1)
            ok_until[t] = run
        cond = torch.cat([MO, ag.act_emb(A).detach()], -1)
        row = {}
        for k in ks:
            m = ok_until[: T - k] > k
            X, Y, X0 = cond[: T - k][m].double(), PHI[k:][m].double(), PHI[: T - k][m].double()
            row[k] = (ridge_r2(X, Y), ridge_r2(X0, Y))
        print(f"{arm}: " + "; ".join(f"k={k}: core {r[0]:.3f} / frame only {r[1]:.3f} (excess {r[0] - r[1]:+.3f})" for k, r in row.items()), flush=True)
        res[arm] = {"excess": {k: r[0] - r[1] for k, r in row.items()}, "core": {k: r[0] for k, r in row.items()}, "frame": {k: r[1] for k, r in row.items()}}
        if PSI is not None:
            g = args.get("sr_gamma", 0.9)
            G = torch.zeros_like(PHI)
            nxt = torch.zeros_like(PHI[0])
            for t in reversed(range(T - 1)):
                nxt = (1 - g) * PHI[t + 1] + g * (~D[t]).float()[:, None] * nxt
                G[t] = nxt
            m = ok_until[: T - 60] > 60                              # at least 60 more steps in the episode (gamma^60 is negligible)
            Gt, Pt, Ft = G[: T - 60][m].double(), PSI[: T - 60][m].double(), PHI[: T - 60][m].double()
            r_psi = float(1 - ((Pt - Gt) ** 2).sum() / ((Gt - Gt.mean(0)) ** 2).sum())
            r_cur = ridge_r2(Ft, Gt)
            print(f"   SR head: R^2 of psi vs true discounted future {r_psi:.3f}; baseline (linear from current frame) {r_cur:.3f}", flush=True)
            res[arm]["sr_r2"], res[arm]["sr_r2_frame"] = r_psi, r_cur
    os.makedirs("results", exist_ok=True)
    json.dump(res, open(os.path.join("results", f"horizon_{a.tag}_s{a.seed}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
