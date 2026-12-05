"""End-to-end checks on a tiny run: the night re-run reproduces the day's log-probs (state carry, resets,
read-back), and auxiliary gradients reach the trunk except in the probe-only `none` arm."""
import json
import os
import tempfile

import numpy as np
import torch

from par import train
from par.envs import Game2048
from par.model import Agent, cos_loss, mask_state, rms_


def test_parity_all_envs():
    with tempfile.TemporaryDirectory() as d:
        for env in ("2048", "snake", "delay"):
            train.main(["--name", f"t_{env}", "--env", env, "--aux", "srw", "--smoke", "--out", d])
            rows = [json.loads(l) for l in open(os.path.join(d, f"t_{env}", "log.jsonl"))]
            assert all(r["parity"] < 1e-4 for r in rows), rows


def _episode(ag, T=10):
    env = Game2048(4, 0)
    obs, prev, st = torch.from_numpy(env.obs()), torch.full((4,), ag.n_act, dtype=torch.long), None
    mos, xvs, acts = [], [], []
    for t in range(T):
        lg, v, mo, xv, z, st = ag.step(obs, prev, st)
        act = torch.distributions.Categorical(logits=lg.detach()).sample()
        d = np.zeros(4, bool)
        env.step(act.numpy())
        mos.append(mo); xvs.append(xv); acts.append(act)
        obs = torch.from_numpy(env.obs())
        st = mask_state(st, torch.from_numpy(~d).float())
        prev = act
    return torch.stack(mos), torch.stack(xvs), torch.stack(acts)


def test_aux_gradient_paths():
    torch.manual_seed(0)
    for detach in (False, True):
        ag = Agent()
        mo, xv, A = _episode(ag)
        tgt = rms_(xv[1:].detach() - xv.detach().flatten(0, 1).mean(0))
        c = mo[:-1] + ag.act_emb(A[:-1])
        loss = cos_loss(ag.next_head(c.detach() if detach else c), tgt).mean()
        loss.backward()
        for name, mod in (("eye", ag.eye), ("core", ag.core), ("readback", ag.readback)):
            g = sum(float(p.grad.abs().sum()) for p in mod.parameters() if p.grad is not None)
            assert (g == 0) if detach else (g > 0), (name, detach, g)
        assert sum(float(p.grad.abs().sum()) for p in ag.next_head.parameters()) > 0
