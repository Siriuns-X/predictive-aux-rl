"""Day/night PPO with an auxiliary prediction task.

Each cycle:
  Day    : the current policy plays `envs` games for `day` steps (sampling actions). Everything is stored:
           frames, previous action, action, behaviour log-prob, reward, done, plus the recurrent state every
           `L` steps (segment start states).
  Dusk   : a frozen snapshot of the network (the night's target network) recomputes, on today's data,
           values -> GAE advantages and lambda-returns, visual features phi (centred on today's mean,
           RMS-normalised) and, for SR arms, successor-feature targets by TD(lambda):
               G_t = (1-gs) phi_{t+1} + gs (1-d_t) [(1-ls) psi_snap(t+1) + ls G_{t+1}]
           Segments are replayed with probability proportional to (mean |advantage| + eps)^0.6 (as in PER).
  Night  : `night` updates, each on `mb` segments re-run from their start states:
           PPO (clip 0.2, ratio against the day's behaviour policy) + value loss + entropy bonus
           + auxiliary loss (weight aux_w), with targets from the snapshot (no gradient):
               none : no auxiliary task for the trunk (the next-head is trained on a detached input, as a probe)
               next : c_t -> phi_{t+1}, cosine loss
               sr   : c_t -> G_t, mean squared error
               srw  : as sr, plus a linear reward model r_t ~ w . phi_{t+1}; the critic used for GAE is
                      V(s) = sum_a pi(a|s) w . psi(s, a) / (1 - gs)   (no value head)
Logs one JSON line per cycle to runs/<name>/log.jsonl.
"""
import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch

from par.envs import DelaySwitch, Game2048, Snake
from par.model import Agent, cos_loss, eff_dim, mask_state, mlp, rms_, zero_state


def sr_targets(phi, psi_next, done, gamma, lam):
    """Successor-feature lambda-targets. phi (T, B, C): phi_{t+1} aligned to t; psi_next (T, B, C): snapshot psi at t+1;
    done (T, B): episode ended at t. The (1-gamma) factor makes G a weighted average of future features
    (same scale as phi). The last step bootstraps from psi(T)."""
    T = phi.shape[0]
    G = torch.zeros_like(phi)
    nxt = psi_next[-1]
    for t in reversed(range(T)):
        nd = (1.0 - done[t].float())[:, None]
        boot = (1 - lam) * psi_next[t] + lam * nxt if t < T - 1 else psi_next[t]
        G[t] = (1 - gamma) * phi[t] + gamma * nd * boot
        nxt = G[t]
    return G


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--env", default="2048", choices=["2048", "snake", "delay"])
    ap.add_argument("--delay", type=int, nargs=2, default=[3, 9], metavar=("LO", "HI"), help="delay env: countdown length, uniform in [LO, HI] (LO = HI: fixed)")
    ap.add_argument("--grid", type=int, default=6, help="delay env: grid size")
    ap.add_argument("--life", type=int, default=60, help="delay env: item lifetime")
    ap.add_argument("--switch-at", type=int, default=0, help="after this many cycles the other item kind pays (0 = never)")
    ap.add_argument("--aux", default="none", choices=["none", "next", "sr", "srw"])
    ap.add_argument("--aux-w", type=float, default=1.0)
    ap.add_argument("--cycles", type=int, default=300)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--day", type=int, default=512, help="steps per game per day")
    ap.add_argument("--L", type=int, default=128, help="segment length")
    ap.add_argument("--night", type=int, default=64, help="updates per night")
    ap.add_argument("--mb", type=int, default=16, help="segments per update")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--sr-gamma", type=float, default=0.9)
    ap.add_argument("--sr-lam", type=float, default=0.8)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--vf", type=float, default=0.5)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--smoke", action="store_true", help="tiny run for testing")
    a = ap.parse_args(argv)
    if a.smoke:
        a.envs, a.day, a.L, a.night, a.mb, a.cycles = 4, 32, 16, 3, 4, 2
    return a


def main(argv=None):
    a = parse(argv)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = os.path.join(a.out, a.name)
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.jsonl"), "w")
    json.dump(vars(a), open(os.path.join(out, "args.json"), "w"), indent=1)
    if a.env == "delay":
        env = DelaySwitch(a.envs, a.seed, delay=tuple(a.delay), grid=a.grid, life=a.life)
    elif a.env == "snake":
        env = Snake(a.envs, a.seed)
    else:
        env = Game2048(a.envs, a.seed)
    ag = Agent().to(dev)
    d = ag.vis.out_features
    sr_head = mlp(d).to(dev)
    w_head = torch.nn.Linear(d, 1, bias=False).to(dev)
    groups = {"eye": list(ag.eye.parameters()) + list(ag.vis.parameters()), "readback": list(ag.readback.parameters()),
              "core": [p for b in ag.core for p in b.parameters()] + list(ag.norm.parameters()), "policy": list(ag.pi.parameters()),
              "value": list(ag.v.parameters()), "aux": list(ag.next_head.parameters()) + list(ag.act_emb.parameters()) + list(sr_head.parameters()) + list(w_head.parameters())}
    opt = torch.optim.Adam(list(ag.parameters()) + list(sr_head.parameters()) + list(w_head.parameters()), lr=a.lr, eps=1e-5)
    nC = a.day // a.L
    print(f"{a.name}: env {a.env}, aux {a.aux} (w {a.aux_w}), {a.envs} games x {a.day} steps/day, night {a.night} x {a.mb} segments, {a.cycles} cycles, seed {a.seed}, {dev}", flush=True)
    obs = torch.from_numpy(env.obs()).to(dev)
    prev_a = torch.full((a.envs,), ag.n_act, dtype=torch.long, device=dev)
    st = zero_state(ag, a.envs, dev)
    ep_ret = np.zeros(a.envs)
    n_eps = 0
    steps_done, t0 = 0, time.time()
    for cyc in range(1, a.cycles + 1):
        if a.switch_at and cyc == a.switch_at + 1 and hasattr(env, "set_rewarded"):
            env.set_rewarded(1)
            print(f"  -- from cycle {cyc} the other item kind pays --", flush=True)
        # ================= day
        Os, PAs, As, LPs, Rs, Ds = [], [], [], [], [], []
        seg_st, day_eps = [], []
        with torch.no_grad():
            for t in range(a.day):
                if t % a.L == 0:
                    seg_st.append([{k: v.clone() for k, v in s.items()} for s in st])
                lg, v, _, _, _, st = ag.step(obs, prev_a, st)
                dist = torch.distributions.Categorical(logits=lg.float())
                act = dist.sample()
                r, dn, stuck, info = env.step(act.cpu().numpy())
                ep_ret += r
                for i, (es, ln) in zip(np.nonzero(dn)[0], info):
                    day_eps.append((float(ep_ret[i]), es, ln))
                    ep_ret[i] = 0
                Os.append(obs); PAs.append(prev_a); As.append(act); LPs.append(dist.log_prob(act)); Rs.append(torch.from_numpy(r).to(dev)); Ds.append(torch.from_numpy(dn).to(dev))
                obs = torch.from_numpy(env.obs()).to(dev)
                st = mask_state(st, torch.from_numpy(~dn).to(dev).float())
                prev_a = torch.where(torch.from_numpy(dn).to(dev), torch.full_like(act, ag.n_act), act)
        steps_done += a.envs * a.day
        n_eps += len(day_eps)
        O, PA, A, LP, R, D = (torch.stack(x) for x in (Os, PAs, As, LPs, Rs, Ds))   # (day, envs, ...)
        O_last, PA_last, st_last = obs.clone(), prev_a.clone(), [{k: v.clone() for k, v in s.items()} for s in st]
        # ================= dusk: frozen snapshot computes all targets
        snap, snap_sr, snap_w = copy.deepcopy(ag).eval(), copy.deepcopy(sr_head).eval(), copy.deepcopy(w_head).eval()
        for p in list(snap.parameters()) + list(snap_sr.parameters()) + list(snap_w.parameters()):
            p.requires_grad_(False)
        with torch.no_grad():
            Vs, MOs, XVs, LGs = [], [], [], []
            for c in range(nC):
                s_ = seg_st[c]
                for t in range(c * a.L, (c + 1) * a.L):
                    if t > c * a.L:
                        s_ = mask_state(s_, 1.0 - D[t - 1].float())
                    lg_s, v, mo, xv, _, s_ = snap.step(O[t], PA[t], s_)
                    Vs.append(v.float()); MOs.append(mo); XVs.append(xv.float()); LGs.append(lg_s.float())
            lg_last_s, v_last, mo_last, xv_last, _, _ = snap.step(O_last, PA_last, st_last)
            V, MO, XV = torch.stack(Vs), torch.stack(MOs), torch.stack(XVs)
            if a.aux == "srw":
                def v_from_sr(mo_, lg_):
                    qs = torch.stack([snap_w(snap_sr(mo_ + snap.act_emb(torch.full(mo_.shape[:-1], k, dtype=torch.long, device=dev))))[..., 0]
                                      for k in range(snap.n_act)], -1)
                    return (torch.softmax(lg_, -1) * qs).sum(-1) / (1 - a.sr_gamma)
                V = v_from_sr(MO, torch.stack(LGs))
                v_last = v_from_sr(mo_last, lg_last_s.float())
            disc = torch.zeros(a.envs, device=dev)                  # rewards are only scaled (by the std of today's discounted returns), never shifted
            dsc = []
            for t in reversed(range(a.day)):
                disc = R[t] + a.gamma * disc * (1.0 - D[t].float())
                dsc.append(disc)
            rscale = max(float(torch.stack(dsc).std()), 1e-3)
            Rn = R / rscale
            adv = torch.zeros_like(V)
            last = torch.zeros(a.envs, device=dev)
            for t in reversed(range(a.day)):
                nv = v_last.float() if t == a.day - 1 else V[t + 1]
                nd = 1.0 - D[t].float()
                delta = Rn[t] + a.gamma * nv * nd - V[t]
                last = delta + a.gamma * a.lam * nd * last
                adv[t] = last
            ret = adv + V
            XV_all = torch.cat([XV, xv_last[None]])
            PHI = rms_(XV_all - XV_all.flatten(0, 1).mean(0))       # phi: centred on today's mean, RMS-normalised
            phi_next = PHI[1:]                                       # aligned to t: phi_{t+1}
            if a.aux in ("sr", "srw"):
                A_all = torch.cat([A, torch.zeros_like(A[:1])])
                MO_all = torch.cat([MO, mo_last[None]])
                A_all[-1] = snap.pi(mo_last).argmax(-1)              # psi at the very last step needs an action: use the greedy one (bootstrap only)
                PSI = snap_sr((MO_all + snap.act_emb(A_all)).flatten(0, 1)).view(a.day + 1, a.envs, -1)
                G = sr_targets(phi_next, PSI[1:], D, a.sr_gamma, a.sr_lam)
            prio = adv.abs().view(nC, a.L, a.envs).mean(1).T.flatten()
            p_seg = (prio + 1e-3).pow(0.6)
            p_seg = p_seg / p_seg.sum()
        # ================= night
        stats = {k: [] for k in ("ratio", "clip", "kl", "ent", "vl", "aux", "aux_ref", "parity", "rw")}
        gn = {k: [] for k in groups}
        reps = {}
        for it in range(a.night):
            idx = torch.multinomial(p_seg, a.mb, replacement=True) if it > 0 else torch.arange(min(a.mb, a.envs * nC), device=dev)
            e_i, c_i = idx // nC, idx % nC
            s_ = [{k: torch.stack([seg_st[int(c)][li][k][int(e)] for e, c in zip(e_i, c_i)]) for k in seg_st[0][li]} for li in range(len(seg_st[0]))]
            tt = (c_i[:, None] * a.L + torch.arange(a.L, device=dev)[None])
            g_ = lambda X: X[tt.T, e_i[None].expand(a.L, -1)]        # gather segments -> (L, mb, ...)
            o_, pa_, a_, lp0, d_, ad_, rt_ = g_(O), g_(PA), g_(A), g_(LP), g_(D), g_(adv), g_(ret)
            lgs, vs, mos = [], [], []
            for t in range(a.L):
                if t > 0:
                    s_ = mask_state(s_, 1.0 - d_[t - 1].float())
                lg, v, mo, _, _, s_ = ag.step(o_[t], pa_[t], s_)
                lgs.append(lg); vs.append(v); mos.append(mo)
            lg, v, mo = torch.stack(lgs).float(), torch.stack(vs).float(), torch.stack(mos)
            dist = torch.distributions.Categorical(logits=lg)
            lp = dist.log_prob(a_)
            if it == 0:
                stats["parity"].append(float((lp - lp0).detach().abs().max()))   # before any update: night re-run must equal the day's log-probs
            ratio = (lp - lp0).exp()
            adn = (ad_ - ad_.mean()) / (ad_.std() + 1e-8)
            pl = -torch.min(ratio * adn, ratio.clamp(1 - a.clip, 1 + a.clip) * adn).mean()
            vl = (v - rt_).pow(2).mean()
            ent = dist.entropy().mean()
            loss = pl + a.vf * vl - a.ent * ent
            c_ = mo + ag.act_emb(a_)                                 # condition: core output + chosen action (gradient flows into the trunk)
            valid = (1.0 - d_.float()).bool()                        # t+1 is in the same episode
            if a.aux in ("next", "none"):
                tgt = g_(phi_next)
                pr = ag.next_head(c_ if a.aux == "next" else c_.detach()).float()
                la = cos_loss(pr, tgt)[valid].mean()
                ref = cos_loss(g_(PHI[:-1]), tgt)[valid].mean()      # baseline: "next frame = this frame"
            else:
                tgt = g_(G)
                pr = sr_head(c_).float()
                la = (pr - tgt).pow(2).mean(-1).mean()
                ref = (tgt - tgt.flatten(0, 1).mean(0)).pow(2).mean(-1).mean()   # baseline: predict the mean (R^2 = 1 - loss / ref)
                if a.aux == "srw":
                    lw = (w_head(g_(phi_next).float())[..., 0] - g_(Rn)).pow(2).mean()
                    la = la + lw
                    stats["rw"].append(float(lw.detach()))
            loss = loss + (a.aux_w if a.aux != "none" else 1.0) * la
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for k, ps in groups.items():
                gn[k].append(math.sqrt(sum(float(p.grad.float().pow(2).sum()) for p in ps if p.grad is not None)))
            torch.nn.utils.clip_grad_norm_([p for k, ps in groups.items() if k != "aux" for p in ps], 0.5)
            torch.nn.utils.clip_grad_norm_(groups["aux"], 0.5)       # clipped separately, so a large auxiliary gradient does not shrink the RL step
            opt.step()
            with torch.no_grad():
                stats["ratio"].append(float(ratio.mean())); stats["clip"].append(float(((ratio - 1).abs() > a.clip).float().mean()))
                stats["kl"].append(float((lp0 - lp).mean())); stats["ent"].append(float(ent)); stats["vl"].append(float(vl))
                stats["aux"].append(float(la)); stats["aux_ref"].append(float(ref))
                if not reps:
                    reps = {"phi": round(float(eff_dim(phi_next.flatten(0, 1)[::7])), 1), "core_out": round(float(eff_dim(mo.detach().flatten(0, 1)[::3])), 1)}
        with torch.no_grad():
            ev = 1 - float((ret - V).var() / (ret.var() + 1e-8))
        rec = {"cycle": cyc, "steps": steps_done, "sec": round(time.time() - t0),
               "score": round(float(np.mean([x[0] for x in day_eps])), 1) if day_eps else None,
               "ep_stat": round(float(np.mean([x[1] for x in day_eps])), 1) if day_eps else None, "episodes": len(day_eps),
               **{k: round(float(np.mean(v)), 4) for k, v in stats.items() if v}, "value_ev": round(ev, 3),
               "grad_norm": {k: round(float(np.mean(v)), 4) for k, v in gn.items() if v}, "eff_dim": reps}
        rec["aux_gain"] = round(1 - rec["aux"] / max(rec["aux_ref"], 1e-8), 4)   # next: improvement over "copy"; sr: R^2
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        print(f"  cycle {cyc}/{a.cycles} ({steps_done:,} steps, {rec['sec']}s): score {rec['score']} ({len(day_eps)} eps); parity {rec.get('parity', float('nan')):.1e}; "
              f"ratio {rec['ratio']} clip {rec['clip']} kl {rec['kl']} ent {rec['ent']}; value loss {rec['vl']} ev {rec['value_ev']}; "
              f"aux ({a.aux}) {rec['aux']} (ref {rec['aux_ref']})", flush=True)
    torch.save({"agent": ag.state_dict(), "sr_head": sr_head.state_dict(), "w_head": w_head.state_dict(), "args": vars(a)}, os.path.join(out, "agent.pt"))
    print(f"done: {steps_done:,} steps, {n_eps} episodes, {time.time() - t0:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
