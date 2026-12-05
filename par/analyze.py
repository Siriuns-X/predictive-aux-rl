"""Curves and statistics for all runs in runs/<tag>_<arm>_s<seed>/.

For every tag (e.g. 2048, snake, delay_rand, delay_fixed):
  results/<tag>_curves.png : one panel per seed, the four arms (thin = per day, thick = 9-day moving average)
  results/stats.md         : with few seeds we follow Agarwal et al. 2021 (rliable):
      per run: area under the learning curve (mean score over all cycles = learning speed) and the mean of the
      last 30 cycles (final level); for delayed-switch runs also the first 30 cycles after the reward switch;
      per pair of arms: paired relative difference per seed (seeds share environment randomness),
      paired t-test on log ratios, effect size, and the probability of improvement P(X > Y) over all seed pairs.
Usage: python -m par.analyze [--runs runs] [--out results]
"""
import argparse
import glob
import json
import os
import math
import re

import numpy as np

ARMS = [("none", "PPO only", "#2a78d6"), ("next", "PPO + next-step prediction", "#eb6834"),
        ("sr", "PPO + successor features", "#1baf7a"), ("srw", "PPO + SR, critic = ψ·w", "#eda100")]
NAME = {a: n for a, n, _ in ARMS}
PAIRS = (("next", "none"), ("sr", "none"), ("sr", "next"), ("srw", "sr"), ("srw", "next"))
TITLE = {"2048": "2048", "snake": "Snake (16×16)", "delay_rand": "Delayed switch, delay 3–9 steps (random)",
         "delay_fixed": "Delayed switch, delay 6 steps (fixed)"}
YLAB = {"2048": "score per episode", "snake": "food per episode", "delay_rand": "score per episode", "delay_fixed": "score per episode"}


def load(runs):
    out = {}
    for p in sorted(glob.glob(os.path.join(runs, "*_s*", "log.jsonl"))):
        m = re.match(r"(.+)_(none|next|sr|srw)_s(\d+)$", os.path.basename(os.path.dirname(p)))
        if not m:
            continue
        rows = [json.loads(l) for l in open(p) if l.strip()]
        rows = [r for r in rows if r.get("score") is not None]
        ap = os.path.join(os.path.dirname(p), "args.json")
        args = json.load(open(ap)) if os.path.exists(ap) else {}
        if rows:
            out.setdefault(m.group(1), {}).setdefault(m.group(2), {})[int(m.group(3))] = (
                np.array([r["steps"] for r in rows], float), np.array([r["score"] for r in rows], float), args)
    return out


def plot(tag, arms, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seeds = sorted({s for a in arms.values() for s in a})
    fig, axs = plt.subplots(1, len(seeds), figsize=(4.7 * len(seeds), 4.2), sharey=True, squeeze=False)
    for ax, s in zip(axs[0], seeds):
        sw = None
        for a, lab, c in ARMS:
            if s not in arms.get(a, {}):
                continue
            x, y, args = arms[a][s]
            x = x / 1e6
            ax.plot(x, y, color=c, lw=0.6, alpha=0.25)
            if len(y) > 9:
                ys = np.convolve(y, np.ones(9) / 9, mode="valid")
                ax.plot(x[4:4 + len(ys)], ys, color=c, lw=2, label=lab)
            if args.get("switch_at"):
                sw = args["switch_at"] * args["envs"] * args["day"] / 1e6
        if sw:
            ax.axvline(sw, color="#52514e", lw=0.8, ls="--")
            ax.text(sw, ax.get_ylim()[1], " reward switch", fontsize=8, color="#52514e", va="top")
        ax.set_title(f"seed {s}", fontsize=11)
        ax.set_xlabel("environment steps (millions)")
        ax.grid(axis="y", color="#e6e5e0", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0][0].set_ylabel(YLAB.get(tag, "score"))
    axs[0][0].legend(frameon=False, loc="upper left", fontsize=8)
    fig.suptitle(TITLE.get(tag, tag), fontsize=13)
    fig.tight_layout()
    fig.savefig(png, dpi=120)
    plt.close(fig)


def metrics(x, y, args):
    out = {"AUC (mean over all cycles)": y.mean(), "final (last 30 cycles)": y[-30:].mean()}
    k = args.get("switch_at", 0)
    if k and len(y) >= k + 30:
        out["after switch (first 30 cycles)"] = y[k:k + 30].mean()
        out["before switch (last 30 cycles)"] = y[k - 30:k].mean()
    return out


def t_test(x):
    """Two-sided one-sample t-test of mean(x) = 0 (exact Student-t CDF by numerical integration; no SciPy needed)."""
    n = len(x)
    if n < 2 or np.std(x, ddof=1) == 0:
        return float("nan"), float("nan")
    t = float(np.mean(x) / (np.std(x, ddof=1) / np.sqrt(n)))
    df = n - 1
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    u = np.linspace(0, abs(t), 20001)
    pdf = c * (1 + u * u / df) ** (-(df + 1) / 2)
    area = float(np.sum((pdf[1:] + pdf[:-1]) / 2 * np.diff(u)))          # P(0 < T < |t|)
    return t, max(0.0, 1 - 2 * area)


def stats(tag, arms):
    lines = [f"## {TITLE.get(tag, tag)}", "", "| arm | seeds | " + " | ".join(metrics(*next(iter(next(iter(arms.values())).values()))).keys()) + " |"]
    lines.append("|---" * (2 + len(metrics(*next(iter(next(iter(arms.values())).values()))))) + "|")
    M = {a: {s: metrics(*r) for s, r in arms[a].items()} for a in arms}
    for a, n, _ in ARMS:
        if a in M:
            ks = list(next(iter(M[a].values())).keys())
            lines.append(f"| {n} | {len(M[a])} | " + " | ".join(f"{np.mean([m[k] for m in M[a].values()]):.2f}" for k in ks) + " |")
    lines += ["", "Paired comparisons (seeds share environment randomness). Ratio X / Y per seed; p = paired t-test on log ratios "
              "(two-sided, n − 1 degrees of freedom); d = effect size (mean / sd of log ratios); P(X > Y) over all seed pairs. "
              "With 3 seeds a bootstrap interval is not meaningful, so none is reported.", ""]
    for x, y in PAIRS:
        if x not in M or y not in M:
            continue
        common = sorted(set(M[x]) & set(M[y]))
        if not common:
            continue
        for k in M[x][common[0]]:
            lr = np.array([math.log(max(M[x][s][k], 1e-9) / max(M[y][s][k], 1e-9)) for s in common])
            t, p = t_test(lr)
            pi = np.mean([M[x][i][k] > M[y][j][k] for i in M[x] for j in M[y]])
            lines.append(f"- {NAME[x]} vs {NAME[y]}, {k}: ratio per seed {', '.join(f'{z:.2f}' for z in np.exp(lr))} (geometric mean {np.exp(lr.mean()):.2f}); "
                         f"p = {p:.3f}, d = {lr.mean() / lr.std(ddof=1) if len(lr) > 1 else float('nan'):.1f}, n = {len(lr)}; P(X > Y) = {pi:.2f}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = load(a.runs)
    order = [t for t in TITLE if t in data] + sorted(t for t in data if t not in TITLE)
    md = ["# Results", "", "Generated by `python -m par.analyze`. With 3 seeds the intervals are wide; read them as such.", ""]
    for tag in order:
        plot(tag, data[tag], os.path.join(a.out, f"{tag}_curves.png"))
        md.append(stats(tag, data[tag]))
        md.append(f"![{tag}]({tag}_curves.png)\n")
    open(os.path.join(a.out, "stats.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
