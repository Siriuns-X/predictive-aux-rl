# Predictive auxiliary tasks for a small recurrent RL agent

Does giving a reinforcement-learning agent a self-supervised job — *predict what you will see* — make it learn
faster? And is predicting further ahead (successor features) better than predicting the next frame?

This repository is a small, fully reproducible study of these questions: a recurrent pixel-based agent trained
from scratch with PPO in a day/night cycle, on three tiny environments, four arms, three seeds each.

> **Status.** 2048 and Snake are complete. The delayed-switch experiment (designed to favour successor
> features) is running; its section will be filled in when it finishes.

## Setup

**Agent** (`par/model.py`, 2.7 M parameters, no pre-training). A small CNN encodes the 32×32 frame; the visual
feature plus an embedding of the previous action (read-back) feeds a 2-block recurrent core
([Kimi Delta Attention](https://github.com/MoonshotAI/Kimi-Linear), a gated delta-rule linear RNN) stepped once
per environment step. Policy and value heads read the core output `m_t`.

**Auxiliary prediction**, conditioned on `c_t = m_t + E[a_t]` (core output + chosen action). Its gradient flows
into the core, the eye and the read-back; targets come from a frozen snapshot and get no gradient.

| arm    | auxiliary loss                                                                                                             |
| ------ | -------------------------------------------------------------------------------------------------------------------------- |
| `none` | PPO only (a prediction head is trained on a *detached* input, purely as a probe)                                           |
| `next` | `c_t → φ_{t+1}`, the next visual feature (cosine loss; as in [SPR](https://arxiv.org/abs/2007.05929) without augmentation) |
| `sr`   | `c_t → ψ_t`, successor features `E[Σ_k (1−γ) γ^k φ_{t+1+k}]`, learned by TD(λ) against the snapshot                        |
| `srw`  | as `sr`, plus a linear reward model `r ≈ w·φ_{t+1}`; the critic is `V(s) = Σ_a π(a                                         | s) w·ψ(s,a) / (1−γ)` instead of a value head |

`φ` is the visual feature, centred on the day's mean and RMS-normalised (without centring, consecutive 2048
frames have cosine 0.9998 and "predict the next frame" is trivial).

**Training cycle** (`par/train.py`). *Day:* 64 games × 512 steps with the current policy; recurrent states are
stored every 128 steps. *Dusk:* a frozen snapshot computes values, GAE advantages, λ-returns and the prediction
targets on the day's data. *Night:* 64 PPO updates on 16 segments each, replayed from their stored start states
with probability ∝ (mean |advantage|)^0.6. 300 cycles ≈ 9.8 M environment steps per run.

**Environments** (`par/envs.py`, 32×32 grey frames, 4 actions, the game's own score as reward):

- **2048** — reward = merged tiles. Only the next step is predictable (new tiles appear at random).
- **Snake** 16×16 — +1 per food. Most of the future is predictable (the body follows the head).
- **Delayed switch** 6×6 — stepping on a switch makes an item appear after a hidden delay of 3–9 steps
  (random) or 6 steps (fixed); eating the currently rewarded kind gives +1. After cycle 200 the other kind pays
  (reward revaluation). Reward frequency under a random policy (≈4 per 1000 steps) is close to Snake's (≈3), so
  the difference is the delay, not sparsity. A rule-aware greedy policy scores ≈14.8 per 200-step episode.

## Results

Two numbers per run: the area under the learning curve (mean score over all cycles: *learning speed*) and the
mean of the last 30 cycles (*final level*). Arms are compared per seed (seeds share the environment's random
numbers). The table gives the score ratio per seed, the paired t-test p-value on log ratios and the effect size.
**Three seeds are few**: one seed of the 2048 next-step arm alone changes the mean ratio a lot, a single
p-value near 0.05 should not be over-read, and nonparametric tests cannot reach p < 0.05 at all with n = 3.
What carries the weight is that every seed points the same way, on two different games. Full numbers:
[`results/stats.md`](results/stats.md).

| | 2048: speed | 2048: final | Snake: speed | Snake: final |
|---|---|---|---|---|
| next-step vs PPO only | **×1.46 / 2.31 / 1.61** (p 0.06) | **×1.58 / 2.87 / 2.08** (p 0.05) | **×1.97 / 1.91 / 1.49** (p 0.02) | **×1.76 / 1.64 / 1.32** (p 0.04) |
| successor features vs PPO only | ×1.39 / 1.20 / 1.18 (p 0.05) | ×1.34 / 1.23 / 1.45 (p 0.03) | ×1.97 / 1.45 / 1.44 (p 0.05) | ×1.78 / 1.21 / 1.29 (p 0.11) |
| successor features vs next-step | ×0.95 / 0.52 / 0.73 (p 0.19) | ×0.85 / 0.43 / 0.70 (p 0.15) | ×1.00 / 0.76 / 0.96 (p 0.35) | ×1.01 / 0.74 / 0.97 (p 0.40) |

Ratios are seed 0 / 1 / 2. Effect sizes (mean / sd of log ratios) for the rows against PPO only are 1.6–3.8.

![2048](results/2048_curves.png)
![Snake](results/snake_curves.png)

**1. Prediction speeds up RL.** On both games, every seed of both prediction arms beats its PPO-only twin, by
roughly 1.2× to 2.9×. Next-step prediction is at least as good as successor features everywhere; on 2048 it is
better in every seed, on Snake the two are indistinguishable.

**2. Successor features learn a longer horizon, but that does not turn into a higher score.**
`python -m par.horizon --tag snake` ridge-regresses the visual feature `k` steps ahead from the core output, and
subtracts what the current frame alone predicts (Snake, seed 0):

| extra future information in the core (R² over frame-only) | k = 1 | 2     | 4     | 8         | 16    |
| --------------------------------------------------------- | ----- | ----- | ----- | --------- | ----- |
| PPO only                                                  | −0.07 | −0.05 | −0.03 | −0.00     | +0.01 |
| next-step                                                 | +0.01 | +0.02 | +0.03 | +0.03     | +0.01 |
| successor features                                        | −0.01 | +0.01 | +0.04 | **+0.06** | +0.05 |

The SR head itself is learned (R² 0.77 against the true discounted future; 0.66 for a linear guess from the
current frame), and it makes the core hold information about ~4–16 steps ahead. Yet Snake scores are no better
than with next-step prediction. Our *hypothesis*: in these games the benefit comes from forcing the
representation to model how the environment changes, which both targets provide; the longer horizon has no use
when the consequences of actions are immediate (and GAE already propagates value over long horizons). The
delayed-switch environment tests this directly: there the consequence of an action is hidden for several steps.

**3. Delayed switch** — *running.* Questions: does SR learn faster than next-step prediction when consequences
are delayed (and does a random delay matter more than a fixed one)? After the reward switch, does `V = ψ·w`
recover faster, since only `w` has to be relearned?

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest -q tests                          # environment rules, SR targets, re-run parity, gradient paths (~1 min, CPU)
python -m par.train --name snake_next_s0 --env snake --aux next --seed 0   # one run: ~3.7 h on an RTX 3090
bash scripts/run_all.sh 0                          # all 48 runs, sequentially on GPU 0
python -m par.analyze                              # results/*_curves.png, results/stats.md
python -m par.horizon --tag snake --seed 0
```

Each run writes `runs/<name>/log.jsonl` with one line per cycle, including diagnostics: PPO ratio / clip fraction /
KL / entropy, value explained variance, prediction loss against a baseline, per-module gradient norms, the
effective dimensionality of the representations, and the *re-run parity* (the night's re-run of a segment must
reproduce the day's log-probabilities exactly; any bug in state carry-over, resets or read-back shows up here).

## Code

```
par/envs.py      2048, Snake, delayed switch (batched NumPy)
par/kda.py       Kimi Delta Attention block (pure PyTorch, stepped recurrence)
par/model.py     agent
par/train.py     day/night PPO + auxiliary prediction
par/analyze.py   curves and statistics
par/horizon.py   how far ahead the representation predicts
tests/           rule checks and training sanity checks
```

## Related work

UNREAL ([Jaderberg et al. 2016](https://arxiv.org/abs/1611.05397)) and SPR ([Schwarzer et al. 2021](https://arxiv.org/abs/2007.05929))
add auxiliary prediction tasks to RL; successor representations go back to [Dayan 1993](https://doi.org/10.1162/neco.1993.5.4.613),
successor features and the `V = ψ·w` decomposition to [Barreto et al. 2017](https://arxiv.org/abs/1606.05312).
PPO: [Schulman et al. 2017](https://arxiv.org/abs/1707.06347); GAE: [Schulman et al. 2015](https://arxiv.org/abs/1506.02438).

## Limitations

Tiny environments and models; three seeds; one hyperparameter setting shared by all arms (not tuned per arm).
The successor-feature target uses a fixed discount (0.9) on 2048/Snake. Results say nothing about large-scale
settings.

## Authorship

Research questions, experiment design and analysis by the repository owner. The code was implemented with the help
of an AI coding assistant (Claude); every result here was produced by this code and can be regenerated with the
commands above.

