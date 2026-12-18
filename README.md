# Is policy-gradient noise α-stable?

Measuring the shape of PPO's minibatch gradient noise on MuJoCo, and testing whether an α-stable law describes it.

Course project, *Random Processes*, Fall 2026, Tsinghua Shenzhen International Graduate School.

<p align="center">
  <img src="assets/envs.png" width="760" alt="Frames of the trained HalfCheetah and Hopper agents">
</p>
<p align="center"><sub>The two tasks, rendered from the trained agents (best checkpoint of seed 1).
Top: HalfCheetah-v4. Bottom: Hopper-v4.</sub></p>

## The question

A policy gradient is always estimated from samples, so every PPO update follows the true gradient plus
noise. Convergence analyses assume that this noise has finite variance: the average of a minibatch of `m`
samples is then close to Gaussian and its width shrinks as `m^(-1/2)`. If the per-sample terms had
power-law tails with index α < 2, the variance would be infinite, the generalized central limit theorem
would give an **α-stable** limit, and the width would shrink only as `m^(1/α - 1)`.

We measured which picture holds for PPO:

- **Q1, shape:** is the noise better described by an α-stable law, a Gaussian or a Student-t law?
- **Q2, scaling:** does its width scale with the minibatch size `m` as the fitted law predicts?
- **Q3, reuse:** how does it change when PPO reuses a batch for ten epochs, and does the one-sided clipping
  make it asymmetric?

## Findings

| | |
|---|---|
| **Q1** | The noise is close to Gaussian at initialization and becomes heavy-tailed during training. At the best checkpoints the stable index fitted to minibatches of 64 is 1.38 to 1.61, and the Student-t has 2.0 to 3.3 degrees of freedom. On held-out data the **Student-t beats the stable law at 11 of 12 checkpoints**. |
| **Q2** | For a stable law the fitted index cannot depend on `m`. In the data it **rises from 1.24–1.45 at m = 16 to 1.94–2.00 at m = 1024**, while samples of stable laws put through the same procedure stay flat. The noise has heavy tails but finite variance. Going from 16 to 64 samples shrinks it by a factor 1.16–1.55, not 2. |
| **Q3** | With clipping, ten epochs on the same batch lower the index by at most 0.22. Without clipping (and without the gradient-norm bound) the policy leaves the data within one epoch and the index falls to about 1, the Cauchy value. The clipping is clearly asymmetric in the weights `w_t Â_t`, but not along random directions. |

## Figures

**Shape of the noise (Q1).** (a) Tails of the single contributions at the best checkpoint of each run,
against a Gaussian. (b) Tails of the 64-sample minibatch noise with the three fitted laws: the stable fit
keeps too much tail, the Student-t follows the data. (c) Student-t degrees of freedom over training.

<p align="center"><img src="assets/fig_tails.png" width="100%" alt="Shape of the noise"></p>

**Scaling with the minibatch size (Q2).** (a) The fitted stable index rises toward 2 with `m` at the trained
checkpoints; i.i.d. stable samples (violet) stay flat, a finite-variance Student-t sample (green) rises.
(b) The scale of the noise relative to `m = 64`, with the stable prediction (dotted) and the Gaussian rate
(dashed).

<p align="center"><img src="assets/fig_scaling.png" width="100%" alt="Scaling with the minibatch size"></p>

**Reusing the batch (Q3).** (a) Ratio against advantage after ten clipped epochs: colored samples have their
gradient set to zero by the clipping. (b, c) Fitted index over the epochs, with clipping (dark) and without
(light), from the half-gain (solid) and best (dashed) checkpoints.

<p align="center"><img src="assets/fig_reuse.png" width="100%" alt="Reusing the batch"></p>

## Method in brief

1. **Train** PPO with CleanRL's `ppo_continuous_action.py` (default hyperparameters, 10^6 steps) on
   HalfCheetah-v4 and Hopper-v4, seeds 1 and 2, saving a checkpoint every 10 iterations.
2. **Measure** at three checkpoints per run (initialization, half of the return gain, best return): freeze the
   networks and normalization, collect 50 000 transitions (25 parallel environments × 2000 steps), and
   project the per-sample gradient contributions `x_t = w_t Â_t uᵀ∇log π(a_t|s_t)` on 20 random directions `u`.
3. **Resample** 5000 minibatches for each `m = 16, 32, …, 1024` and form the noise
   `ξ_m = mean of m samples − mean of all samples`.
4. **Fit** the stable law by maximum likelihood with Nolan's density (SciPy `levy_stable`, tabulated once on a
   grid and interpolated), plus Student-t and Gaussian laws; compare them on held-out environment instances;
   calibrate the whole procedure on i.i.d. samples of known laws.
5. **Replay** the ten PPO epochs on one batch from the half-gain and best checkpoints, with and without
   clipping, and refit after every epoch.

## Reproducing

The project is a [uv](https://docs.astral.sh/uv/) environment (Python 3.10, gymnasium 0.29.1, mujoco 2.3.3,
torch 2.4.1, numpy 1.24.4, scipy, matplotlib).

```bash
uv sync
uv run python tests.py                                    # all "ok"
uv run python ppo_ckpt.py --env-id Hopper-v4 --seed 1     # one training run, ~40 min on a laptop CPU
uv run python ckpts.py list runs/<run>                    # returns and the 3 selected checkpoints
uv run python pipeline.py runs/<run1> runs/<run2> ...     # measurements and replays, ~10 min per run
uv run python analyze.py                                  # results/fits.csv
uv run python figures.py <folder>                         # fig_*.pdf and table_*.tex
uv run python render_envs.py runs/<HalfCheetah run> runs/<Hopper run> --out <folder>   # env_*.png
```

`results/fits.csv` (one row per fit, columns described in `analyze.py`) is included, so the tables and most
panels can be regenerated without rerunning the measurements. Checkpoints and raw measurements (about 760 MB) are not in
the repository; every script uses fixed seeds.

## Repository layout

| File | Content |
|---|---|
| `ppo_continuous_action.py` | CleanRL original, never modified (used by `tests.py`) |
| `ppo_ckpt.py` | CleanRL + checkpoints every `--ckpt-every` iterations (`diff ppo_continuous_action.py ppo_ckpt.py` shows the changes) |
| `ppo_utils.py` | load a checkpoint, frozen normalization, data collection, GAE, per-sample scores |
| `ckpts.py` | list the checkpoints of a run and select init / half gain / best return; evaluate one |
| `measure.py` | measurement at one checkpoint: batch, per-sample scores on random directions |
| `replay.py` | the 10 PPO epochs on one batch, with and without clipping (Q3) |
| `pipeline.py` | `measure.py` + `replay.py` on the selected checkpoints of one or more runs |
| `stats.py` | noise draws ξ_m; maximum likelihood of the stable law (Nolan's density), Student-t, Gaussian |
| `analyze.py` | all the fits, from `data/` (and synthetic laws) to `results/fits.csv` |
| `figures.py` | figures (PDF) and LaTeX tables, from `results/fits.csv` (and `data/` for some panels) |
| `render_envs.py` | frames of the trained agents at their best checkpoint |
| `tests.py` | checks of `ppo_utils` against gymnasium, CleanRL and autograd, and of the stable fit |
| `stable_grid.npz` | stable log-densities tabulated by `python stats.py` (~20 min to rebuild) |
| `results/fits.csv` | every fit of the study |
| `assets/` | images of this README (PNG renders of the figures made by `figures.py` and `render_envs.py`) |

<details>
<summary><b>Data formats</b></summary>

### Folders written by the scripts (not in the repository)

| Folder | Written by | Content |
|---|---|---|
| `runs/<run>/` | `ppo_ckpt.py` | TensorBoard logs, `ckpt/iter_XXXX.pt` |
| `data/<run>/iter_XXXX/` | `measure.py` | raw measurement, never modified afterwards |
| `data/<run>/iter_XXXX/replay/` | `replay.py` | `dataset_upd.npz`, `clip_kXX.npz`, `noclip_kXX.npz` (k = 1..10), `log.json` |
| `results/` | `analyze.py` | `fits.csv` |

### Checkpoint (`iter_XXXX.pt`, `torch.load(..., weights_only=False)`)

Saved at the start of iteration `XXXX` (the policy that collects that iteration's data; `iter_0001` =
initialization). Keys: `iteration`, `global_step`, `agent` (state dict), `optimizer` (Adam state, current
learning rate), `norm` (running mean/variance of observations, variance of the discounted return),
`args`, `mean_return_last10`.

### Measurement (`data/<run>/iter_XXXX/`)

Arrays are time-major, shape `(T, N, ...)`: `T` steps in each of `N` parallel environments
(default `T = 2000`, `N = 25`: 50 000 samples).

| File | Arrays |
|---|---|
| `meta.json` | settings, parameter sizes, stored coordinates, returns |
| `dataset.npz` | `obs` (normalized), `act`, `logp` = log π_θ(a\|s), `value`, `last_value` (N), `rew_raw`, `rew` (normalized), `terminated`, `truncated`, `done`, `adv` (GAE), `ret` (λ-return) |
| `directions.npz` | `U` (D, J): fixed random unit directions in the actor-parameter space |
| `snap_k00.npz` | at the actor θ'_k: `logp`, `score_u` = (∇log π) @ U (T, N, J), `score_coord` (T, N, 12) = ∇log π w.r.t. `actor_logstd` and `actor_mean.4.bias` |

### Replay (`data/<run>/iter_XXXX/replay/`, Q3)

From the checkpoint (actor, critic, Adam state), `replay.py` runs the 10 PPO epochs of CleanRL on one batch
of 2048 transitions `D_upd` (`dataset_upd.npz`: `obs`, `act`, `logp`, `adv`, `ret`, `value`), in two
branches: `clip` (CleanRL as is) and `noclip` (no ratio clipping, no value clipping, no gradient-norm bound).
After epoch k, `<branch>_kXX.npz` holds `logp`, `score_u` on the measurement batch (as in `snap_k00.npz`) and
`logp_upd`, `score_u_upd` on `D_upd`. `log.json`: settings and, per epoch, losses, KL and ratio quantiles.

### Per-sample gradient

The per-sample gradient of the PPO objective is assembled offline (`analyze.contributions`):

```
w      = exp(snap["logp"] - data["logp"])                    # = 1 at k = 0
A      = normalise(data["adv"])                              # over the whole batch
x      = w * A * snap["score_u"][..., j] * ~clipped,  clipped = (A > 0) & (w > 1 + eps) | (A < 0) & (w < 1 - eps)
```

</details>

## Credits

`ppo_continuous_action.py` and `ppo_ckpt.py` are taken from [CleanRL](https://github.com/vwxyzjn/cleanrl)
(MIT License, Copyright (c) 2019 CleanRL developers). The stable density is computed with
[SciPy](https://scipy.org)'s `levy_stable`, which implements Nolan's integral representation.
