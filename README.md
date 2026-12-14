# ppo-noise

Shape of the minibatch gradient noise of PPO (CleanRL `ppo_continuous_action.py`, MuJoCo).

## Files

| File | Content |
|---|---|
| `ppo_continuous_action.py` | CleanRL original, never modified |
| `ppo_ckpt.py` | CleanRL + checkpoints every `--ckpt-every` iterations (`diff ppo_continuous_action.py ppo_ckpt.py` shows the changes) |
| `ppo_utils.py` | load a checkpoint, frozen normalisation, data collection, GAE, per-sample scores |
| `ckpts.py` | list the checkpoints of a run, evaluate one |
| `measure.py` | snapshot `k = 0` on one checkpoint |
| `analyze.py` | tails of the contributions, shape and scaling of the minibatch noise |
| `synthetic.py` | calibration: the same statistics on synthetic laws with known tails |
| `tests.py` | checks of `ppo_utils` against gymnasium, CleanRL and autograd |

Environment: own uv project (`pyproject.toml`, `uv.lock`): Python 3.10 and the same versions as the CleanRL
lock (gymnasium 0.29.1, mujoco 2.3.3, numpy 1.24.4, torch 2.4.1), plus scipy and matplotlib.
`uv sync` creates `.venv`; run scripts with `uv run python <script>.py`.

## Workflow

```
python tests.py                                         # all "ok"
python ppo_ckpt.py --seed 1                             # ~30 min, runs/<run>/ckpt/iter_XXXX.pt
python ckpts.py list runs/<run>                         # choose init / 50% / max
python ckpts.py eval runs/<run>/ckpt/iter_XXXX.pt       # return close to the training one
python measure.py runs/<run>/ckpt/iter_XXXX.pt          # data/<run>/iter_XXXX/
python analyze.py data/<run>/iter_XXXX                  # results/<run>/iter_XXXX/
python synthetic.py --compare results/<run>/iter_XXXX/summary_k00.csv   # calibration + real data as last row
```

## Folders

| Folder | Written by | Content |
|---|---|---|
| `runs/<run>/` | `ppo_ckpt.py` | TensorBoard logs, `ckpt/iter_XXXX.pt` |
| `data/<run>/iter_XXXX/` | `measure.py` | raw measurement, never modified afterwards |
| `results/<run>/iter_XXXX/` | `analyze.py` | `summary_kXX.csv` (all directions), `fig_kXX_uJJ.png` |
| `results/synthetic/` | `synthetic.py` | `summary.csv` |

`results/` can always be regenerated from `data/` (fixed seeds).

## Checkpoint (`iter_XXXX.pt`, `torch.load(..., weights_only=False)`)

Saved at the start of iteration `XXXX` (the policy that collects that iteration's data; `iter_0001` =
initialisation). Keys: `iteration`, `global_step`, `agent` (state dict), `optimizer` (Adam state, current
learning rate), `norm` (running mean/variance of observations, variance of the discounted return),
`args`, `mean_return_last10`.

## Measurement (`data/<run>/iter_XXXX/`)

Arrays are time-major, shape `(T, N, ...)`: `T` steps in each of `N` parallel environments
(default `T = 2000`, `N = 25`: 50 000 samples, 50 complete episodes).

| File | Arrays |
|---|---|
| `meta.json` | settings, parameter sizes, stored coordinates, returns |
| `dataset.npz` | `obs` (normalised), `act`, `logp` = log pi_theta(a\|s), `value`, `last_value` (N), `rew_raw`, `rew` (normalised), `terminated`, `truncated`, `done`, `adv` (GAE), `ret` (lambda-return) |
| `directions.npz` | `U` (D, J): fixed random unit directions, D = 5708 actor parameters |
| `snap_k00.npz` | at the actor theta'_k: `logp`, `score_u` = (grad log pi) @ U (T, N, J), `score_coord` (T, N, 12) = grad log pi w.r.t. `actor_logstd` and `actor_mean.4.bias` |

The per-sample gradient of the PPO objective is assembled offline from the stored quantities:

```
w      = exp(snap["logp"] - data["logp"])                    # = 1 at k = 0
A      = normalise(data["adv"])                              # choice of the analysis
x_nc   = w * A * snap["score_u"][..., j]                     # projection of the unclipped gradient
x      = x_nc * ~clipped,  clipped = (A > 0) & (w > 1 + eps) | (A < 0) & (w < 1 - eps)
```

so that the advantage normalisation, lambda (from `rew`, `value`, `done`) and clipping can be changed
without collecting the data again.

## Credits

`ppo_continuous_action.py` and `ppo_ckpt.py` are taken from [CleanRL](https://github.com/vwxyzjn/cleanrl)
(MIT License, Copyright (c) 2019 CleanRL developers).
