"""Fits of the noise, from data/ (measure.py, replay.py) and from synthetic laws.

    python analyze.py                  -> results/fits.csv

One row per fit: the noise xi_m (minibatch size m, direction u_j) of
    source = ppo        checkpoint (env, seed, stage: init / half / max) at epoch k of a replay branch
                        (k = 0 is the measurement itself; branch = clip / noclip from k = 1)
    source = synthetic  i.i.d. samples of a known law (law, seed)
Columns
    alpha, beta, gamma, delta   stable law, maximum likelihood with Nolan's density (stats.fit_stable), all m
    nu, nu_scale                Student-t, maximum likelihood (m = 64 only)
    heldout_gauss, heldout_student, heldout_stable
                                mean log-likelihood of each law fitted on environments 0-11 and evaluated on
                                environments 12-24 (independent trajectories; m = 64, k = 0 only)
    zero_frac, kl               replay: fraction of samples whose PPO gradient is zero, and KL(pi_0 || pi_k)
Contributions: x_t = w_t A_t u_j^T grad log pi, A normalised over the batch, x_t = 0 where PPO clips the sample.
"""
import csv
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import levy_stable
from scipy.stats import t as student

import stats
from ckpts import read_ckpts, select

DIRS = range(20)  # all measured directions
REPS = 5000  # draws of xi_m
M_SHAPE = 64  # minibatch size of PPO (CleanRL): Student-t fit and held-out comparison
REPLAY_EPOCHS = (1, 5, 10)
SPLIT = 12  # environments 0-11 for fitting, 12-24 for evaluating
LAWS = {"gaussian": lambda n, r: r.standard_normal(n),
        "stable 1.5": lambda n, r: levy_stable.rvs(1.5, 0, size=n, random_state=r),
        "stable 1.75": lambda n, r: levy_stable.rvs(1.75, 0, size=n, random_state=r),
        "student 2.5": lambda n, r: student.rvs(2.5, size=n, random_state=r),
        "student 3": lambda n, r: student.rvs(3, size=n, random_state=r)}
COLUMNS = ["source", "env", "law", "seed", "stage", "step", "branch", "epoch", "dir", "m", "alpha", "beta",
           "gamma", "delta", "nu", "nu_scale", "heldout_gauss", "heldout_student", "heldout_stable",
           "zero_frac", "kl"]


def xi(x, m, seed):
    """The draws of xi_m used everywhere (fixed seed per direction / sample)."""
    return stats.noise(np.asarray(x, dtype=np.float64).ravel(), m, REPS, np.random.default_rng(seed))


def contributions(meas, snap_file=None, clip=True):
    """x (T, N, J), A (T, N), w (T, N), zero (T, N) at the snapshot snap_file (None: the measurement, k = 0)."""
    d = np.load(meas / "dataset.npz")
    A = (d["adv"] - d["adv"].mean()) / d["adv"].std()
    snap = np.load(meas / "snap_k00.npz" if snap_file is None else snap_file)
    w = np.exp(snap["logp"] - d["logp"])
    eps = json.loads((meas / "meta.json").read_text())["clip_coef"]
    zero = (((A > 0) & (w > 1 + eps)) | ((A < 0) & (w < 1 - eps))) if clip else np.zeros(A.shape, dtype=bool)
    return (w * A * ~zero)[..., None] * snap["score_u"], A, w, zero


def measurements():
    """dict(run, env, seed, stage, step, meas) for every selected checkpoint that has been measured."""
    out = []
    for run_dir in sorted(Path("runs").iterdir()):
        rows = read_ckpts(run_dir)
        steps = {r[0]: r[2] for r in rows}
        env, _, seed, _ = run_dir.name.split("__")
        for stage, name in select(rows).items():
            meas = Path("data", run_dir.name, Path(name).stem)
            if (meas / "meta.json").exists():
                out.append({"run": run_dir.name, "env": env.replace("-v4", ""), "seed": int(seed), "stage": stage,
                            "step": steps[name], "meas": meas})
    return out


def fit(x, m, seed):
    """Stable fit of xi_m; at m = M_SHAPE also the Student-t fit."""
    v = xi(x, m, seed)
    row = {"m": m, **stats.fit_stable(v)}
    if m == M_SHAPE:
        s = stats.fit_student(v)
        row.update({"nu": s["nu"], "nu_scale": s["scale"]})
    return row


def job_measurement(c):
    """k = 0 at one checkpoint: all minibatch sizes, held-out comparison at m = M_SHAPE."""
    x = contributions(c["meas"])[0]
    base = {"source": "ppo", **{k: c[k] for k in ("env", "seed", "stage", "step")}, "branch": "", "epoch": 0}
    rows = []
    for j in DIRS:
        for m in stats.MS:
            rows.append({**base, "dir": j, **fit(x[..., j], m, j)})
            if m == M_SHAPE:
                ho = stats.heldout_scores(xi(x[:, :SPLIT, j], m, 100 + j), xi(x[:, SPLIT:, j], m, 200 + j))
                rows[-1].update({f"heldout_{k}": v for k, v in ho.items()})
    print(f"{c['env']} s{c['seed']} {c['stage']}: k=0 done", flush=True)
    return rows


def job_replay(c, branch, k):
    """Epoch k of a replay branch, m = M_SHAPE."""
    x, A, w, zero = contributions(c["meas"], c["meas"] / "replay" / f"{branch}_k{k:02d}.npz", clip=branch == "clip")
    base = {"source": "ppo", **{key: c[key] for key in ("env", "seed", "stage", "step")}, "branch": branch,
            "epoch": k, "zero_frac": zero.mean(), "kl": float(np.mean((w - 1) - np.log(w)))}
    rows = [{**base, "dir": j, **fit(x[..., j], M_SHAPE, j)} for j in DIRS]
    print(f"{c['env']} s{c['seed']} {c['stage']}: {branch} k={k} done", flush=True)
    return rows


def job_synthetic(law, seed, n=50000):
    x = LAWS[law](n, np.random.default_rng(seed))
    return [{"source": "synthetic", "law": law, "seed": seed, "dir": 0, **fit(x, m, seed)} for m in stats.MS]


def main():
    cases = measurements()
    jobs = [(job_measurement, (c,)) for c in cases]
    jobs += [(job_replay, (c, b, k)) for c in cases if (c["meas"] / "replay" / "log.json").exists()
             for b in ("clip", "noclip") for k in REPLAY_EPOCHS]
    jobs += [(job_synthetic, (law, s)) for law in LAWS for s in range(3)]
    with Pool(os.cpu_count()) as pool:
        results = pool.starmap(run_job, jobs)
    Path("results").mkdir(exist_ok=True)
    with open("results/fits.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, restval="")
        w.writeheader()
        for rows in results:
            w.writerows({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    print(f"results/fits.csv: {sum(map(len, results))} rows from {len(cases)} checkpoints")


def run_job(f, args):
    return f(*args)


if __name__ == "__main__":
    main()
