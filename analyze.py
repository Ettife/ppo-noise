"""Analysis of one snapshot: tails of the per-sample contributions, shape and scaling of the minibatch noise.

    python analyze.py data/<run>/iter_XXXX [--snap 0] [--fig-dirs 0 | 0,3,7 | all]

For every direction u_j: contributions x_b = u_j^T g_b (PPO objective, clipping included, advantages
normalised over the whole batch), and minibatch noise xi = mean of m random x_b - mean of all x_b.
Reads data/<run>/<iter>/ (never modified). Prints a table over the directions and writes to
results/<run>/<iter>/: summary_kXX.csv (all directions) and fig_kXX_uJJ.png (directions in --fig-dirs).
The figures are recomputed from the stored data with a fixed seed: rerunning gives the same output.

Estimators:
    Hill        tail index on the r largest values: of |x| for r = 100, 500, 2000, and of each tail for r = 500
    McCulloch   quantile estimator of the alpha-stable parameters (scipy), on xi with m = 64
    scaling     slope s of log IQR(xi_m) against log m; a stable law gives s = 1/alpha - 1 (Gaussian: -1/2)
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kurtosis, levy_stable, norm

MS = [16, 32, 64, 128, 256, 512, 1024]


def contributions(data_dir, snap):
    """(B, J) projections of the per-sample PPO gradient at snapshot k, and the clipped mask (B,)."""
    d, s = np.load(data_dir / "dataset.npz"), np.load(data_dir / f"snap_k{snap:02d}.npz")
    eps = json.loads((data_dir / "meta.json").read_text())["clip_coef"]
    w = np.exp(s["logp"] - d["logp"]).ravel()
    A = ((d["adv"] - d["adv"].mean()) / d["adv"].std()).ravel()  # global normalisation (CleanRL: per minibatch)
    clipped = ((A > 0) & (w > 1 + eps)) | ((A < 0) & (w < 1 - eps))  # min() picks the constant term
    X = (w * A * ~clipped)[:, None] * s["score_u"].reshape(len(w), -1)
    return X, clipped


def hill(y, r):
    """Hill estimate of the tail index alpha* from the r largest values of y > 0."""
    y = np.sort(y)[::-1]
    return 1.0 / np.mean(np.log(y[:r] / y[r]))


def noise(x, m, reps, rng):
    """reps samples of xi = mean of m distinct random entries of x - mean of x."""
    return np.array([x[rng.choice(len(x), m, replace=False)].mean() for _ in range(reps)]) - x.mean()


def iqr(v):
    q1, q3 = np.percentile(v, [25, 75])
    return q3 - q1


def analyse(x, reps, rng):
    """All statistics of one sample x of contributions (same function for real and synthetic data)."""
    xi = {m: noise(x, m, reps, rng) for m in MS}
    slope = np.polyfit(np.log(MS), np.log([iqr(xi[m]) for m in MS]), 1)[0]
    a, b, _, _ = levy_stable._fitstart(xi[64])  # McCulloch (1986) quantile estimator
    stats = {"kurt_x": kurtosis(x, fisher=False),
             **{f"hill_r{r}": hill(np.abs(x), r) for r in (100, 500, 2000)},
             "hill_right_r500": hill(x[x > 0], 500), "hill_left_r500": hill(-x[x < 0], 500),
             "alpha_mcc_64": a, "beta_mcc_64": b, "kurt_xi64": kurtosis(xi[64], fisher=False),
             "slope": slope, "alpha_slope": 1 / (1 + slope)}
    return stats, xi


def figure(x, xi, path, title):
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    # (a) contributions, against a Gaussian with the same mean and standard deviation
    h, e, _ = ax[0, 0].hist(x, bins=200, density=True, log=True, alpha=0.6, label="$x_b$")
    g = np.linspace(e[0], e[-1], 400)
    ax[0, 0].plot(g, norm.pdf(g, x.mean(), x.std()), "k--", label="Gaussian")
    ax[0, 0].set(title="single contributions $x_b$", ylim=(h[h > 0].min() / 2, h.max() * 3))
    ax[0, 0].legend()
    # (b) Hill plot
    rs = np.unique(np.logspace(1.5, np.log10(len(x) // 10), 40).astype(int))
    for y, lab in ((x[x > 0], "right tail"), (-x[x < 0], "left tail")):
        ax[0, 1].plot(rs, [hill(y, r) for r in rs], label=lab)
    ax[0, 1].axhline(2, color="k", ls=":", lw=1)
    ax[0, 1].set(xscale="log", xlabel="r (largest values used)", ylabel=r"$\hat\alpha^*$", title="Hill plot")
    ax[0, 1].legend()
    # (c) minibatch noise, m = 64: histogram and QQ-plot against a Gaussian
    v = np.sort(xi[64])
    q = norm.ppf((np.arange(1, len(v) + 1) - 0.5) / len(v))
    ax[1, 0].plot(q, (v - v.mean()) / v.std(), ".", ms=2, label=r"$\xi$, m = 64")
    ax[1, 0].plot(q, q, "k--", lw=1, label="Gaussian")
    ax[1, 0].set(xlabel="Gaussian quantiles", ylabel="standardised quantiles", title="QQ-plot of the noise")
    ax[1, 0].legend()
    # (d) scaling of the noise with m
    s = [iqr(xi[m]) for m in MS]
    ax[1, 1].loglog(MS, s, "o-", label=r"IQR($\xi_m$)")
    ax[1, 1].loglog(MS, s[0] * (np.array(MS) / MS[0]) ** -0.5, "k--", label=r"$m^{-1/2}$ (Gaussian)")
    ax[1, 1].set(xlabel="minibatch size m", title="scaling of the noise")
    ax[1, 1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(a):
    data_dir = Path(a.data_dir)
    out = Path(a.results, data_dir.parent.name, data_dir.name)
    out.mkdir(parents=True, exist_ok=True)
    X, clipped = contributions(data_dir, a.snap)
    fig_dirs = range(X.shape[1]) if a.fig_dirs == "all" else [int(j) for j in a.fig_dirs.split(",")]
    print(f"{data_dir} k={a.snap}: {X.shape[0]} samples, {X.shape[1]} directions, clipped fraction {clipped.mean():.3f}")
    keep = ~clipped  # zero contributions excluded from the tail estimates
    rows = []
    for j in range(X.shape[1]):
        r, xi = analyse(X[keep, j], a.reps, np.random.default_rng(a.seed + j))
        rows.append(r)
        if j in fig_dirs:
            figure(X[keep, j], xi, out / f"fig_k{a.snap:02d}_u{j:02d}.png",
                   f"{data_dir.parent.name} / {data_dir.name}, k = {a.snap}, u_{j}")
    keys = list(rows[0])
    print("dir " + " ".join(f"{k:>13}" for k in keys))
    for j, r in enumerate(rows):
        print(f"{j:>3} " + " ".join(f"{r[k]:>13.3f}" for k in keys))
    print("med " + " ".join(f"{np.median([r[k] for r in rows]):>13.3f}" for k in keys))
    np.savetxt(out / f"summary_k{a.snap:02d}.csv", [[j] + [r[k] for k in keys] for j, r in enumerate(rows)],
               delimiter=",", header=",".join(["dir"] + keys), comments="", fmt=["%d"] + ["%.5f"] * len(keys))
    print(f"saved {out}/summary_k{a.snap:02d}.csv and {len(fig_dirs)} figure(s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data_dir")
    p.add_argument("--snap", type=int, default=0, help="snapshot k")
    p.add_argument("--fig-dirs", default="0", help="directions with a figure: '0', '0,3,7' or 'all'")
    p.add_argument("--results", default="results", help="root folder of the outputs")
    p.add_argument("--reps", type=int, default=5000, help="random minibatches per minibatch size")
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
