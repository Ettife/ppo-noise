"""Calibration of the estimators of analyze.py on synthetic laws with known tails, at the sizes of the measurement.

    python synthetic.py [--compare results/<run>/<iter>/summary_k00.csv]

Each law gives the "fingerprint" of the estimators under a known hypothesis: true tail index alpha* of the samples,
and limit law of the minibatch mean (alpha-stable with alpha = alpha* if alpha* < 2, Gaussian otherwise).
The statistics are those of analyze.analyse, i.e. the same columns as summary_kXX.csv; with --compare, the median
over the directions of a real snapshot is printed as a last row. Reads no project data unless --compare is given;
writes results/synthetic/summary.csv (mean and std over the seeds).
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import levy_stable, t

from analyze import analyse

LAWS = {  # name: (sampler, alpha* of the samples, alpha of the limit of the mean)
    "gaussian": (lambda n, r: r.standard_normal(n), np.inf, 2.0),
    "stable 1.5": (lambda n, r: levy_stable.rvs(1.5, 0, size=n, random_state=r), 1.5, 1.5),
    "stable 1.75": (lambda n, r: levy_stable.rvs(1.75, 0, size=n, random_state=r), 1.75, 1.75),
    "stable 1.9": (lambda n, r: levy_stable.rvs(1.9, 0, size=n, random_state=r), 1.9, 1.9),
    "student-t 2.5": (lambda n, r: t.rvs(2.5, size=n, random_state=r), 2.5, 2.0),
    "student-t 3": (lambda n, r: t.rvs(3, size=n, random_state=r), 3.0, 2.0),
    "student-t 5": (lambda n, r: t.rvs(5, size=n, random_state=r), 5.0, 2.0),
}


def row(name, a_star, a_lim, values):
    return f"{name:<16}{a_star:>7}{a_lim:>7}" + "".join(f"{v:>12.2f}" for v in values)


def main(a):
    results = {}
    for name, (sample, a_star, a_lim) in LAWS.items():
        stats = [analyse(sample(a.n, np.random.default_rng(s)), a.reps, np.random.default_rng(1000 + s))[0]
                 for s in range(a.seeds)]
        results[name] = (a_star, a_lim, stats)
    keys = list(stats[0])

    print(f"n = {a.n}, mean over {a.seeds} seeds (std in the csv)\n")
    short = {"kurt_x": "kurt x", "hill_r100": "Hill r100", "hill_r500": "Hill r500", "hill_r2000": "Hill r2000",
             "hill_right_r500": "Hill right", "hill_left_r500": "Hill left", "alpha_mcc_64": "McC alpha",
             "beta_mcc_64": "McC beta", "kurt_xi64": "kurt xi64", "slope": "slope", "alpha_slope": "alpha slope"}
    print(f"{'law':<16}{'alpha*':>7}{'limit':>7}" + "".join(f"{short.get(k, k):>12}" for k in keys))
    lines = [",".join(["law", "alpha_star", "alpha_limit"] + [f"{k}_{s}" for k in keys for s in ("mean", "std")])]
    for name, (a_star, a_lim, stats) in results.items():
        v = np.array([[s[k] for k in keys] for s in stats])
        print(row(name, f"{a_star:.2f}", f"{a_lim:.2f}", v.mean(0)))
        lines.append(",".join([name, str(a_star), str(a_lim)] + [f"{x:.5f}" for p in zip(v.mean(0), v.std(0)) for x in p]))
    if a.compare:
        d = np.genfromtxt(a.compare, delimiter=",", names=True)
        print(row("data (median)", "?", "?", [np.median(d[k]) for k in keys]))

    out = Path(a.results, "synthetic")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.csv").write_text("\n".join(lines) + "\n")
    print(f"\nsaved {out}/summary.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--compare", help="summary_kXX.csv of a real snapshot, shown as a last row")
    p.add_argument("--n", type=int, default=50000)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--reps", type=int, default=5000)
    p.add_argument("--results", default="results", help="root folder of the outputs")
    main(p.parse_args())
