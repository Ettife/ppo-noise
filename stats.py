"""Estimators of the noise analysis: the noise xi_m of a minibatch, and maximum-likelihood fits of three laws.

Stable law: maximum likelihood with the density computed by Nolan's method (scipy.stats.levy_stable,
parameterization S0), tabulated once on a grid of (alpha, beta, z) and interpolated, as Nolan's STABLE program
does. `python stats.py` builds the grid (about 20 minutes) into stable_grid.npz.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import levy_stable, t

GRID = Path(__file__).with_name("stable_grid.npz")
ALPHAS = np.round(np.arange(0.5, 2.0001, 0.025), 3)
BETAS = np.round(np.arange(-1.0, 1.0001, 0.1), 2)
TS = np.linspace(-np.arcsinh(1e4), np.arcsinh(1e4), 401)  # z = sinh(t): dense near 0, up to |z| = 1e4
MS = [16, 32, 64, 128, 256, 512, 1024]  # minibatch sizes


def noise(x, m, reps, rng):
    """reps draws of xi_m: mean of m distinct samples of x, minus the mean of x."""
    return np.array([x[rng.choice(len(x), m, replace=False)].mean() for _ in range(reps)]) - x.mean()


def _robust_scale(x):
    q1, q3 = np.percentile(x, [25, 75])
    return (q3 - q1) / 1.349  # = standard deviation for a Gaussian


# ------------------------------------------------------------------ stable law (Nolan's density, tabulated)
def build_grid():
    levy_stable.parameterization = "S0"
    z = np.sinh(TS)
    logf = np.empty((len(ALPHAS), len(BETAS), len(TS)))
    for i, a in enumerate(ALPHAS):
        for j, b in enumerate(BETAS):
            logf[i, j] = np.log(np.maximum(levy_stable.pdf(z, a, b), 1e-300))
        print(f"alpha = {a:.3f} done", flush=True)
    np.savez_compressed(GRID, alphas=ALPHAS, betas=BETAS, ts=TS, logf=logf)


_grid = None


def _logf_curve(a, b):
    """log-density of S0(a, b, 1, 0) at z = sinh(TS): cubic (Catmull-Rom) in alpha, linear in beta."""
    global _grid
    if _grid is None:
        g = np.load(GRID)
        _grid = (g["alphas"], g["betas"], g["ts"], g["logf"])
    A, B, ts, L = _grid
    i = min(max(np.searchsorted(A, a) - 1, 0), len(A) - 2)
    j = min(max(np.searchsorted(B, b) - 1, 0), len(B) - 2)
    u, v = (a - A[i]) / (A[i + 1] - A[i]), (b - B[j]) / (B[j + 1] - B[j])
    wa = [(-u ** 3 + 2 * u ** 2 - u) / 2, (3 * u ** 3 - 5 * u ** 2 + 2) / 2, (-3 * u ** 3 + 4 * u ** 2 + u) / 2,
          (u ** 3 - u ** 2) / 2]
    La = sum(w * L[min(max(i + d, 0), len(A) - 1)] for w, d in zip(wa, (-1, 0, 1, 2)))  # (beta, t) at alpha = a
    return (1 - v) * La[j] + v * La[j + 1], ts


def stable_logpdf(x, alpha, beta, gamma, delta):
    """log-density of S0(alpha, beta, gamma, delta) at x."""
    curve, ts = _logf_curve(alpha, beta)
    return np.interp(np.arcsinh((x - delta) / gamma), ts, curve) - np.log(gamma)


def fit_stable(x):
    """ML estimate {alpha, beta, gamma, delta} (S0), started from McCulloch's quantile estimate."""
    a0, b0 = levy_stable._fitstart(x)[:2]
    g0 = _robust_scale(x) / np.sqrt(2)  # S(2, 0, gamma) = N(0, 2 gamma^2)
    start = [min(max(a0, 0.55), 1.99), float(np.clip(b0, -0.95, 0.95)), np.log(g0), np.median(x)]

    def nll(p):
        a, b, lg, d = p
        if not (0.5 <= a <= 2.0 and -1 <= b <= 1):
            return np.inf
        return -stable_logpdf(x, a, b, np.exp(lg), d).sum()

    p = start
    for _ in range(2):  # one restart from the optimum: Nelder-Mead can stop early in beta when alpha is near 2
        p = minimize(nll, p, method="Nelder-Mead",
                     options={"xatol": 1e-4, "fatol": 1e-3, "maxiter": 4000, "maxfev": 8000}).x
    a, b, lg, d = p
    return {"alpha": a, "beta": b, "gamma": float(np.exp(lg)), "delta": d}


# ------------------------------------------------------------------ Student-t and Gaussian
def fit_student(x):
    """ML estimate {nu, loc, scale}, best of several starting values of nu (one start can stop at a local optimum)."""
    fits = [t.fit(x, nu0, loc=np.median(x), scale=_robust_scale(x)) for nu0 in (2.5, 5.0, 15.0, 50.0)]
    nu, loc, scale = max(fits, key=lambda f: t.logpdf(x, *f).sum())
    return {"nu": nu, "loc": loc, "scale": scale}


def heldout_scores(fit_sample, test_sample):
    """Mean log-likelihood on test_sample of the Gaussian, Student-t and stable laws fitted on fit_sample."""
    s, st = fit_stable(fit_sample), fit_student(fit_sample)
    mu, sd = fit_sample.mean(), fit_sample.std()
    return {"gauss": np.mean(-0.5 * np.log(2 * np.pi * sd ** 2) - (test_sample - mu) ** 2 / (2 * sd ** 2)),
            "student": np.mean(t.logpdf(test_sample, st["nu"], st["loc"], st["scale"])),
            "stable": np.mean(stable_logpdf(test_sample, s["alpha"], s["beta"], s["gamma"], s["delta"]))}


if __name__ == "__main__":
    if GRID.exists() and "--force" not in sys.argv:
        print(f"{GRID} exists (use --force to rebuild)")
    else:
        build_grid()
