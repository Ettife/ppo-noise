"""Figures and tables of the report, from results/fits.csv (analyze.py) and, for three panels, from data/.

    python figures.py OUT        -> OUT/fig_tails.pdf, fig_scaling.pdf, fig_reuse.pdf, table_*.tex
"""
import csv
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import norm, t

import stats
from analyze import M_SHAPE, contributions, measurements, xi

DETAIL = ("HalfCheetah", 1, "max")  # checkpoint shown in detail: Fig. 2(a, b), Fig. 3(b), Fig. 4(a)
STAGES = {"init": "init", "half": "half gain", "max": "max return"}
BLUE, ORANGE, AQUA, VIOLET, GRAY, INK = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#9a9a9a", "#191919"
ENV_COLOR = {"HalfCheetah": BLUE, "Hopper": ORANGE}  # every mark of an environment, in all figures
ENV_LIGHT = {"HalfCheetah": "#8fbdf0", "Hopper": "#f8b18c"}  # the same hue, lighter: no clipping in Fig. 4
STAGE_SHADE = {"HalfCheetah": {"init": "#a9cbf2", "half": "#5b9ae4", "max": "#1d58a3"},  # light to dark: training
               "Hopper": {"init": "#f9c6a8", "half": "#f08a4b", "max": "#b0480f"},
               "legend": {"init": "#c4c4c4", "half": "#8a8a8a", "max": "#3a3a3a"}}
FULL = 7.16  # IEEE text width (inches)
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42})


# ------------------------------------------------------------------ reading results/fits.csv
def load():
    rows = list(csv.DictReader(open("results/fits.csv")))
    for r in rows:
        for k, v in r.items():
            if v != "" and k not in ("source", "env", "law", "stage", "branch"):
                r[k] = float(v)
    return rows


def med(rows, col, **where):
    """Median of col over the rows matching where (e.g. over directions, or seeds and directions)."""
    v = [r[col] for r in rows if all(r[k] == val for k, val in where.items())]
    assert v, f"no rows for {where}"
    return float(np.median(v))


def runs(rows):
    return sorted({(r["env"], int(r["seed"])) for r in rows if r["source"] == "ppo"})


_CASES = []


def cases():
    """The measured checkpoints (analyze.measurements), read once."""
    if not _CASES:
        _CASES.extend(measurements())
    return _CASES


def detail():
    return next(c for c in cases() if (c["env"], c["seed"], c["stage"]) == DETAIL)


def robust_units(x):
    """|x - median| / (IQR / 1.349) per direction (last axis), pooled over directions."""
    x = x.reshape(-1, x.shape[-1]).astype(float)
    q1, med, q3 = np.percentile(x, [25, 50, 75], axis=0)
    return (np.abs(x - med) / ((q3 - q1) / 1.349)).ravel()


def survival(v):
    v = np.sort(v)
    return v, 1.0 - np.arange(len(v)) / len(v)


def title(ax, s):
    ax.set_title(s, loc="left")


def run_style(env, seed):
    """Environment: colour, filled (HalfCheetah) or open (Hopper) markers; seed: line style and marker shape."""
    return {"color": ENV_COLOR[env], "ls": "-" if seed == 1 else "--", "marker": "o" if seed == 1 else "s",
            "ms": 3, "mfc": ENV_COLOR[env] if env == "HalfCheetah" else "white", "lw": 1}


def run_handles():
    """Legend entries that explain run_style."""
    return [Line2D([], [], **run_style(e, 1), label=e) for e in ENV_COLOR] + \
        [Line2D([], [], **{**run_style("HalfCheetah", s), "color": GRAY, "mfc": GRAY}, label=f"seed {s}")
         for s in (1, 2)]


PPO0 = {"source": "ppo", "epoch": 0}  # rows of the measurements (k = 0)


# ------------------------------------------------------------------ Fig. 2: shape of the noise (Q1)
def tail_curve(ax, f, c, x):
    """Panel (b) for one run: tail of xi_64 (direction 0) with the three laws fitted to it."""
    v_xi = xi(x, M_SHAPE, 0)  # the same draws as analyze.py (direction 0)
    m0, s = np.median(v_xi), stats._robust_scale(v_xi)
    v, p = survival(np.abs(v_xi - m0) / s)
    ax.loglog(v[v > 0.3], p[v > 0.3], ".", ms=1.4, color=INK, rasterized=True)
    g = np.logspace(np.log10(0.3), np.log10(v.max() * 1.3), 60)
    z = m0 + np.linspace(-1.5, 1.5, 30001) * v.max() * 1.3 * s
    dens = np.exp(stats.stable_logpdf(z, f["alpha"], f["beta"], f["gamma"], f["delta"]))
    F = np.concatenate([[0], np.cumsum((dens[1:] + dens[:-1]) / 2 * np.diff(z))])
    F /= F[-1]
    ax.loglog(g, 2 * norm.sf(g * s / v_xi.std()), ":", color=INK, lw=1)
    ax.loglog(g, np.interp(m0 - g * s, z, F) + 1 - np.interp(m0 + g * s, z, F), color=VIOLET, lw=1.1)
    ax.loglog(g, t.cdf(m0 - g * s, f["nu"], m0, f["nu_scale"]) + t.sf(m0 + g * s, f["nu"], m0, f["nu_scale"]),
              color=AQUA, lw=1.1)
    ax.text(0.04, 0.04, f"{c['env']}\nseed {c['seed']}", transform=ax.transAxes, fontsize=7, va="bottom",
            linespacing=1.15)  # lower left and upper right: empty in every run
    ax.text(0.96, 0.95, rf"$\alpha={f['alpha']:.2f}$" + "\n" + rf"$\nu={f['nu']:.1f}$", transform=ax.transAxes,
            fontsize=7, va="top", ha="right", linespacing=1.15)
    return v.max()


def fig_tails(rows, out):
    fig = plt.figure(figsize=(FULL, 2.75))
    outer = fig.add_gridspec(1, 3, width_ratios=[1, 1.3, 1], wspace=0.34, left=0.07, right=0.99, top=0.9, bottom=0.3)
    a, c_ax = fig.add_subplot(outer[0]), fig.add_subplot(outer[2])
    inner = outer[1].subgridspec(2, 2, hspace=0.1, wspace=0.08)
    b = np.array([[fig.add_subplot(inner[i, j]) for j in range(2)] for i in range(2)])
    best = sorted((c for c in cases() if c["stage"] == "max"), key=lambda c: (c["env"], c["seed"]))

    for c in best:
        z = np.sort(robust_units(contributions(c["meas"])[0]))
        g = np.logspace(np.log10(0.5), np.log10(z[-1]), 300)
        p = 1.0 - np.searchsorted(z, g, side="right") / z.size
        a.loglog(g[p > 0], p[p > 0], color=ENV_COLOR[c["env"]], ls=run_style(c["env"], c["seed"])["ls"], lw=1.1)
    g = np.logspace(np.log10(0.5), np.log10(5), 100)
    a.loglog(g, 2 * norm.sf(g), ":", color=INK, lw=1)
    a.set_ylim(1e-6, 1.3)
    a.set_xlabel("threshold (robust units)")
    a.set_ylabel(r"$P(|x_t|>\mathrm{threshold})$")
    title(a, r"(a) single contributions $x_t$")

    vmax = []
    for ax, c in zip(b.ravel(), best):
        f = {k: med(rows, k, **PPO0, env=c["env"], seed=c["seed"], stage=c["stage"], dir=0, m=M_SHAPE)
             for k in ("alpha", "beta", "gamma", "delta", "nu", "nu_scale")}
        vmax.append(tail_curve(ax, f, c, contributions(c["meas"])[0][..., 0].ravel().astype(float)))
    for i, ax in enumerate(b.ravel()):
        ax.set_xlim(0.3, max(vmax) * 1.3)
        ax.set_ylim(1.5e-4, 1.3)
        ax.tick_params(labelbottom=i >= 2, labelleft=i % 2 == 0)
    b[1, 0].set_xlabel(r"threshold (robust units)")
    b[1, 0].xaxis.set_label_coords(1.04, -0.32)
    b[0, 0].set_ylabel(r"$P(|\xi_{64}|>\mathrm{threshold})$")
    b[0, 0].yaxis.set_label_coords(-0.32, -0.05)
    title(b[0, 0], r"(b) minibatch noise $\xi_{64}$")

    for env, seed in runs(rows):
        y = [med(rows, "nu", **PPO0, env=env, seed=seed, stage=st, m=M_SHAPE) for st in STAGES]
        c_ax.semilogy(range(3), y, **run_style(env, seed))
    c_ax.axhline(2, color=INK, lw=0.7, ls=":")
    c_ax.text(-0.15, 2.1, r"$\nu=2$", fontsize=7, va="bottom", color="#555555")
    c_ax.set_xticks(range(3), list(STAGES.values()))
    c_ax.set_xlim(-0.2, 2.2)
    c_ax.set_ylim(1.4, 60)
    c_ax.set_yticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"])
    c_ax.minorticks_off()
    c_ax.set_ylabel(r"Student-$t$ degrees of freedom $\nu$")
    title(c_ax, "(c) tail parameter over training")

    h = run_handles() + [Line2D([], [], color=INK, marker=".", ms=4, ls="none", label="data"),
                         Line2D([], [], color=INK, lw=1, ls=":", label="Gaussian"),
                         Line2D([], [], color=VIOLET, lw=1.1, label=r"$\alpha$-stable fit"),
                         Line2D([], [], color=AQUA, lw=1.1, label=r"Student-$t$ fit")]
    fig.legend(handles=h, loc="lower center", ncol=8, bbox_to_anchor=(0.53, 0.0), handlelength=2.2,
               columnspacing=1.1, handletextpad=0.5)
    fig.savefig(out / "fig_tails.pdf", dpi=300)


# ------------------------------------------------------------------ Fig. 3: scaling with m (Q2)
def fig_scaling(rows, out):
    ms = np.array(stats.MS)
    i64 = list(ms).index(M_SHAPE)
    fig = plt.figure(figsize=(FULL, 2.85))
    outer = fig.add_gridspec(1, 2, width_ratios=[1, 1.35], wspace=0.2, left=0.07, right=0.99, top=0.9, bottom=0.33)
    a = fig.add_subplot(outer[0])
    inner = outer[1].subgridspec(2, 2, hspace=0.1, wspace=0.08)
    b = np.array([[fig.add_subplot(inner[i, j]) for j in range(2)] for i in range(2)])

    controls = []  # i.i.d. samples of known laws, in the colours of the fitted laws of Fig. 2(b)
    for law, col, ls, lab in (("stable 1.5", VIOLET, (0, (4, 2)), r"i.i.d. stable, $\alpha{=}1.5$"),
                              ("stable 1.75", VIOLET, (0, (1.2, 1.2)), r"i.i.d. stable, $\alpha{=}1.75$"),
                              ("student 2.5", AQUA, (0, (4, 1.5, 1.2, 1.5)), r"i.i.d. Student-$t$, $\nu{=}2.5$")):
        controls += a.semilogx(ms, [med(rows, "alpha", source="synthetic", law=law, m=m) for m in ms], ls=ls,
                               color=col, lw=1, label=lab)
    for env, seed in runs(rows):
        a.semilogx(ms, [med(rows, "alpha", **PPO0, env=env, seed=seed, stage="max", m=m) for m in ms],
                   **run_style(env, seed))
    a.set_xticks(ms, [str(m) for m in ms])
    a.minorticks_off()
    a.set_xlabel("minibatch size $m$")
    a.set_ylabel(r"fitted $\alpha$ of $\xi_m$")
    title(a, r"(a) stable index against $m$, best return")

    for ax, (env, seed) in zip(b.ravel(), runs(rows)):
        for st in STAGES:
            sel = dict(**PPO0, env=env, seed=seed, stage=st)
            g = np.array([med(rows, "gamma", **sel, m=m) for m in ms])
            a64 = med(rows, "alpha", **sel, m=M_SHAPE)
            col = STAGE_SHADE[env][st]
            ax.loglog(ms, g / g[i64], "-o", ms=2.4, color=col, lw=1.1)
            ax.loglog(ms, (ms / M_SHAPE) ** (1 / a64 - 1), ":", color=col, lw=1.1)
        ax.loglog(ms, (ms / M_SHAPE) ** -0.5, "--", color=INK, lw=0.9)
        ax.text(0.04, 0.04, f"{env}\nseed {seed}", transform=ax.transAxes, fontsize=7, va="bottom",
                linespacing=1.15)  # lower left: empty in every run
    for i, ax in enumerate(b.ravel()):
        ax.set_ylim(0.2, 2.4)
        ax.set_xticks([16, 64, 256, 1024], ["16", "64", "256", "1024"])
        ax.set_yticks([0.25, 0.5, 1, 2], ["0.25", "0.5", "1", "2"])
        ax.minorticks_off()
        ax.tick_params(labelbottom=i >= 2, labelleft=i % 2 == 0)
    b[1, 0].set_xlabel("minibatch size $m$")
    b[1, 0].xaxis.set_label_coords(1.04, -0.32)
    b[0, 0].set_ylabel(r"scale $\hat\gamma_m/\hat\gamma_{64}$")
    b[0, 0].yaxis.set_label_coords(-0.3, -0.05)
    title(b[0, 0], r"(b) scale against $m$, three stages per run")

    lg = STAGE_SHADE["legend"]  # one legend under each panel, at the same height
    pa, pb = a.get_position(), b[1, 0].get_position().union([b[1, 0].get_position(), b[1, 1].get_position()])
    kw = dict(loc="upper center", handlelength=2.4, columnspacing=1.2, handletextpad=0.5, labelspacing=0.3)
    fig.legend(handles=run_handles() + controls, ncol=4, bbox_to_anchor=((pa.x0 + pa.x1) / 2, 0.17), **kw)
    fig.legend(handles=[Line2D([], [], color=lg[st], marker="o", ms=2.4, lw=1.1, label=f"{STAGES[st]}, measured")
                        for st in STAGES] +
               [Line2D([], [], color=GRAY, ls=":", lw=1.1, label=r"stable law, $m^{1/\hat\alpha_{64}-1}$"),
                Line2D([], [], color=INK, ls="--", lw=0.9, label=r"Gaussian rate, $m^{-1/2}$")],
               ncol=2, bbox_to_anchor=((pb.x0 + pb.x1) / 2, 0.17), **kw)
    fig.savefig(out / "fig_scaling.pdf")


# ------------------------------------------------------------------ Fig. 4: reuse of the batch (Q3)
def fig_reuse(rows, out):
    c = detail()
    _, A, w, zero = contributions(c["meas"], c["meas"] / "replay" / "clip_k10.npz")
    A, w, zero = A.ravel(), w.ravel(), zero.ravel()
    eps = 0.2
    pick = np.union1d(np.random.default_rng(0).choice(len(A), 9000, replace=False),
                      np.where((np.abs(A) > 3) | (w > 1.6) | (w < 0.5))[0])
    fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.05), gridspec_kw={"wspace": 0.30})
    a = ax[0]
    xl, yl = (A.min() * 1.05, A.max() * 1.05), (max(w.min() * 0.9, 0.1), min(w.max() * 1.1, 10))
    col0 = ENV_COLOR[DETAIL[0]]
    a.fill_between([0, xl[1]], 1 + eps, yl[1], color=col0, alpha=0.10, lw=0)
    a.fill_between([xl[0], 0], yl[0], 1 - eps, color=col0, alpha=0.10, lw=0)
    for sel, col, lab in ((~zero[pick], "#b3b3b3", "gradient kept"), (zero[pick], col0, "gradient set to 0")):
        a.scatter(A[pick[sel]], w[pick[sel]], s=1.2, color=col, lw=0, rasterized=True, label=lab)
    a.set_yscale("log")
    a.set_xlim(*xl)
    a.set_ylim(*yl)
    a.set_yticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
    a.minorticks_off()
    for yv in (1 + eps, 1 - eps):
        a.axhline(yv, color=INK, lw=0.5, ls=":")
    a.axvline(0, color=INK, lw=0.5)
    a.set_xlabel(r"normalized advantage $\tilde A_t$")
    a.set_ylabel(r"ratio $w_t$ after 10 epochs")
    a.legend(loc="upper left", markerscale=4, handletextpad=0.2)
    title(a, f"(a) one-sided clipping, {DETAIL[0]}")

    ep = [0, 1, 5, 10]
    for k, env in enumerate(ENV_COLOR):
        b = ax[1 + k]
        for branch, col, mfc in (("clip", ENV_COLOR[env], ENV_COLOR[env]), ("noclip", ENV_LIGHT[env], "white")):
            for st, ls in (("half", "-"), ("max", "--")):
                y = [med(rows, "alpha", source="ppo", env=env, stage=st, m=M_SHAPE,
                         **({"epoch": 0} if e == 0 else {"branch": branch, "epoch": e})) for e in ep]
                b.plot(ep, y, ls=ls, marker="o", ms=3, mfc=mfc, color=col, lw=1)
        b.set_xticks(ep)
        b.set_xlabel("epoch over the same batch")
        b.set_ylim(0.3, 2.05)
        title(b, f"({'bc'[k]}) {env}")
    ax[1].set_ylabel(r"fitted $\alpha$ of $\xi_{64}$")
    ax[2].sharey(ax[1])
    ax[2].tick_params(labelleft=False)
    h = [Line2D([], [], color="#555555", marker="o", ms=3, ls="none", label="clipped"),
         Line2D([], [], color="#aaaaaa", marker="o", ms=3, mfc="white", ls="none", label="no clipping"),
         Line2D([], [], color="#777777", ls="-", lw=1, label=STAGES["half"]),
         Line2D([], [], color="#777777", ls="--", lw=1, label=STAGES["max"])]
    ax[2].legend(handles=h, loc="lower right", handlelength=2.2, labelspacing=0.3)
    fig.savefig(out / "fig_reuse.pdf", dpi=300)


# ------------------------------------------------------------------ tables
def tables(rows, out):
    laws = [("gaussian", "Gaussian", r"$\alpha=2$"), ("stable 1.5", "stable", r"$\alpha=1.5$"),
            ("stable 1.75", "stable", r"$\alpha=1.75$"), ("student 2.5", r"Student-$t$", r"$\nu=2.5$"),
            ("student 3", r"Student-$t$", r"$\nu=3$")]
    lines = [f"{lab} & {par} & " + " & ".join(f"{med(rows, 'alpha', source='synthetic', law=law, m=m):.2f}"
                                             for m in (16, 64, 1024)) + r" \\" for law, lab, par in laws]
    (out / "table_calibration.tex").write_text("\n".join(lines) + "\n")

    lines = []
    for st, lab in STAGES.items():
        per_run = {k: [med(rows, k, **PPO0, env=e, seed=s, stage=st, m=m) for e, s in runs(rows)]
                   for k, m in (("alpha", M_SHAPE), ("nu", M_SHAPE))}
        a1024 = [med(rows, "alpha", **PPO0, env=e, seed=s, stage=st, m=1024) for e, s in runs(rows)]
        best = {"gauss": 0, "student": 0, "stable": 0}
        for e, s in runs(rows):
            sc = {k: med(rows, f"heldout_{k}", **PPO0, env=e, seed=s, stage=st, m=M_SHAPE) for k in best}
            best[max(sc, key=sc.get)] += 1
        a, nu = per_run["alpha"], per_run["nu"]
        lines.append(f"{lab} & {np.median(a):.2f} ({min(a):.2f}--{max(a):.2f}) & {np.median(a1024):.2f} & "
                     f"{np.median(nu):.1f} ({min(nu):.1f}--{max(nu):.1f}) & "
                     f"{best['gauss']}/{best['student']}/{best['stable']}" + r" \\")
    (out / "table_checkpoints.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rows = load()
    fig_tails(rows, out)
    fig_scaling(rows, out)
    fig_reuse(rows, out)
    tables(rows, out)
    print(f"figures and tables written to {out}")
