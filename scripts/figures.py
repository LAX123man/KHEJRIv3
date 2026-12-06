"""Every figure drawn from the result files.

    python -m khejri figures [--results results] [--confirm results_confirm] [--out results/analysis]

Written to --out (a figure whose input file is missing is skipped):
  fig_hv_boxplots_synthetic.pdf  distribution over instances of the mean hypervolume of every method (main.csv)
  fig_components_synthetic.pdf   hypervolume effect of seeds and of root-zone pruning (analysis/ablation_effects.csv)
  fig_eta.pdf                    hypervolume against the soft weight eta (eta.csv)
  fig_convergence.pdf            hypervolume against evaluations and seconds (convergence.csv)
  fig_surrogate.pdf              error-exposure surrogate against noisy simulation (surrogate_validation.csv)
  fig_fleets.pdf                 root-zone sizes and hypervolume on fleets of 6 to 24 devices (fleets.csv)

The architecture diagram is in the README.
The QAISim panels of the first submission's figures need the QAISim episodes and are not drawn here.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "font.family": "sans-serif",
                     "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"]})

COL = {"KHEJRI": "#1b3a6b", "KHEJRI w/o RZ": "#7a8aa8", "NSGA-II": "#c0722c",
       "QCOEM-like": "#a33b3b", "QCOEM-like + RZ": "#3e8a5a", "NSGA-II matched": "#6b4c9a"}


def fig_eta(res, out):
    d = pd.read_csv(f"{res}/eta.csv")
    k = d[d.method == "KHEJRI"]
    im = k.groupby(["stress", "load", "env", "eta", "instance"], as_index=False).hv.mean()
    # relative to eta = 1 (no pruning) so that panels share a scale
    base = im[im.eta == 1.0].set_index(["stress", "load", "env", "instance"]).hv
    im["rel"] = 100 * (im.hv - im.set_index(["stress", "load", "env", "instance"]).index.map(base)) / im.set_index(["stress", "load", "env", "instance"]).index.map(base)
    panels = [("base", 1.0, "E2"), ("base", 1.0, "E3"), ("base", 1.0, "E4"), ("base", 4.0, "E2"),
              ("base", 4.0, "E3"), ("base", 4.0, "E4"), ("stress", 4.0, "E3-heavy"), ("stress", 4.0, "E4-strong")]
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.3), sharex=True)
    for ax, (st, ld, env) in zip(axes.ravel(), panels):
        g = im[(im.stress == st) & (im.load == ld) & (im.env == env)]
        m = g.groupby("eta").rel.agg(["mean", "std", "count"])
        ax.errorbar(range(len(m)), m["mean"], yerr=1.96 * m["std"] / np.sqrt(m["count"]), color=COL["KHEJRI"],
                    marker="o", ms=3, lw=1, capsize=2)
        ax.axhline(0, color="#999", lw=0.6)
        ax.set_xticks(range(len(m)))
        ax.set_xticklabels([f"{e:g}" for e in m.index], rotation=45)
        ax.set_title(f"{env}, load x{ld:g}", fontsize=7.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("HV gain over\n$\\eta=1$ (%)")
    for ax in axes[1]:
        ax.set_xlabel("$\\eta$")
    fig.tight_layout()
    fig.savefig(f"{out}/fig_eta.pdf")
    plt.close(fig)


def fig_convergence(res, out):
    d = pd.read_csv(f"{res}/convergence.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.2))
    for r, env in enumerate(("E1", "E2")):
        for c, xcol in enumerate(("evals", "wall")):
            ax = axes[r, c]
            for m, g in d[d.env == env].groupby("method"):
                piv = g.groupby([xcol if xcol == "evals" else "evals", "instance", "seed"]).hv.mean()
                piv = g.groupby("evals").hv.mean()
                x = g.groupby("evals")[xcol].mean()
                ax.plot(x.values, piv.values, label=m, color=COL.get(m), lw=1.1)
            ax.set_xscale("log")
            ax.set_xlabel("evaluations" if xcol == "evals" else "wall-clock time (s)")
            ax.set_ylabel(f"{env} hypervolume")
            if xcol == "evals":
                ax.axvline(1040, color="#999", lw=0.6, ls=":")
    axes[0, 0].legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(f"{out}/fig_convergence.pdf")
    plt.close(fig)


def fig_surrogate(res, out):
    d = pd.read_csv(f"{res}/surrogate_validation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, col, ttl in zip(axes, ("surrogate", "esp"), ("EPLG surrogate", "calibration-data estimate")):
        for dev, g in d.groupby("device"):
            ax.scatter(g[col], g.measured, s=10, label=dev.replace("ibm_", ""), alpha=0.8)
        ax.plot([0, 1], [0, 1], color="#999", lw=0.6)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(f"predicted success probability ({ttl})")
        ax.set_ylabel("measured, noisy simulation")
    axes[0].legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(f"{out}/fig_surrogate.pdf")
    plt.close(fig)


def boxplots(res, out):
    d = pd.read_csv(f"{res}/main.csv")
    im = d.groupby(["method", "env", "instance"], as_index=False).hv.mean()
    envs = sorted(im.env.unique())
    order = im.groupby("method").hv.mean().sort_values(ascending=False).index.tolist()
    fig, axes = plt.subplots(1, len(envs), figsize=(7.2, 4.4), sharey=True)
    for ax, e in zip(np.atleast_1d(axes), envs):
        g = im[im.env == e]
        ax.boxplot([g[g.method == m].hv.values for m in order], whis=(0, 100), widths=0.6,
                   medianprops=dict(color="#c0722c"))
        ax.set_xticks(range(1, len(order) + 1))
        ax.set_xticklabels(order, rotation=70, ha="right", fontsize=6)
        ax.set_title(f"Synthetic, {e}", fontsize=7.5)
    np.atleast_1d(axes)[0].set_ylabel("hypervolume")
    fig.tight_layout()
    fig.savefig(f"{out}/fig_hv_boxplots_synthetic.pdf")
    plt.close(fig)


def components(res, out):
    d = pd.read_csv(f"{res}/analysis/ablation_effects.csv")
    d = d[d.engine == "KHEJRI"].set_index("env")
    cols = [("seed_effect_without_rz", "seeds, no RZ"), ("seed_effect_with_rz", "seeds, with RZ"),
            ("rz_effect_without_seeds", "RZ, no seeds"), ("rz_effect_with_seeds", "RZ, with seeds")]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    w = 0.2
    for k, (c, lab) in enumerate(cols):
        ax.bar(np.arange(len(d)) + (k - 1.5) * w, d[c].values, w, label=lab)
    ax.set_xticks(range(len(d)))
    ax.set_xticklabels(d.index)
    ax.set_ylabel("$\\Delta$ hypervolume")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{out}/fig_components_synthetic.pdf")
    plt.close(fig)

def fig_fleets(res, out):
    """Left: share of circuits by root-zone size for every fleet. Right: mean hypervolume against fleet size."""
    rz = pd.read_csv(f"{res}/fleets_rootzones.csv")
    d = pd.read_csv(f"{res}/fleets.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    g = rz.groupby("fleet", sort=False)[["mean_root_zone", "removed_pct", "distinct_root_zones"]].mean()
    x = np.arange(len(g))
    ax[0].bar(x, g.mean_root_zone, color="#1b3a6b")
    for i, (z, r) in enumerate(zip(g.distinct_root_zones, g.removed_pct)):
        ax[0].text(i, g.mean_root_zone.iloc[i] + 0.05, f"{z:.0f} zones\n{r:.0f}% cut", ha="center", fontsize=5)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(g.index, rotation=60, ha="right", fontsize=6)
    ax[0].set_ylabel("mean root-zone size (QNodes)")
    im = d[d.env == "E2"].groupby(["fleet", "method"], sort=False).hv.mean().unstack("method")
    for m in [c for c in COL if c in im] + (["KHEJRI-PBC"] if "KHEJRI-PBC" in im else []):
        ax[1].plot(np.arange(len(im)), im[m], marker="o", ms=3, lw=1, label=m, color=COL.get(m, "#222222"))
    ax[1].set_xticks(np.arange(len(im)))
    ax[1].set_xticklabels(im.index, rotation=60, ha="right", fontsize=6)
    ax[1].set_ylabel("hypervolume, E2")
    ax[1].legend(fontsize=5.5, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{out}/fig_fleets.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Draw every figure from the result files.")
    ap.add_argument("--results", default="results")
    ap.add_argument("--confirm", default="results_confirm")
    ap.add_argument("--out", default="results/analysis")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    plan = [("main.csv", boxplots), ("analysis/ablation_effects.csv", components), ("eta.csv", fig_eta),
            ("convergence.csv", fig_convergence), ("surrogate_validation.csv", fig_surrogate)]
    for name, f in plan:
        if os.path.exists(f"{a.results}/{name}"):
            f(a.results, a.out)
            print("drew", f.__name__, flush=True)
    if os.path.exists(f"{a.results}/fleets_rootzones.csv"):
        fig_fleets(a.results, a.out)
        print("drew fig_fleets", flush=True)


if __name__ == "__main__":
    main()
