"""Post-hoc analysis of stored experiment results."""
from __future__ import annotations

import pickle
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sps

from .envs import make_state
from .indicators import (Scaler, additive_epsilon, hypervolume, igd_plus, nondominated_mask)
from .stats import bootstrap_ci, canon, cluster_bootstrap, compare, holm_family, tost_paired


def load(path: str):
    df = pd.read_csv(path)
    with open(path.replace(".csv", "_fronts.pkl"), "rb") as fh:
        blob = pickle.load(fh)
    return df, blob["fronts"], blob["cells"]


def instance_means(df: pd.DataFrame, value: str = "hv") -> pd.DataFrame:
    """Mean over seeds for every (env, method, instance)."""
    return df.groupby(["env", "method", "instance"], as_index=False)[value].mean()


def mean_table(df: pd.DataFrame, value: str = "hv", level: float = 0.95) -> pd.DataFrame:
    """Mean of instance means with a bootstrap interval, per environment and method."""
    rows = []
    for (env, m), g in instance_means(df, value).groupby(["env", "method"]):
        v = g[value].to_numpy()
        lo, hi = bootstrap_ci(v - v.mean(), level)
        rows.append(dict(env=env, method=m, mean=v.mean(), lo=v.mean() + lo, hi=v.mean() + hi, n=len(v)))
    return pd.DataFrame(rows)


def tests_vs(df: pd.DataFrame, ref: str = "KHEJRI", value: str = "hv",
             methods: Sequence[str] = None) -> pd.DataFrame:
    """Paired comparison of `ref` with every other method, per environment (Holm over methods)."""
    im = instance_means(df, value)
    out = []
    for env, g in im.groupby("env"):
        p = g.pivot(index="instance", columns="method", values=value)
        others = [m for m in (methods or p.columns) if m != ref]
        rows = compare(p[ref].to_numpy(), {m: p[m].to_numpy() for m in others})
        for r in rows:
            r["env"] = env
        out += rows
    out = pd.DataFrame(out)
    # one family over every environment and competitor, next to the per-environment adjustment
    return holm_family(out, "p", "p_holm_family") if len(out) else out


def relative_gain(df: pd.DataFrame, a: str, b: str, value: str = "hv") -> pd.DataFrame:
    im = instance_means(df, value)
    rows = []
    for env, g in im.groupby("env"):
        p = g.pivot(index="instance", columns="method", values=value)
        rel = 100 * (p[a] - p[b]) / p[b]
        rows.append(dict(env=env, mean_pct=rel.mean(), min_pct=rel.min(), max_pct=rel.max(),
                         wins=int((p[a] > p[b]).sum()), n=len(p)))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------
# indicator and normalisation robustness
# ----------------------------------------------------------------------------------------

def robustness(fronts: Dict, cells: List, methods: Sequence[str], refs=(1.05, 1.1, 1.2, 1.5)) -> pd.DataFrame:
    """Recompute quality indicators from stored raw fronts under other reference points and
    normalisations, and under IGD+ and the additive epsilon indicator."""
    rows = []
    for inst, spec, es in cells:
        st = make_state(inst, spec, es)
        scalers = {"random": Scaler(inst, st), "resampled": Scaler(inst, st, n_random=1024, seed=1),
                   "analytic": Scaler(inst, st, nadir="analytic")}
        keys = [k for k in fronts if k[0] == inst.name and k[1] == spec.name and k[2] in methods]
        allraw = np.vstack([fronts[k] for k in keys])
        pooled_nadir = allraw.max(axis=0)
        base = scalers["random"]
        ref_front = base(allraw)
        ref_front = ref_front[nondominated_mask(ref_front)]
        for k in keys:
            raw = fronts[k]
            rec = dict(instance=k[0], env=k[1], method=k[2], seed=k[3])
            for nm, sc in scalers.items():
                Z = sc(raw)
                for r in refs:
                    if nm != "random" and r != 1.1:
                        continue
                    rec[f"hv_{nm}_{r}"] = hypervolume(Z, r)
            span = np.maximum(pooled_nadir - base.ideal, 1e-12)
            Zp = np.maximum(0.0, (raw - base.ideal) / span)
            rec["hv_pooled_1.1"] = hypervolume(Zp, 1.1)
            Z0 = base(raw)
            rec["igd_plus"] = igd_plus(Z0, ref_front)
            rec["eps_add"] = additive_epsilon(Z0, ref_front)
            rows.append(rec)
    return pd.DataFrame(rows)


def rank_table(rob: pd.DataFrame, columns: Sequence[str], higher_better: Dict[str, bool]) -> pd.DataFrame:
    """Mean rank of every method (1 = best) for each indicator, averaged over instance means."""
    out = []
    for env, g in rob.groupby("env"):
        im = g.groupby(["instance", "method"], as_index=False)[list(columns)].mean()
        for c in columns:
            p = im.pivot(index="instance", columns="method", values=c)
            r = p.rank(axis=1, ascending=not higher_better[c])
            for m, v in r.mean().items():
                out.append(dict(env=env, indicator=c, method=m, mean_rank=v))
    return pd.DataFrame(out)


def kendall_between(rank_df: pd.DataFrame, a: str, b: str) -> float:
    taus = []
    for env, g in rank_df.groupby("env"):
        pa = g[g.indicator == a].set_index("method").mean_rank
        pb = g[g.indicator == b].set_index("method").mean_rank
        taus.append(sps.kendalltau(canon(pa), canon(pb.loc[pa.index])).statistic)
    return float(np.mean(taus))


# ----------------------------------------------------------------------------------------
# deployed schedules
# ----------------------------------------------------------------------------------------

def deployed_dominance(df: pd.DataFrame, ref: str = "KHEJRI", rule: str = "eps") -> pd.DataFrame:
    """For every competitor, the share of instances in which the reference method's deployed
    schedule (mean over seeds) has both a lower waiting time and a lower error exposure."""
    w, l = f"{rule}_wait", f"{rule}_lam"
    im = df.groupby(["env", "method", "instance"], as_index=False)[[w, l]].mean()
    rows = []
    for env, g in im.groupby("env"):
        a = g[g.method == ref].set_index("instance")
        for m, h in g.groupby("method"):
            if m == ref:
                continue
            b = h.set_index("instance").loc[a.index]
            rows.append(dict(env=env, method=m, both_better=float(((a[w] < b[w]) & (a[l] < b[l])).mean()),
                             wait_better=float((a[w] < b[w]).mean()),
                             lam_better=float((a[l] < b[l]).mean()), n=len(a)))
    return pd.DataFrame(rows)


def hv_vs_deployed(df: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation, over instances, between front hypervolume and the quality of the
    deployed schedule (negative error exposure at the epsilon rule), per environment and method
    pair. Indicates how far a better front translates into a better deployed schedule."""
    rows = []
    for env, g in df.groupby("env"):
        im = g.groupby(["instance", "method"], as_index=False).agg(hv=("hv", "mean"),
                                                                    lam=("eps_lam", "mean"),
                                                                    wait=("eps_wait", "mean"))
        for m, h in im.groupby("method"):
            if len(h) < 4:
                continue
            rows.append(dict(env=env, method=m,
                             rho_lam=sps.spearmanr(canon(h.hv), canon(-h.lam)).statistic,
                             rho_wait=sps.spearmanr(canon(h.hv), canon(-h.wait)).statistic))
        pooled = im.copy()
        pooled["hv_rank"] = pooled.groupby("instance").hv.rank()
        pooled["lam_rank"] = pooled.groupby("instance").lam.rank(ascending=False)
        rows.append(dict(env=env, method="(all methods, within-instance ranks)",
                         rho_lam=sps.spearmanr(pooled.hv_rank, pooled.lam_rank).statistic,
                         rho_wait=np.nan))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------
# additions of the revision
# ----------------------------------------------------------------------------------------

EPS_COLS = ("eps_wait", "eps_lat", "eps_lam")
AASF_COLS = ("aasf_wait", "aasf_lat", "aasf_lam")
RULES = {"eps": EPS_COLS, "aasf": AASF_COLS}


def _n_of(instance: str) -> int:
    return int(instance.split("syn")[1].split("_")[0]) if "syn" in instance else int(instance.split("_")[0][3:])


def deployed_points(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Raw objective vector (total waiting, total execution time, mean error exposure) of the
    schedule that each run deploys under the given decision rule."""
    cw, cl, cz = RULES[rule]
    n = df.instance.map(_n_of)
    return pd.DataFrame(dict(instance=df.instance, env=df.env, method=df.method, seed=df.seed,
                             w=df[cw] * n, t=df[cl], z=df[cz]))


def _front_for(fronts, inst, env, method, seed, seeds_of):
    key = (inst, env, method, seed)
    if key in fronts:
        return fronts[key]
    return fronts.get((inst, env, method, seeds_of.get((inst, env, method))))


def coverage_matrix(df: pd.DataFrame, fronts: Dict, rule: str = "eps", methods: Sequence[str] = None) -> pd.DataFrame:
    """Symmetric deployed-schedule coverage.

    Entry (A, B) is the share of runs of B, over instances and seeds, in which the front of A
    (same instance, environment and seed; the single run for deterministic methods) strictly
    dominates the schedule that B deploys. Every method, KHEJRI included, appears both as the
    owner of the front (A) and as the owner of the deployed schedule (B), and all go through the
    same rule on the same trimmed fronts. The diagonal is not defined.
    """
    pts = deployed_points(df, rule)
    methods = list(methods or sorted(df.method.unique()))
    seeds_of = {}
    for (inst, env, m), g in df.groupby(["instance", "env", "method"]):
        seeds_of[(inst, env, m)] = int(g.seed.min())
    rows = []
    for env, ge in pts.groupby("env"):
        for B in methods:
            gb = ge[ge.method == B]
            for A in methods:
                if A == B or len(gb) == 0:
                    continue
                hit = tot = 0
                for r in gb.itertuples():
                    F = _front_for(fronts, r.instance, env, A, r.seed, seeds_of)
                    if F is None:
                        continue
                    pt = np.array([r.w, r.t, r.z])
                    tot += 1
                    hit += int(np.any(np.all(F <= pt + 1e-9 * np.maximum(1.0, np.abs(pt)), axis=1) & np.any(F < pt - 1e-9 * np.maximum(1.0, np.abs(pt)), axis=1)))
                if tot:
                    rows.append(dict(rule=rule, env=env, front_of=A, deployed_by=B, covered=hit / tot, n=tot))
    return pd.DataFrame(rows)


def pooled_front(fronts: Dict) -> Dict:
    """Non-dominated union, in raw objectives, of every front stored for an (instance, environment)."""
    pool: Dict = {}
    for (inst, env, m, sd), F in fronts.items():
        cur = pool.get((inst, env))
        cur = F if cur is None else np.vstack([cur, F])
        pool[(inst, env)] = cur[nondominated_mask(cur)]
    return pool


def deployed_common(df: pd.DataFrame, fronts: Dict, eps: float = 0.25, rho: float = 1e-4) -> pd.DataFrame:
    """Deploy every run's schedule with ONE reference per instance and environment.

    The decision rules of the main analysis (epsilon rule, AASF) normalise by the range of the
    front they are given. Two methods whose fronts have a different extent therefore deploy
    different trade-offs even when their fronts are equally good, which makes deployed values
    incomparable across methods. Here the epsilon limit and the AASF normalisation come from the
    non-dominated union of all fronts of the instance and environment, the same for every method:

      epsilon : among the schedules of the run's front with waiting time <= w_lo + eps (w_hi - w_lo),
                the one with the lowest error exposure. If the front has no schedule within the limit
                the run *misses* the target and deploys its fastest schedule.
      AASF    : achievement scalarisation with equal weights on objectives normalised by the pooled
                ideal and nadir.
    """
    pool = pooled_front(fronts)
    rows = []
    for (inst, env, m, sd), F in fronts.items():
        P = pool[(inst, env)]
        lo, hi = P.min(axis=0), P.max(axis=0)
        n = _n_of(inst)
        lim = lo[0] + eps * (hi[0] - lo[0])
        ok = np.flatnonzero(F[:, 0] <= lim + 1e-12)
        miss = len(ok) == 0
        k = int(np.argmin(F[:, 0])) if miss else int(ok[np.argmin(F[ok, 2])])
        z = (F - lo) / np.maximum(hi - lo, 1e-12)
        sc = (z * 3.0).max(axis=1) + rho * (z * 3.0).sum(axis=1)
        a = int(np.argmin(sc))
        rows.append(dict(instance=inst, env=env, method=m, seed=sd, eps_wait=F[k, 0] / n, eps_lat=F[k, 1], eps_lam=F[k, 2],
                         eps_miss=bool(miss), aasf_wait=F[a, 0] / n, aasf_lat=F[a, 1], aasf_lam=F[a, 2]))
    return pd.DataFrame(rows)


def deployed_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Mean deployed waiting time per circuit, total execution time, error exposure and the share
    of feasible deployments, per environment, method and decision rule (means of instance means)."""
    rows = []
    for rule, (cw, cl, cz) in RULES.items():
        cols = [cw, cl, cz] + (["feas_eps" if rule == "eps" else "feas_aasf"] if "feas_eps" in df else [])
        im = df.groupby(["env", "method", "instance"], as_index=False)[cols].mean()
        for (env, m), g in im.groupby(["env", "method"]):
            r = dict(rule=rule, env=env, method=m, wait=g[cw].mean(), latency=g[cl].mean(), lam=g[cz].mean(), n=len(g))
            if cols[-1].startswith("feas"):
                r["feasible_share"] = float(g[cols[-1]].mean())
            r["rejection_rate"] = 1.0 - r["feasible_share"] if "feasible_share" in r else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def deployed_tests(df: pd.DataFrame, ref: str = "KHEJRI") -> pd.DataFrame:
    """Paired comparison (exact Wilcoxon on instance means, Holm within environment, rule and
    objective) of the deployed objectives of `ref` against every other method. A negative
    difference means the reference deploys a lower (better) value."""
    rows = []
    for rule, cols in RULES.items():
        for obj, c in zip(("wait", "latency", "lam"), cols):
            im = df.groupby(["env", "method", "instance"], as_index=False)[c].mean()
            for env, g in im.groupby("env"):
                p = g.pivot(index="instance", columns="method", values=c)
                others = [m for m in p.columns if m != ref]
                d = pd.DataFrame(compare(-p[ref].to_numpy(), {m: -p[m].to_numpy() for m in others}))
                d["mean_diff"] = -d["mean_diff"]                 # reference minus competitor in original units
                d["ci_lo"], d["ci_hi"] = -d["ci_hi"], -d["ci_lo"]
                d["rule"], d["objective"], d["env"] = rule, obj, env
                rows.append(d)
    return pd.concat(rows, ignore_index=True)


def hv_deployed_seedlevel(df: pd.DataFrame, rule: str = "eps") -> pd.DataFrame:
    """Within-instance Spearman correlation, over seeds, between the hypervolume of a run and the
    error exposure (and waiting time) it deploys, with the sign chosen so that a positive value
    means a better front gave a better deployed schedule. Instance correlations are combined by
    Fisher's z. Pools the 100 runs of a method and environment instead of the 10 instance means
    that the earlier table used."""
    cw, _, cz = RULES[rule]
    rows = []
    for (env, m), g in df.groupby(["env", "method"]):
        zs = {"lam": [], "wait": []}
        for inst, h in g.groupby("instance"):
            if len(h) < 5 or h.hv.nunique() < 3:
                continue
            for k, c in (("lam", cz), ("wait", cw)):
                if h[c].nunique() < 3:
                    continue
                r = sps.spearmanr(canon(h.hv), canon(-h[c])).statistic
                if np.isfinite(r):
                    zs[k].append(np.arctanh(np.clip(r, -0.999, 0.999)))
        rows.append(dict(env=env, method=m, rule=rule,
                         rho_lam=float(np.tanh(np.mean(zs["lam"]))) if zs["lam"] else np.nan,
                         rho_wait=float(np.tanh(np.mean(zs["wait"]))) if zs["wait"] else np.nan,
                         instances_used=len(zs["lam"])))
    return pd.DataFrame(rows)


def hv_gap_table(df: pd.DataFrame, fronts: Dict, cells: List) -> pd.DataFrame:
    """Relative shortfall of every run to the hypervolume of the pooled best-known front of its
    instance and environment: 100 * (HV_pool - HV_run) / HV_pool. At the scale of the raw
    hypervolume the strongest methods differ in the fourth decimal; this expresses the same gap
    as a share of what is attainable."""
    rows = []
    for inst, spec, es in cells:
        st = make_state(inst, spec, es)
        sc = Scaler(inst, st)
        keys = [k for k in fronts if k[0] == inst.name and k[1] == spec.name]
        P = sc(np.vstack([fronts[k] for k in keys]))
        P = P[nondominated_mask(P)]
        hv_pool = hypervolume(P)
        for k in keys:
            h = hypervolume(sc(fronts[k]))
            rows.append(dict(instance=k[0], env=k[1], method=k[2], seed=k[3], hv=h, hv_pool=hv_pool,
                             gap_pct=100 * (hv_pool - h) / hv_pool))
    return pd.DataFrame(rows)


def equivalence_table(df: pd.DataFrame, ref: str, others: Sequence[str], value: str = "hv",
                      margins=(0.0005, 0.001, 0.002), reps: int = 5000) -> pd.DataFrame:
    """Is `ref` practically equivalent to each of `others`?

    For every environment: mean paired difference over instances (ref minus other), its
    instance-level bootstrap interval, a hierarchical (instance, then seed) bootstrap interval,
    and TOST p-values for the equivalence margins. Equivalence at margin d is declared when the
    TOST p-value is below 0.05 (the 90% interval lies inside +-d).
    """
    rows = []
    for env, g in df.groupby("env"):
        piv_i = g.groupby(["instance", "method"]).hv.mean().unstack() if value == "hv" else \
            g.groupby(["instance", "method"])[value].mean().unstack()
        for o in others:
            if o not in piv_i or ref not in piv_i:
                continue
            a, b = piv_i[ref].to_numpy(), piv_i[o].to_numpy()
            d = a - b
            lo, hi = bootstrap_ci(d)
            r = dict(env=env, ref=ref, other=o, n_instances=len(d), mean_diff=float(d.mean()), ci_lo=lo, ci_hi=hi,
                     sd_diff=float(d.std(ddof=1)), rel_pct=float(100 * d.mean() / b.mean()))
            ga = g[g.method == ref].pivot(index="instance", columns="seed", values=value)
            gb = g[g.method == o].pivot(index="instance", columns="seed", values=value)
            if ga.shape[1] > 1 and gb.shape[1] > 1:
                cols = sorted(set(ga.columns) & set(gb.columns))
                D = (ga[cols] - gb[cols]).to_numpy()
                r["hboot_lo"], r["hboot_hi"] = cluster_bootstrap(D, reps=reps)
            for mg in margins:
                r[f"tost_{mg:g}"] = tost_paired(a, b, mg)
            rows.append(r)
    return pd.DataFrame(rows)


def runtime_table(df: pd.DataFrame, ref: str = "KHEJRI") -> pd.DataFrame:
    """Mean seconds per run and the ratio to the reference method, per environment (mean of
    instance means, so heavy instances do not dominate)."""
    im = df.groupby(["env", "method", "instance"], as_index=False).seconds.mean()
    out = im.groupby(["env", "method"], as_index=False).seconds.agg(["mean", "std"]).reset_index()
    base = out[out.method == ref].set_index("env")["mean"]
    out["ratio_to_ref"] = out.apply(lambda r: r["mean"] / base.get(r.env, np.nan), axis=1)
    return out


def design_audit(frames: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Unit of analysis and sample sizes of every experiment file, so that each test can be tied
    to the number of independent units behind it."""
    rows = []
    for name, d in frames.items():
        stoch = d[~d.method.isin(["EFT", "Heuristic portfolio"])] if "method" in d else d
        rows.append(dict(experiment=name, rows=len(d),
                         instances=d.instance.nunique() if "instance" in d else np.nan,
                         seeds_per_instance=int(stoch.groupby(["instance", "env", "method"]).seed.nunique().median())
                         if {"seed", "env", "method"} <= set(d.columns) and len(stoch) else np.nan,
                         environments=d.env.nunique() if "env" in d else np.nan,
                         methods=d.method.nunique() if "method" in d else np.nan,
                         test_unit="instance mean (mean over seeds)"))
    return pd.DataFrame(rows)
