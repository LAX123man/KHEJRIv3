"""Comparison tables for a chosen set of algorithms and the rule that decides the default variant.

Every number is a paired statistic over instances: the runs of an instance (seeds) are averaged first,
then each method is compared with the reference on the same instances (exact two-sided Wilcoxon
signed-rank test, Holm adjustment over the compared methods within an environment). A positive
`d_hv_pct` means a larger hypervolume than the reference; a negative `wait_pct`, `lat_pct` or `lam_pct`
means a lower value of the deployed schedule (epsilon rule) than the reference.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from .stats import holm, wilcoxon_exact

ENV_ORDER = ["E1", "E2", "E3", "E3o", "E4"]
DEPLOYED = (("wait", "eps_wait"), ("lat", "eps_lat"), ("lam", "eps_lam"))
KEY = ["instance", "env", "method", "seed"]


def merge_runs(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Stack result tables; a run that appears twice (same instance, environment, method, seed) is kept once."""
    df = pd.concat(list(frames), ignore_index=True)
    return df.drop_duplicates(KEY, keep="first").reset_index(drop=True)


def stars(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def _instance_means(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    return df.groupby(["env", "method", "instance"], as_index=False)[list(cols)].mean()


MARGIN = 0.1       # practical margin in percent of hypervolume (the equivalence margin of the protocol, 0.001)


def comparison(df: pd.DataFrame, reference: str = "KHEJRI", methods: Optional[Sequence[str]] = None,
               envs: Optional[Sequence[str]] = None, margin: float = MARGIN) -> pd.DataFrame:
    """One row per (environment, method) against `reference`, on the instances both were run on.

    `verdict` is "better" or "worse" when the Holm-adjusted p-value is below 0.05 and the mean difference
    exceeds `margin` percent, "same" when the difference is significant but within the margin, and
    "no difference" otherwise.
    """
    if reference not in set(df.method):
        raise ValueError(f"reference {reference!r} has no runs in the table")
    methods = [m for m in (methods or list(dict.fromkeys(df.method))) if m != reference and m in set(df.method)]
    envs = [e for e in (envs or ENV_ORDER) if e in set(df.env)]
    cols = ["hv", "seconds"] + [c for _, c in DEPLOYED if c in df]
    im = _instance_means(df, cols)
    rows = []
    for env in envs:
        g = im[im.env == env]
        piv = {c: g.pivot(index="instance", columns="method", values=c) for c in cols}
        ref = {c: piv[c][reference] for c in cols}
        env_rows = []
        for m in methods:
            if m not in piv["hv"]:
                continue
            ok = piv["hv"][m].notna() & ref["hv"].notna()
            if ok.sum() < 2:
                continue
            a, b = piv["hv"].loc[ok, m], ref["hv"][ok]
            rel = 100 * (a - b) / b
            r = dict(env=env, method=m, n=int(ok.sum()), hv=a.mean(), hv_ref=b.mean(), d_hv_pct=rel.mean(),
                     d_hv_min=rel.min(), d_hv_max=rel.max(), wins=int((a > b).sum()), losses=int((a < b).sum()),
                     p=wilcoxon_exact(a.to_numpy(), b.to_numpy()),
                     seconds=piv["seconds"].loc[ok, m].mean(), seconds_ratio=piv["seconds"].loc[ok, m].mean() / ref["seconds"][ok].mean())
            for name, c in DEPLOYED:
                if c in piv:
                    x, y = piv[c].loc[ok, m], ref[c][ok]
                    r[f"{name}_pct"] = (100 * (x - y) / y.replace(0, np.nan)).mean()
                    r[f"{name}_p"] = wilcoxon_exact(x.to_numpy(), y.to_numpy())
            env_rows.append(r)
        if env_rows:
            for key in ["p"] + [f"{n}_p" for n, c in DEPLOYED if c in df]:
                adj = holm([r[key] for r in env_rows])
                for r, v in zip(env_rows, adj):
                    r[key + "_holm"] = v
            rows += env_rows
    out = pd.DataFrame(rows)
    if len(out):
        sig = out.p_holm < 0.05
        out["verdict"] = np.where(sig & (out.d_hv_pct > margin), "better",
                          np.where(sig & (out.d_hv_pct < -margin), "worse",
                          np.where(sig, "same (within margin)", "no difference")))
    return out


def hv_matrix(long: pd.DataFrame, value: str = "d_hv_pct", p: str = "p_holm", digits: int = 2) -> pd.DataFrame:
    """Methods x environments, each cell the value with stars for the Holm-adjusted p-value."""
    envs = [e for e in ENV_ORDER if e in set(long.env)]
    rows = []
    for m in dict.fromkeys(long.method):
        r = {"method": m}
        for e in envs:
            s = long[(long.env == e) & (long.method == m)]
            r[e] = "" if s.empty else f"{s[value].iloc[0]:+.{digits}f}{stars(s[p].iloc[0])}"
        rows.append(r)
    return pd.DataFrame(rows)


def summary(long: pd.DataFrame) -> pd.DataFrame:
    """One row per method over all environments."""
    rows = []
    for m, g in long.groupby("method", sort=False):
        non_serial = g[g.env != "E1"]
        rows.append(dict(
            method=m, envs=len(g), mean_d_hv_pct=g.d_hv_pct.mean(),
            better=int(((g.p_holm < 0.05) & (g.d_hv_pct > 0)).sum()),
            worse=int(((g.p_holm < 0.05) & (g.d_hv_pct < 0)).sum()),
            wins=int(g.wins.sum()), losses=int(g.losses.sum()), runs=int(g.n.sum()),
            mean_wait_pct=g.wait_pct.mean() if "wait_pct" in g else np.nan,
            mean_lat_pct=g.lat_pct.mean() if "lat_pct" in g else np.nan,
            mean_lam_pct=g.lam_pct.mean() if "lam_pct" in g else np.nan,
            seconds_ratio=g.seconds_ratio.mean(),
            non_serial_d_hv_pct=non_serial.d_hv_pct.mean() if len(non_serial) else np.nan))
    return pd.DataFrame(rows)


def rank_table(df: pd.DataFrame, methods: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Mean rank of each method by hypervolume (1 = best) over the instances of each environment."""
    methods = list(methods or dict.fromkeys(df.method))
    im = _instance_means(df[df.method.isin(methods)], ["hv"])
    rows = []
    for env, g in im.groupby("env"):
        p = g.pivot(index="instance", columns="method", values="hv").dropna()
        rk = p.rank(axis=1, ascending=False).mean()
        for m, v in rk.items():
            rows.append(dict(env=env, method=m, mean_rank=v, instances=len(p)))
    out = pd.DataFrame(rows)
    return out.pivot(index="method", columns="env", values="mean_rank").reindex(methods).reset_index() if len(out) else out


def promotion(long: pd.DataFrame, reference: str = "KHEJRI", alpha: float = 0.05, margin: float = MARGIN,
              tie: float = 0.05, eligible: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Rule for adopting a variant as the default configuration in place of `reference`
    (the rule is also stated in the README).

    P1  hypervolume larger by more than `margin` percent with Holm-adjusted p < alpha in at least
        three of E2, E3, E3o, E4;
    P2  in E1 not smaller by more than `margin` percent with p < alpha;
    P3  the deployed waiting time (epsilon rule) is not significantly higher in any environment.
    A variant that meets all three qualifies. The default is the qualifying variant with the largest mean
    hypervolume difference; variants within `tie` percentage points of it are tied, and the first of the
    tied variants in the order of the table (simplest first) is chosen. Only variants of KHEJRI itself
    (`eligible`; default: every method in the table) can become the default; controls and baselines are
    shown with the same criteria for comparison.
    """
    rows = []
    for m, g in long.groupby("method", sort=False):
        ns = g[g.env.isin(["E2", "E3", "E3o", "E4"])]
        p1 = int(((ns.p_holm < alpha) & (ns.d_hv_pct > margin)).sum())
        e1 = g[g.env == "E1"]
        p2 = bool(e1.empty or not ((e1.p_holm < alpha) & (e1.d_hv_pct < -margin)).any())
        p3 = bool("wait_p_holm" not in g or not ((g.wait_p_holm < alpha) & (g.wait_pct > 0)).any())
        rows.append(dict(method=m, envs_better=p1, P1=p1 >= 3, P2=p2, P3=p3, qualifies=bool(p1 >= 3 and p2 and p3),
                         mean_d_hv_pct=g.d_hv_pct.mean()))
    out = pd.DataFrame(rows)
    if len(out):
        out["eligible"] = out.method.isin(eligible) if eligible is not None else True
        out["default"] = False
        q = out[out.qualifies & out.eligible]
        if len(q):
            best = q[q.mean_d_hv_pct >= q.mean_d_hv_pct.max() - tie]
            out.loc[best.index[0], "default"] = True
    return out


# ----------------------------------------------------------------------------------------
# writers
# ----------------------------------------------------------------------------------------

def write_tables(df: pd.DataFrame, out: str, reference: str = "KHEJRI", methods: Optional[Sequence[str]] = None,
                 envs: Optional[Sequence[str]] = None,
                 eligible: Optional[Sequence[str]] = None, margin: float = MARGIN) -> Dict[str, pd.DataFrame]:
    """Write the long table, the matrices, the summary, the mean ranks and the promotion rule to `out` as CSV files
    and return them; tabs["note"] describes the tests."""
    import os
    os.makedirs(out, exist_ok=True)
    long = comparison(df, reference, methods, envs, margin)
    if long.empty:
        raise ValueError("no method has at least two instances in common with the reference")
    present = [m for m in dict.fromkeys(long.method)]
    n_inst = int(long.n.max())
    tabs = dict(long=long, hv=hv_matrix(long), wait=hv_matrix(long, "wait_pct", "wait_p_holm", 1) if "wait_pct" in long else None,
                lat=hv_matrix(long, "lat_pct", "lat_p_holm", 1) if "lat_pct" in long else None,
                lam=hv_matrix(long, "lam_pct", "lam_p_holm", 1) if "lam_pct" in long else None,
                summary=summary(long), promotion=promotion(long, reference, margin=margin, eligible=eligible),
                rank=rank_table(df, [reference] + present))
    long.to_csv(f"{out}/variants_long.csv", index=False)
    for k in ("hv", "wait", "lat", "lam", "summary", "promotion", "rank"):
        if tabs[k] is not None:
            tabs[k].to_csv(f"{out}/variants_{k}.csv", index=False)
    note = (f"Reference: {reference}. {n_inst} instances at most per cell; exact Wilcoxon on instance means, "
            f"Holm over the compared methods within an environment; * p<0.05, ** p<0.01, *** p<0.001; "
            f"practical margin {margin:g}% of hypervolume.")
    tabs["note"] = note
    return tabs
