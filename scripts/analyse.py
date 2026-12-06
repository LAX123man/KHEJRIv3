"""Every analysis of the paper: tests, effect sizes and summary tables, written as CSV and JSON files.

    python -m khejri analyse [--results results] [--confirm results_confirm] [--parts first,sensitivity,audit,confirm,supplementary]

Parts (all by default; a part whose input files are missing is skipped):

  first          main comparison, calibration against the first submission, deployed schedules,
                 indicator robustness, transpilation and surrogate tables       -> <results>/analysis
  sensitivity    exactness, fleets of 6 to 24 devices, more instances, budget, eta, online, complexity, published QCOEM size,
                 library, ranks, root-zone variety, coverage                    -> <results>/analysis
  audit          design audit, seed pairing, equivalence, deployed matrices, ablation, scalability,
                 depth regimes                                                  -> <results>/analysis
  confirm        primary and secondary tests of the beam engine (protocol in the README)
                                                                                -> <confirm>/analysis
  supplementary  sizes, fleets, budget, library, online and competitors against the beam engine
                                                                                -> <confirm>/analysis
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from khejri import analysis as an
from khejri.stats import compare, holm, seed_pairing_report


def write_table(out, name, columns, rows):
    """One summary table of the analysis as a CSV file with a single header row."""
    pd.DataFrame(rows, columns=columns).to_csv(os.path.join(out, name), index=False)


def exists(res, name):
    return os.path.exists(os.path.join(res, name))


# ---------------------------------------------------------------- part 1: first analysis
ENVS = ["E1", "E2", "E3", "E4", "E3o"]
ORDER = ["KHEJRI", "KHEJRI w/o RZ", "KHEJRI placebo RZ", "KHEJRI w/o seeds", "NSGA-II matched",
         "NSGA-II matched + restarts", "NSGA-II seeded", "QCOEM-like + RZ", "QCOEM-like", "NSGA-II", "Heuristic portfolio",
         "Random search", "EFT"]
COMPETITORS = ["QCOEM-like", "QCOEM-like + RZ", "NSGA-II", "Random search", "Heuristic portfolio", "EFT",
               "NSGA-II matched", "NSGA-II matched + restarts", "NSGA-II seeded", "KHEJRI w/o RZ", "KHEJRI placebo RZ",
               "KHEJRI w/o seeds"]


def main_tables(res, out, N):
    df, fronts, cells = an.load(f"{res}/main.csv")
    present = set(df.method.unique())
    global COMPETITORS
    COMPETITORS = [c for c in COMPETITORS if c in present]
    mt = an.mean_table(df)
    mt.to_csv(f"{out}/main_means.csv", index=False)

    tests = an.tests_vs(df, "KHEJRI")
    tests.to_csv(f"{out}/main_tests.csv", index=False)
    gains = {}
    for c in COMPETITORS:
        g = an.relative_gain(df, "KHEJRI", c)
        gains[c] = g
    # compact effect table: per competitor, range over the environments
    rows = []
    for c in COMPETITORS:
        t = tests[tests.versus == c]
        g = gains[c]
        rows.append([c, g.mean_pct.min(), g.mean_pct.max(), t.mean_diff.min(), t.mean_diff.max(), t.dz.min(), t.dz.max(),
                     t.a12.min(), int(t.wins.min()), int(t.n.iloc[0]), t.p_holm.max()])
    write_table(out, "effect_summary.csv", ["competitor", "gain_pct_min", "gain_pct_max", "mean_diff_min", "mean_diff_max",
                                             "dz_min", "dz_max", "a12_min", "wins_min", "n", "p_holm_max"], rows)
    for c in COMPETITORS:
        for _, r in gains[c].iterrows():
            N[f"g{c}{r.env}"] = r.mean_pct
    return df, fronts, cells, tests, gains


ORIGINAL = {  # synthetic 100-circuit columns of the main table of the first submission (3 seeds)
    "KHEJRI": [1.1708, 1.3000, 1.2965, 1.2022],
    "QCOEM-like": [1.0095, 1.0817, 1.0715, 1.0096],
    "QCOEM-like + RZ": [1.1230, 1.2174, 1.2088, 1.1244],
    "NSGA-II": [1.0457, 1.1108, 1.0963, 1.0295],
    "Heuristic portfolio": [1.1645, 1.2354, 1.2300, 1.1444],
    "Random search": [0.7102, 0.8375, 0.8353, 0.8026],
    "EFT": [0.5250, 0.6271, 0.6255, 0.6075],
}


def calibration(df, out, N):
    mt = an.mean_table(df).pivot(index="method", columns="env", values="mean")
    rows = []
    devs = []
    for m, vals in ORIGINAL.items():
        for e, o in zip(["E1", "E2", "E3", "E4"], vals):
            v = mt.loc[m, e]
            d = 100 * (v - o) / o
            devs.append(abs(d))
            rows.append([m, e, o, v, d])
    write_table(out, "calibration.csv", ["method", "env", "original", "reference_implementation", "difference_pct"], rows)
    N["calibMaxPct"] = max(devs)
    core = [abs(100 * (mt.loc[m, e] - o) / o) for m in ("KHEJRI", "QCOEM-like", "QCOEM-like + RZ", "Heuristic portfolio")
            for e, o in zip(["E1", "E2", "E3", "E4"], ORIGINAL[m])]
    N["calibCoreMaxPct"] = max(core)


def robustness_tables(fronts, cells, out, N):
    methods = ["KHEJRI", "NSGA-II matched", "NSGA-II matched + restarts", "QCOEM-like", "QCOEM-like + RZ", "NSGA-II",
               "Heuristic portfolio", "KHEJRI w/o RZ", "Random search"]
    rob = an.robustness(fronts, cells, methods)
    rob.to_csv(f"{out}/robustness_runs.csv", index=False)
    cols = ["hv_random_1.05", "hv_random_1.1", "hv_random_1.2", "hv_random_1.5", "hv_resampled_1.1",
            "hv_analytic_1.1", "hv_pooled_1.1", "igd_plus", "eps_add"]
    better = {c: c.startswith("hv") for c in cols}
    rk = an.rank_table(rob, cols, better)
    rk.to_csv(f"{out}/robustness_ranks.csv", index=False)
    return rob, rk


def transpile_tables(res, out, N, workers=0):
    """Depth model against measured depths, the 27-qubit QNode question, scheduling on measured depths."""
    from scipy import stats as sps
    from khejri import parallel as par
    from khejri.envs import STANDARD
    from khejri.instances import library_instance
    from khejri.pruning import root_zones
    from khejri.fleet import ibm_fleet
    d = pd.read_csv(f"{res}/transpile_depths.csv")
    d["route"] = d.depth / d.native_depth
    d["ratio"] = d.depth / d.model_depth
    rows = []
    for dev, g in d.groupby("device"):
        rho = sps.spearmanr(g.depth, g.model_depth).statistic
        rows.append([dev, len(g), g.route.median(), g.ratio.median(), g.ratio.quantile(.25), g.ratio.quantile(.75), rho])
    taus = []
    for (f, q), g in d.groupby(["family", "qubits"]):
        if len(g) >= 3:
            taus.append(sps.kendalltau(g.depth, g.model_depth).statistic)
    N["depthTauMean"] = float(np.nanmean(taus))
    N["routeMedian"] = float(d.route.median())
    N["ratioMedian"] = float(d.ratio.median())
    write_table(out, "depth_model.csv", ["device", "circuits", "routing_factor_median", "measured_over_model_median",
                                         "measured_over_model_q25", "measured_over_model_q75", "spearman_rho"], rows)
    # the 27-qubit QNode: untranspiled depth versus transpiled depth, share of circuits for which it is in the root zone
    fleet = ibm_fleet()
    kol = fleet.names.index("ibm_kolkata")
    out_rows = []
    for label, untr in (("transpiled depth on every QNode", ()), ("untranspiled depth on ibm_kolkata", ("ibm_kolkata",))):
        shares, removed, fast = [], [], []
        for k in range(20):
            inst = library_instance(d, k, 100, fleet, untranspiled=untr)
            R = root_zones(inst)
            fk = inst.F[:, kol]
            shares.append(R[fk, kol].mean() if fk.any() else np.nan)
            removed.append(100 * (1 - R.sum() / inst.F.sum()))
            fast.append((np.where(inst.F, inst.T, np.inf).argmin(axis=1) == kol)[fk].mean())
        out_rows.append([label, 100 * np.nanmean(shares), 100 * np.nanmean(fast), np.mean(removed)])
        N["kolRZ" + ("U" if untr else "T")] = 100 * np.nanmean(shares)
        N["kolFast" + ("U" if untr else "T")] = 100 * np.nanmean(fast)
        N["prunedPairs" + ("U" if untr else "T")] = np.mean(removed)
    write_table(out, "kolkata_root_zone.csv", ["depth_used_for_ibm_kolkata", "in_root_zone_pct", "fastest_pct", "pairs_removed_pct"],
                out_rows)
    # scheduling on measured depths
    frames = []
    for tag, untr in (("transpiled", ()), ("kolkata untranspiled", ("ibm_kolkata",))):
        insts = [library_instance(d, 50 + k, 100, fleet, untranspiled=untr) for k in range(10)]
        df, _, _ = par.run_grid("lib", insts, [STANDARD["E1"], STANDARD["E2"]],
                               ["KHEJRI", "KHEJRI w/o RZ", "NSGA-II matched", "QCOEM-like", "QCOEM-like + RZ", "NSGA-II", "Heuristic portfolio"],
                               [0, 1, 2], workers=workers, extra=dict(depth=tag), env_seed_of=lambda k: 50 + k)
        frames.append(df)
    lib = pd.concat(frames)
    lib.to_csv(f"{out}/library_runs.csv", index=False)
    im = lib.groupby(["depth", "env", "method", "instance"], as_index=False).hv.mean()
    # long format, one header row (the earlier wide file had a three-level header that spreadsheets and
    # pandas read as junk); one row per depth regime, environment and method
    tab = im.groupby(["depth", "env", "method"]).hv.agg(hv_mean="mean", hv_sd="std", n_instances="size").reset_index()
    tab.to_csv(f"{out}/library_means.csv", index=False)
    return d, lib


def deployed_tables(df, out, N):
    """Relation between front quality and the schedules deployed by the two decision rules."""
    sel = [m for m in ["KHEJRI", "NSGA-II matched", "QCOEM-like + RZ", "QCOEM-like", "NSGA-II", "Heuristic portfolio", "EFT"]
           if m in set(df.method)]
    im = df.groupby(["env", "method", "instance"], as_index=False)[["hv", "eps_wait", "eps_lam", "aasf_wait", "aasf_lam"]].mean()
    rows = []
    for env in ("E2", "E4"):
        g = im[im.env == env].groupby("method")[["hv", "eps_wait", "eps_lam", "aasf_wait", "aasf_lam"]].mean()
        for m in sel:
            r = g.loc[m]
            rows.append([env, m, r.hv, r.aasf_wait, r.aasf_lam, r.eps_wait, r.eps_lam])
    write_table(out, "deployed_table.csv", ["env", "method", "hv", "aasf_wait", "aasf_lam", "eps_wait", "eps_lam"], rows)
    dd = pd.concat([an.deployed_dominance(df, "KHEJRI", r).assign(rule=r) for r in ("eps", "aasf")])
    dd.to_csv(f"{out}/deployed_dominance.csv", index=False)
    hv = an.hv_vs_deployed(df)
    hv.to_csv(f"{out}/hv_vs_deployed.csv", index=False)
    for rule in ("eps", "aasf"):
        for c in ("QCOEM-like", "NSGA-II", "NSGA-II matched", "Heuristic portfolio", "QCOEM-like + RZ"):
            x = dd[(dd.rule == rule) & (dd.method == c) & (dd.env == "E2")]
            N[f"both{rule}{c}"] = float(x.both_better.iloc[0])
    allm = hv[hv.method.str.startswith("(all")]
    N["rhoHVLamMin"], N["rhoHVLamMax"] = float(allm.rho_lam.min()), float(allm.rho_lam.max())
    return dd, hv


def surrogate_tables(res, out, N):
    from scipy import stats as sps
    d = pd.read_csv(f"{res}/surrogate_validation.csv")
    rows = []
    for name, col in (("EPLG surrogate", "surrogate"), ("Calibration estimate", "esp")):
        rho = sps.spearmanr(d[col], d.measured).statistic
        taus, top = [], []
        for (f, q), g in d.groupby(["family", "qubits"]):
            if len(g) >= 3 and g.measured.nunique() > 1:
                taus.append(sps.kendalltau(g[col], g.measured).statistic)
                top.append(float(g.loc[g[col].idxmax(), "device"] == g.loc[g.measured.idxmax(), "device"]))
        bias = float(np.median(np.log(np.maximum(d[col], 1e-6) / np.maximum(d.measured, 1e-6))))
        rows.append([name, rho, np.nanmean(taus), 100 * np.mean(top), np.exp(bias)])
        key = "surr" if col == "surrogate" else "esp"
        N[key + "Rho"], N[key + "Tau"], N[key + "Top"], N[key + "Bias"] = rho, np.nanmean(taus), 100 * np.mean(top), np.exp(bias)
    N["surrN"] = len(d)
    write_table(out, "surrogate.csv", ["predictor", "spearman_rho", "kendall_tau_mean", "best_agrees_pct", "predicted_over_measured"],
                rows)


# ---------------------------------------------------------------- part 2: sensitivity experiments
def exactness(res, out, N):
    d = pd.read_csv(f"{res}/exactness.csv")
    rows = []
    for env, g in d.groupby("env"):
        rows.append([env, len(g), int(g.space.iloc[0]), g.pruned_space.mean(), g.front_full.mean(), g.front_pruned.mean(),
                     100 * g.retained.mean(), 100 * g.retained.min()])
        N[f"exact{env}"] = 100 * g.retained.mean()
        N[f"exactmin{env}"] = 100 * g.retained.min()
    write_table(out, "exactness_summary.csv", ["env", "instances", "space", "pruned_space_mean", "front_mean", "pruned_front_mean",
                                               "kept_pct_mean", "kept_pct_worst"], rows)
    return d


def _paired(piv, ref, others):
    rows = compare(piv[ref].to_numpy(), {m: piv[m].to_numpy() for m in others})
    return pd.DataFrame(rows)


def fleets(res, out, N):
    """Fleets of 6 to 24 devices (run_experiments fleets): root zones, hypervolume and tests per fleet.

    Writes fleets_summary.csv (one row per fleet), fleets_tests.csv (KHEJRI against every other method,
    exact Wilcoxon over the ten instances, Holm within fleet and environment) and fleets_tests_pbc.csv.
    """
    df = pd.read_csv(f"{res}/fleets.csv")
    info = pd.read_csv(f"{res}/fleets_rootzones.csv")
    if "workload" not in info:          # results of the earlier six-device experiment
        return df, info
    order = list(dict.fromkeys(info.fleet))
    im = df.groupby(["fleet", "env", "method", "instance"], as_index=False)[
        ["hv", "eps_devices", "eps_in_rz", "eps_wait", "eps_lam"]].mean()
    tests, rows = [], []
    for fl in order:
        z = info[info.fleet == fl]
        row = dict(fleet=fl, devices=int(z.devices.iloc[0]), workload=z.workload.iloc[0],
                   removed_pct=z.removed_pct.mean(), mean_root_zone=z.mean_root_zone.mean(),
                   max_root_zone=int(z.max_root_zone.max()), distinct_root_zones=z.distinct_root_zones.mean(),
                   distinct_lo=int(z.distinct_root_zones.min()), distinct_hi=int(z.distinct_root_zones.max()),
                   modal_zone_share=z.modal_zone_share.mean(), devices_in_some_zone=int(z.devices_in_some_zone.max()))
        for env in sorted(im.env.unique()):
            piv = im[(im.fleet == fl) & (im.env == env)].pivot(index="instance", columns="method", values="hv")
            others = [m for m in piv.columns if m != "KHEJRI"]
            t = compare(piv["KHEJRI"].to_numpy(), {m: piv[m].to_numpy() for m in others})
            for r in t:
                r.update(fleet=fl, env=env)
            tests += t
            for m in piv.columns:
                row[f"hv_{env}_{m}"] = piv[m].mean()
            for m in others:
                row[f"gain_{env}_{m}"] = float((100 * (piv["KHEJRI"] - piv[m]) / piv[m]).mean())
            dev = im[(im.fleet == fl) & (im.env == env) & (im.method == "KHEJRI")]
            row[f"eps_devices_{env}"] = dev.eps_devices.mean()
            row[f"eps_in_rz_{env}"] = 100 * dev.eps_in_rz.mean()
        rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(f"{out}/fleets_summary.csv", index=False)
    tt = pd.DataFrame(tests)
    tt.to_csv(f"{out}/fleets_tests.csv", index=False)

    ibm = summ[summ.workload == "transpiled"]
    N["fleetN"] = len(summ)
    N["fleetMlo"], N["fleetMhi"] = summ.devices.min(), summ.devices.max()
    N["fleetIbmRemovedLo"], N["fleetIbmRemovedHi"] = ibm.removed_pct.min(), ibm.removed_pct.max()
    N["fleetIbmZoneLo"], N["fleetIbmZoneHi"] = ibm.mean_root_zone.min(), ibm.mean_root_zone.max()
    N["fleetIbmZoneMax"] = ibm.max_root_zone.max()
    N["fleetIbmDistinctLo"], N["fleetIbmDistinctHi"] = ibm.distinct_lo.min(), ibm.distinct_hi.max()
    N["fleetIbmModalLo"], N["fleetIbmModalHi"] = ibm.modal_zone_share.min(), ibm.modal_zone_share.max()
    N["fleetIbmInZoneHi"] = ibm.devices_in_some_zone.max()
    N["fleetRemovedLo"], N["fleetRemovedHi"] = summ.removed_pct.min(), summ.removed_pct.max()
    for env in ("E1", "E2"):
        for m, tag in (("QCOEM-like", "Q"), ("QCOEM-like + RZ", "QRZ"), ("NSGA-II", "NS"), ("NSGA-II matched", "M"),
                       ("KHEJRI-PBC", "PBC"), ("Heuristic portfolio", "H"), ("KHEJRI w/o RZ", "NORZ")):
            c = f"gain_{env}_{m}"
            if c in summ:
                N[f"fleetGain{tag}{env}lo"], N[f"fleetGain{tag}{env}hi"] = summ[c].min(), summ[c].max()
        N[f"fleetDev{env}lo"] = summ[f"eps_devices_{env}"].min()
        N[f"fleetDev{env}hi"] = summ[f"eps_devices_{env}"].max()
        N[f"fleetInRz{env}lo"] = summ[f"eps_in_rz_{env}"].min()
        N[f"fleetInRz{env}hi"] = summ[f"eps_in_rz_{env}"].max()
    # KHEJRI ahead of every unseeded search on every instance of every fleet and environment?
    base = tt[tt.versus.isin(["QCOEM-like", "QCOEM-like + RZ", "NSGA-II", "Random search", "EFT"])]
    N["fleetUnseededAllWins"] = float((base.wins == base.n).all())
    N["fleetUnseededMaxP"] = base.p_holm.max()
    m = tt[tt.versus == "NSGA-II matched"]
    N["fleetMatchedMaxAbs"] = 100 * (m.mean_diff.abs() / summ.filter(like="hv_E1_KHEJRI").values.mean()).max()
    N["fleetMatchedSig"] = int((m.p_holm < 0.05).sum())
    N["fleetMatchedCells"] = len(m)
    pb = tt[tt.versus == "KHEJRI-PBC"]
    N["fleetPbcAheadCells"] = int(((pb.mean_diff < 0) & (pb.p_holm < 0.05)).sum())
    N["fleetPbcCells"] = len(pb)
    # the beam engine against every other method
    tp = []
    for (fl, env), g in im.groupby(["fleet", "env"]):
        piv = g.pivot(index="instance", columns="method", values="hv")
        if "KHEJRI-PBC" not in piv:
            continue
        t = compare(piv["KHEJRI-PBC"].to_numpy(), {m: piv[m].to_numpy() for m in piv.columns if m != "KHEJRI-PBC"})
        for r in t:
            r.update(fleet=fl, env=env)
        tp += t
    tp = pd.DataFrame(tp)
    tp.to_csv(f"{out}/fleets_tests_pbc.csv", index=False)
    if len(tp):
        better = tp.groupby("versus").apply(lambda x: int(((x.mean_diff > 0) & (x.p_holm < 0.05)).sum()))
        worse = int(((tp.mean_diff < 0) & (tp.p_holm < 0.05)).sum())
        N["fleetPbcBetterMin"], N["fleetPbcBetterMax"] = better.min(), better.max()
        N["fleetPbcWorse"] = worse
        N["fleetPbcMethods"] = tp.versus.nunique()
        N["fleetPbcCellsAll"] = len(tp) / tp.versus.nunique()
        pm = tp[tp.versus == "NSGA-II matched"]
        N["fleetPbcMatchedLo"], N["fleetPbcMatchedHi"] = pm.rel_diff_pct.min(), pm.rel_diff_pct.max()
        pk = tp[tp.versus == "KHEJRI"]
        N["fleetPbcKhLo"], N["fleetPbcKhHi"] = pk.rel_diff_pct.min(), pk.rel_diff_pct.max()

    return df, info


def more_instances(res, out, N):
    df = pd.read_csv(f"{res}/more_instances.csv")
    im = an.instance_means(df.assign(env=df.env + "_" + df.N.astype(str)))
    rows, trow = [], []
    for n in sorted(df.N.unique()):
        for env in ("E1", "E2", "E4"):
            piv = im[im.env == f"{env}_{n}"].pivot(index="instance", columns="method", values="hv")
            k = len(piv)
            r = [n, env, k, piv["KHEJRI"].mean()]
            for m in ("NSGA-II matched", "QCOEM-like + RZ", "QCOEM-like", "NSGA-II", "Heuristic portfolio"):
                r.append(piv[m].mean())
            t = _paired(piv, "KHEJRI", ["NSGA-II matched", "QCOEM-like + RZ", "QCOEM-like", "NSGA-II", "Heuristic portfolio", "EFT"])
            t["N"], t["env"] = n, env
            trow.append(t)
            for _, x in t.iterrows():
                N[f"moreP{x.versus}{env}{n}"] = x.p_holm
                N[f"moreD{x.versus}{env}{n}"] = x.mean_diff
                N[f"moreW{x.versus}{env}{n}"] = x.wins
            for m in ("QCOEM-like", "NSGA-II", "QCOEM-like + RZ", "NSGA-II matched", "Heuristic portfolio"):
                N[f"moreG{m}{env}{n}"] = float((100 * (piv["KHEJRI"] - piv[m]) / piv[m]).mean())
            N[f"moreRZ{env}{n}"] = float((100 * (piv["QCOEM-like + RZ"] - piv["QCOEM-like"]) / piv["QCOEM-like"]).mean())
            rows.append(r)
    pd.concat(trow).to_csv(f"{out}/more_tests.csv", index=False)
    write_table(out, "more_means.csv", ["N", "env", "instances", "KHEJRI", "NSGA-II matched", "QCOEM-like + RZ", "QCOEM-like",
                                        "NSGA-II", "Heuristic portfolio"], rows)
    return df


def budget(res, out, N):
    df = pd.read_csv(f"{res}/budget.csv")
    im = an.instance_means(df.assign(env=df.env + "_" + df.budget.astype(str)))
    methods = ["KHEJRI", "KHEJRI w/o RZ", "NSGA-II matched", "QCOEM-like + RZ", "QCOEM-like", "NSGA-II"]
    budgets = sorted(df.budget.unique())
    rows = []
    for env in ("E1", "E2"):
        for m in methods:
            r = [env, m]
            for b in budgets:
                v = im[(im.env == f"{env}_{b}") & (im.method == m)].hv
                r.append(v.mean())
                N[f"bud{m}{env}{b}"] = float(v.mean())
            rows.append(r)
    write_table(out, "budget_means.csv", ["env", "method"] + [f"B{b}" for b in budgets], rows)
    # gaps
    for env in ("E1", "E2"):
        for b in budgets:
            piv = im[im.env == f"{env}_{b}"].pivot(index="instance", columns="method", values="hv")
            for m in ("QCOEM-like", "QCOEM-like + RZ", "NSGA-II", "NSGA-II matched", "KHEJRI w/o RZ"):
                N[f"budG{m}{env}{b}"] = float((100 * (piv["KHEJRI"] - piv[m]) / piv[m]).mean())
            t = _paired(piv, "KHEJRI", [m for m in methods if m != "KHEJRI"])
            for _, x in t.iterrows():
                N[f"budP{x.versus}{env}{b}"] = x.p_holm
                N[f"budD{x.versus}{env}{b}"] = x.mean_diff
    if exists(res, "convergence.csv"):
        c = pd.read_csv(f"{res}/convergence.csv")
        # budget at which each method reaches 99% of KHEJRI's final hypervolume
        for env in ("E1", "E2"):
            g = c[c.env == env]
            fin = g[g.evals == g.evals.max()].groupby("method").hv.mean()
            tgt = 0.99 * fin["KHEJRI"]
            for m, gm in g.groupby("method"):
                curve = gm.groupby("evals").hv.mean()
                hit = curve[curve >= tgt]
                N[f"conv99{m}{env}"] = float(hit.index.min()) if len(hit) else float("nan")
                N[f"convfin{m}{env}"] = float(fin[m])
            curves = {m: gm.groupby("evals")[["wall", "hv"]].mean() for m, gm in g.groupby("method")}
            tgt_t = float(curves["KHEJRI"].wall[curves["KHEJRI"].index <= 1040].iloc[-1])
            N[f"wallTarget{env}"] = tgt_t
            for m, cv in curves.items():
                N[f"hvAtWall{m}{env}"] = float(np.interp(tgt_t, cv.wall.to_numpy(), cv.hv.to_numpy()))
                N[f"hvAt1040{m}{env}"] = float(cv.hv[cv.index <= 1040].iloc[-1])
                N[f"wallAt1040{m}{env}"] = float(cv.wall[cv.index <= 1040].iloc[-1])
            wall = g.groupby(["method", "evals"]).wall.mean()
            N[f"wallKHEJRI{env}"] = float(wall["KHEJRI"].iloc[-1])
            N[f"wallQCOEM-like{env}"] = float(wall["QCOEM-like"].iloc[-1])
            N[f"wallNSGA-II{env}"] = float(wall["NSGA-II"].iloc[-1])
    return df


def eta(res, out, N):
    d = pd.read_csv(f"{res}/eta.csv")
    k = d[d.method == "KHEJRI"].copy()
    k["setting"] = k.stress + "|" + k.load.astype(str) + "|" + k.env
    im = k.groupby(["setting", "eta", "instance"], as_index=False).hv.mean()
    rows = []
    etas = sorted(im.eta.unique())
    for s, g in im.groupby("setting"):
        piv = g.pivot(index="instance", columns="eta", values="hv")
        mean = piv.mean()
        base = piv[1.0]
        rel = {e: float((100 * (piv[e] - base) / base).mean()) for e in etas}
        be = max(mean.index, key=lambda e: mean[e])
        stress, load, env = s.split("|")
        rows.append((stress, float(load), env, rel, be))
        N[f"etabest{s}"] = float(be)
        N[f"eta01rel{s}"] = rel[0.1]
        N[f"eta0rel{s}"] = rel[0.0]
        gap = 100 * (mean[be] - mean[0.1]) / mean[be]
        N[f"etagap{s}"] = float(gap)
    out_rows = []
    for stress, load, env, rel, be in sorted(rows, key=lambda r: (r[0], r[2], r[1])):
        lab = {"E3-heavy": "E3 (heavy)", "E4-strong": "E4 (strong)"}.get(env, env)
        out_rows.append([lab, load] + [rel[e] for e in etas] + [be])
    write_table(out, "eta_relative.csv", ["env", "load"] + [f"eta_{e:g}_rel_pct" for e in etas] + ["best_eta"], out_rows)
    # headline numbers
    allrel01 = np.array([r[3][0.1] for r in rows])
    allrel0 = np.array([r[3][0.0] for r in rows])
    N["eta01min"], N["eta01max"], N["eta01mean"] = allrel01.min(), allrel01.max(), allrel01.mean()
    N["eta0min"], N["eta0max"] = allrel0.min(), allrel0.max()
    gaps = np.array([N[f"etagap{s}"] for s in k.setting.unique()])
    N["etagapMax"], N["etagapMean"] = gaps.max(), gaps.mean()
    N["etaSettings"] = len(rows)
    N["etaBest01"] = sum(1 for r in rows if r[4] == 0.1)
    # QCOEM-like pruning at eta=0.1 under stress
    q = d[(d.eta == 0.1) & d.method.isin(["QCOEM-like", "QCOEM-like + RZ"])]
    q = q.groupby(["stress", "load", "env", "method", "instance"], as_index=False).hv.mean()
    gain = []
    for (st, ld, env), g in q.groupby(["stress", "load", "env"]):
        p = g.pivot(index="instance", columns="method", values="hv")
        gain.append(float((100 * (p["QCOEM-like + RZ"] - p["QCOEM-like"]) / p["QCOEM-like"]).mean()))
    N["etaQRZmin"], N["etaQRZmax"] = min(gain), max(gain)
    return d


def online(res, out, N):
    d = pd.read_csv(f"{res}/online.csv")
    im = d.groupby(["env", "method", "instance"], as_index=False)[["wait", "lam", "point_hv"]].mean()
    rows = []
    for env in ("E2", "E3", "E4"):
        for m in ("Offline KHEJRI", "Rolling KHEJRI (batch 25)", "Rolling KHEJRI (batch 10)", "EFT"):
            g = im[(im.env == env) & (im.method == m)]
            rows.append([env, m, g.wait.mean(), g.lam.mean(), g.point_hv.mean()])
            N[f"onl{m}{env}wait"] = g.wait.mean()
            N[f"onl{m}{env}lam"] = g.lam.mean()
            N[f"onl{m}{env}hv"] = g.point_hv.mean()
        off = im[(im.env == env) & (im.method == "Offline KHEJRI")].set_index("instance")
        for b in (25, 10):
            r = im[(im.env == env) & (im.method == f"Rolling KHEJRI (batch {b})")].set_index("instance")
            N[f"onlLamRise{b}{env}"] = float((100 * (r.lam - off.lam) / off.lam).mean())
            N[f"onlWaitRise{b}{env}"] = float((100 * (r.wait - off.wait) / off.wait).mean())
            e = im[(im.env == env) & (im.method == "EFT")].set_index("instance")
            N[f"onlBeatEFTLam{b}{env}"] = float((r.lam < e.lam).mean())
            N[f"onlBeatEFTWait{b}{env}"] = float((r.wait < e.wait).mean())
    write_table(out, "online_means.csv", ["env", "planner", "wait", "lam", "point_hv"], rows)
    return d


def complexity(res, out, N):
    d = pd.read_csv(f"{res}/complexity.csv")
    # log-log slopes of per-evaluation time in N at M=5 and in M at N=100
    a = d[d.M == 5]
    N["cxSlopeN"] = float(np.polyfit(np.log(a.N), np.log(a.per_eval_ms), 1)[0])
    b = d[d.N == 100]
    N["cxSlopeM"] = float(np.polyfit(np.log(b.M), np.log(b.per_eval_ms), 1)[0])
    c = d[d.N == 100]
    N["cxSlopeTotM"] = float(np.polyfit(np.log(c.M), np.log(c.total_s), 1)[0])
    a2 = d[d.M == 5]
    N["cxSlopeTotN"] = float(np.polyfit(np.log(a2.N), np.log(a2.total_s), 1)[0])
    N["cxPruneMax"] = float(d.prune_s.max() * 1e3)
    N["cxTotMax"] = float(d.total_s.max())
    N["cxTot1000"] = float(d[(d.N == 1000) & (d.M == 5)].total_s.iloc[0])
    N["cxTot100"] = float(d[(d.N == 100) & (d.M == 5)].total_s.iloc[0])
    return d


def qcoem_orig(res, out, N):
    d = pd.read_csv(f"{res}/qcoem_orig.csv")
    g = d.groupby("method").agg(hv=("hv", "mean"), evals=("evals", "mean"), sec=("seconds", "mean"), n=("hv", "size"))
    order = [m for m in ("QCOEM-like 40x25", "QCOEM-like 300x1000", "QCOEM-like + RZ 300x1000", "KHEJRI 300x1000") if m in g.index]
    rows = [[m, int(g.loc[m].evals), g.loc[m].hv, g.loc[m].sec] for m in order]
    main = pd.read_csv(f"{res}/main.csv")
    sel = (main.env == "E2") & main.instance.isin(d.instance.unique())
    kh = main[sel & (main.method == "KHEJRI")].groupby("instance").hv.mean()
    ksec = main[sel & (main.method == "KHEJRI")].seconds.mean()
    rows.append(["KHEJRI 40x26 (main comparison)", 1040, kh.mean(), ksec])
    for m in order:
        N[f"qo{m}"] = float(g.loc[m].hv)
        N[f"qosec{m}"] = float(g.loc[m].sec)
        N[f"qoevals{m}"] = float(g.loc[m].evals)
    N["qoKHEJRI"] = float(kh.mean())
    N["qoKHEJRIsec"] = float(ksec)
    N["qoN"] = int(g.n.iloc[0])
    piv = d.pivot(index="instance", columns="method", values="hv")
    N["qoRZ_vs_300"] = float((100 * (piv["QCOEM-like + RZ 300x1000"] - piv["QCOEM-like 300x1000"]) / piv["QCOEM-like 300x1000"]).mean())
    N["qo300_vs_40"] = float((100 * (piv["QCOEM-like 300x1000"] - piv["QCOEM-like 40x25"]) / piv["QCOEM-like 40x25"]).mean())
    N["qoKH_vs_300"] = float((100 * (kh - piv["QCOEM-like 300x1000"].reindex(kh.index)) / piv["QCOEM-like 300x1000"].reindex(kh.index)).mean())
    if "KHEJRI 300x1000" in piv:
        N["qoKH300_vs_300"] = float((100 * (piv["KHEJRI 300x1000"] - piv["QCOEM-like 300x1000"]) / piv["QCOEM-like 300x1000"]).mean())
        N["qoKH300_vs_RZ300"] = float((100 * (piv["KHEJRI 300x1000"] - piv["QCOEM-like + RZ 300x1000"]) / piv["QCOEM-like + RZ 300x1000"]).mean())
        N["qoKH300_vs_KH"] = float((100 * (piv["KHEJRI 300x1000"] - kh.reindex(piv.index)) / kh.reindex(piv.index)).mean())
    write_table(out, "qcoem_published_size.csv", ["search", "evaluations", "hv", "seconds"], rows)
    return d


def library(res, out, N):
    """Scheduling on circuits with measured transpiled depths (written by analyse)."""
    path = f"{out}/library_means.csv"
    if not os.path.exists(path):
        return None
    head = pd.read_csv(path, nrows=1)
    if "hv_mean" in head.columns:                    # long format of the revision
        long = pd.read_csv(path)
        t = long.pivot(index="method", columns=["depth", "env"], values="hv_mean")
    else:                                            # three-level header of older result files
        t = pd.read_csv(path, header=[0, 1], index_col=0)
        t = t.iloc[1:] if str(t.index[0]) == "method" or pd.isna(t.index[0]) else t
        t.index.name = "method"
        t = t.astype(float)
    order = ["KHEJRI", "KHEJRI w/o RZ", "NSGA-II matched", "QCOEM-like + RZ", "QCOEM-like", "NSGA-II", "Heuristic portfolio"]
    cols = [("transpiled", "E1"), ("transpiled", "E2"), ("kolkata untranspiled", "E1"), ("kolkata untranspiled", "E2")]
    rows = [[m] + [float(t.loc[m, c]) for c in cols] for m in order]
    for m in order:
        for c in cols:
            N[f"lib{m}{c[0][:5]}{c[1]}"] = float(t.loc[m, c])
    write_table(out, "library_table.csv", ["method", "transpiled_E1", "transpiled_E2", "kolkata_untranspiled_E1",
                                           "kolkata_untranspiled_E2"], rows)
    return t


def rank_tables(res, out, N):
    """Mean rank of selected methods under each indicator and normalisation (written by analyse)."""
    path = f"{out}/robustness_ranks.csv"
    if not os.path.exists(path):
        return
    r = pd.read_csv(path)
    label = {"hv_random_1.05": "HV, reference 1.05", "hv_random_1.1": "HV, reference 1.1 (main)", "hv_random_1.2": "HV, reference 1.2",
             "hv_random_1.5": "HV, reference 1.5", "hv_resampled_1.1": "HV, nadir from 1024 random schedules",
             "hv_analytic_1.1": "HV, nadir from exact upper bounds", "hv_pooled_1.1": "HV, nadir of the pooled fronts",
             "igd_plus": "IGD+", "eps_add": "Additive epsilon"}
    cols = ["KHEJRI", "NSGA-II matched", "KHEJRI w/o RZ", "QCOEM-like + RZ", "QCOEM-like", "NSGA-II", "Heuristic portfolio"]
    rows = []
    for ind, lab in label.items():
        g = r[r.indicator == ind]
        row = [lab]
        for m in cols:
            x = g[g.method == m].set_index("env").mean_rank
            row += [float(x.loc[["E2", "E3", "E3o", "E4"]].mean()), float(x.loc["E1"])]
            N[f"rank{ind}{m}E2-4"] = float(x.loc[["E2", "E3", "E3o", "E4"]].mean())
            N[f"rank{ind}{m}E1"] = float(x.loc["E1"])
        rows.append(row)
    write_table(out, "ranks_table.csv", ["indicator"] + [f"{m} {k}" for m in cols for k in ("E2-E4", "E1")], rows)
    # agreement between indicators on the ranking of methods
    try:
        from itertools import combinations
        ks = []
        for env in ("E2", "E3", "E4", "E3o", "E1"):
            piv = r[r.env == env].pivot(index="method", columns="indicator", values="mean_rank")
            for a_, b_ in combinations(piv.columns, 2):
                ks.append(float(piv[a_].corr(piv[b_], method="kendall")))
        N["kendallMin"], N["kendallMedian"] = float(np.nanmin(ks)), float(np.nanmedian(ks))
    except Exception:
        pass


def root_zone_variety(res, out, N):
    """How many distinct root zones occur among the circuits of an instance built from measured depths."""
    from khejri.fleet import ibm_fleet
    from khejri.instances import library_instance
    from khejri.pruning import root_zones
    d = pd.read_csv(f"{res}/transpile_depths.csv")
    fleet = ibm_fleet()
    kinds, minor = [], []
    for k in range(20):
        inst = library_instance(d, k, 100, fleet)
        R = root_zones(inst)
        sets = [tuple(np.flatnonzero(r)) for r in R]
        kinds.append(len(set(sets)))
        modal = max(set(sets), key=sets.count)
        minor.append(1 - sets.count(modal) / len(sets))
    N["libZones"], N["libZonesMax"] = float(np.mean(kinds)), float(np.max(kinds))
    N["libMinorShare"] = 100 * float(np.mean(minor))


def coverage(res, out, N):
    """Share of runs in which some point of KHEJRI's front dominates the schedule another method deploys.

    KHEJRI is the reference here and therefore has no row of its own. This is one direction only
    (KHEJRI's front against the others' deployed schedules); analyse3 writes the symmetric matrix in
    which every method, KHEJRI included, owns a front and a deployed schedule."""
    df, fronts, _ = an.load(f"{res}/main.csv")
    rows = []
    rules = {"eps": ("eps_wait", "eps_lat", "eps_lam"), "aasf": ("aasf_wait", "aasf_lat", "aasf_lam")}
    for rule, (cw, cl, cz) in rules.items():
        for env in ("E1", "E2", "E4"):
            for m in ("QCOEM-like", "QCOEM-like + RZ", "NSGA-II", "NSGA-II matched", "Heuristic portfolio", "EFT"):
                if m not in set(df.method):
                    continue
                hit = tot = 0
                sub = df[(df.env == env) & (df.method == m)]
                for r in sub.itertuples():
                    key = (r.instance, env, "KHEJRI", r.seed)
                    if key not in fronts:
                        continue
                    n = int(r.instance.split("syn")[1].split("_")[0])
                    pt = np.array([getattr(r, cw) * n, getattr(r, cl), getattr(r, cz)])
                    F = fronts[key]
                    tot += 1
                    hit += int(bool(np.any(np.all(F <= pt + 1e-9 * np.maximum(1.0, np.abs(pt)), axis=1) & np.any(F < pt - 1e-9 * np.maximum(1.0, np.abs(pt)), axis=1))))
                rows.append(dict(rule=rule, env=env, method=m, covered=hit / max(tot, 1), n=tot,
                                 meaning=f"share of runs in which a schedule on KHEJRI's front strictly dominates the schedule {m} deploys"))
                N[f"cov{rule}{m}{env}"] = 100 * hit / max(tot, 1)
    pd.DataFrame(rows).to_csv(f"{out}/deployed_coverage.csv", index=False)


# ---------------------------------------------------------------- part 3: audit of the first results
CONTROLS = ["NSGA-II matched", "NSGA-II matched + restarts", "NSGA-II seeded", "KHEJRI w/o RZ", "KHEJRI placebo RZ"]




def main_block(res, out):
    df, fronts, cells = an.load(f"{res}/main.csv")
    frames = {"main": df}
    for name in ("fleets", "more_instances", "budget", "ablation", "transpile_sens", "eta"):
        if exists(res, f"{name}.csv"):
            f = pd.read_csv(f"{res}/{name}.csv")
            if {"instance", "env", "method", "seed"} <= set(f.columns):
                frames[name] = f
    an.design_audit(frames).to_csv(f"{out}/design_audit.csv", index=False)
    seed_pairing_report(df).to_csv(f"{out}/seed_pairing.csv", index=False)

    # equivalence of KHEJRI and its controls
    others = [m for m in CONTROLS if m in df.method.unique()]
    an.equivalence_table(df, "KHEJRI", others).to_csv(f"{out}/equivalence_main.csv", index=False)

    # deployed schedules: every method, one procedure
    for rule in ("eps", "aasf"):
        an.coverage_matrix(df, fronts, rule).to_csv(f"{out}/deployed_matrix_{rule}.csv", index=False)
    an.deployed_summary(df).to_csv(f"{out}/deployed_summary.csv", index=False)
    an.deployed_tests(df).to_csv(f"{out}/deployed_tests.csv", index=False)
    common_block(df, fronts, out, "")
    pd.concat([an.hv_deployed_seedlevel(df, r) for r in ("eps", "aasf")]).to_csv(f"{out}/hv_vs_deployed_seedlevel.csv", index=False)

    # shortfall to the best-known front
    gap = an.hv_gap_table(df, fronts, cells)
    gap.to_csv(f"{out}/hv_gap.csv", index=False)
    g = gap.groupby(["env", "method", "instance"], as_index=False).gap_pct.mean()
    g.groupby(["env", "method"]).gap_pct.agg(["mean", "std"]).reset_index().to_csv(f"{out}/hv_gap_summary.csv", index=False)

    an.runtime_table(df).to_csv(f"{out}/runtime.csv", index=False)
    return df


def common_block(df, fronts, out, prefix):
    """Deployed schedules under one decision reference per instance and environment (the same
    for every method): deployed values, paired tests against KHEJRI, miss rate."""
    dc = an.deployed_common(df, fronts)
    dc.to_csv(f"{out}/{prefix}deployed_common_runs.csv", index=False)
    s = dc.groupby(["env", "method", "instance"], as_index=False)[["eps_wait", "eps_lat", "eps_lam", "eps_miss",
                                                                  "aasf_wait", "aasf_lat", "aasf_lam"]].mean()
    s.groupby(["env", "method"]).mean(numeric_only=True).reset_index().to_csv(f"{out}/{prefix}deployed_common_summary.csv", index=False)
    rows = []
    for rule, cols in an.RULES.items():
        for obj, c in zip(("wait", "latency", "lam"), cols):
            for env, g in s.groupby("env"):
                p = g.pivot(index="instance", columns="method", values=c)
                others = [m for m in p.columns if m != "KHEJRI"]
                d = pd.DataFrame(compare(-p["KHEJRI"].to_numpy(), {m: -p[m].to_numpy() for m in others}))
                d["mean_diff"] = -d["mean_diff"]
                d["ci_lo"], d["ci_hi"] = -d["ci_hi"], -d["ci_lo"]
                d["rule"], d["objective"], d["env"] = rule, obj, env
                rows.append(d)
    pd.concat(rows, ignore_index=True).to_csv(f"{out}/{prefix}deployed_common_tests.csv", index=False)


def ablation_block(res, out):
    df = pd.read_csv(f"{res}/ablation.csv")
    fronts = None
    if exists(res, "ablation_fronts.pkl"):
        _, fronts, cells = an.load(f"{res}/ablation.csv")

    # factorial: hypervolume of every cell, difference to the bare configuration, instance level
    im = an.instance_means(df)
    cells_ = {("KHEJRI", True, "rz"): "KHEJRI", ("KHEJRI", True, "none"): "KHEJRI w/o RZ",
              ("KHEJRI", False, "rz"): "KHEJRI w/o seeds", ("KHEJRI", False, "none"): "KHEJRI bare",
              ("NSGA-II", True, "rz"): "NSGA-II matched", ("NSGA-II", True, "none"): "NSGA-II seeded",
              ("NSGA-II", False, "rz"): "NSGA-II RZ only", ("NSGA-II", False, "none"): "NSGA-II bare"}
    rows = []
    for env, g in im.groupby("env"):
        p = g.pivot(index="instance", columns="method", values="hv")
        for (eng, seeds, rz), m in cells_.items():
            if m in p:
                bare = "KHEJRI bare" if eng == "KHEJRI" else "NSGA-II bare"
                rows.append(dict(env=env, engine=eng, seeds=seeds, rz=rz, method=m, hv=p[m].mean(),
                                 gain_over_bare=(p[m] - p[bare]).mean(), n=len(p)))
    pd.DataFrame(rows).to_csv(f"{out}/ablation_factorial.csv", index=False)

    # main effects and interaction (mean over the two levels of the other factors), per environment
    eff = []
    for env, g in pd.DataFrame(rows).groupby("env"):
        t = g.set_index(["engine", "seeds", "rz"]).hv
        def cell(e, s, r): return t.loc[(e, s, r)]
        for eng in ("KHEJRI", "NSGA-II"):
            seeds_off = cell(eng, True, "none") - cell(eng, False, "none")
            seeds_on = cell(eng, True, "rz") - cell(eng, False, "rz")
            rz_off = cell(eng, False, "rz") - cell(eng, False, "none")
            rz_on = cell(eng, True, "rz") - cell(eng, True, "none")
            eff.append(dict(env=env, engine=eng, seed_effect_without_rz=seeds_off, seed_effect_with_rz=seeds_on,
                            rz_effect_without_seeds=rz_off, rz_effect_with_seeds=rz_on,
                            interaction=(rz_on - rz_off)))
        eff.append(dict(env=env, engine="KHEJRI minus NSGA-II", seed_effect_without_rz=np.nan, seed_effect_with_rz=np.nan,
                        rz_effect_without_seeds=np.nan, rz_effect_with_seeds=np.nan,
                        interaction=np.nan,
                        engine_effect_bare=cell("KHEJRI", False, "none") - cell("NSGA-II", False, "none"),
                        engine_effect_rz_only=cell("KHEJRI", False, "rz") - cell("NSGA-II", False, "rz"),
                        engine_effect_seeds_only=cell("KHEJRI", True, "none") - cell("NSGA-II", True, "none"),
                        engine_effect_full=cell("KHEJRI", True, "rz") - cell("NSGA-II", True, "rz")))
    pd.DataFrame(eff).to_csv(f"{out}/ablation_effects.csv", index=False)

    # paired tests: every method against KHEJRI and against strict matched NSGA-II; one family per environment
    for ref, tag in (("KHEJRI", "vs_khejri"), ("NSGA-II matched", "vs_matched")):
        t = an.tests_vs(df, ref)
        t.to_csv(f"{out}/ablation_tests_{tag}.csv", index=False)

    # equivalence of KHEJRI and each control, on the 30 confirmatory instances
    others = [m for m in ("NSGA-II matched", "NSGA-II matched + restarts", "KHEJRI w/o RZ", "KHEJRI placebo RZ",
                          "KHEJRI w/o TRE", "KHEJRI w/o RB", "KHEJRI w/o SRF", "KHEJRI w/o restarts",
                          "KHEJRI w/o adaptation", "NSGA-II seeded") if m in df.method.unique()]
    an.equivalence_table(df, "KHEJRI", others).to_csv(f"{out}/equivalence_ablation.csv", index=False)

    # pure restart effect: matched control with and without restarts
    if {"NSGA-II matched", "NSGA-II matched + restarts"} <= set(df.method.unique()):
        an.equivalence_table(df, "NSGA-II matched + restarts", ["NSGA-II matched"]).to_csv(f"{out}/equivalence_restarts.csv", index=False)

    # deployed schedules on the confirmatory set
    if fronts is not None:
        for rule in ("eps", "aasf"):
            an.coverage_matrix(df, fronts, rule).to_csv(f"{out}/ablation_deployed_matrix_{rule}.csv", index=False)
        common_block(df, fronts, out, "ablation_")
    an.deployed_summary(df).to_csv(f"{out}/ablation_deployed_summary.csv", index=False)
    an.deployed_tests(df).to_csv(f"{out}/ablation_deployed_tests.csv", index=False)
    an.runtime_table(df).to_csv(f"{out}/ablation_runtime.csv", index=False)
    # operator usage
    if "restarts" in df:
        df.groupby(["env", "method"]).restarts.mean().reset_index().to_csv(f"{out}/ablation_restarts.csv", index=False)
    return df


def scalability_block(res, out):
    d = pd.read_csv(f"{res}/scalability.csv")
    g = d.groupby(["N", "M", "method"]).agg(seconds=("seconds", "median"), seconds_sd=("seconds", "std"),
                                           peak_mb=("peak_mb", "first"), evals=("evals", "mean"), hv=("hv", "mean"),
                                           hv_sd=("hv", "std"), front=("front", "mean"),
                                           feasible_share=("feasible_share", "mean"), prune_s=("prune_s", "first"),
                                           root_zone_mean=("root_zone_mean", "first")).reset_index()
    g.to_csv(f"{out}/scalability_summary.csv", index=False)
    rows = []
    for meth, h in g.groupby("method"):
        a = h[h.M == 5]
        b = h[h.N == 100]
        rows.append(dict(method=meth,
                         slope_time_N=float(np.polyfit(np.log(a.N), np.log(a.seconds), 1)[0]),
                         slope_time_M=float(np.polyfit(np.log(b.M), np.log(b.seconds), 1)[0]),
                         slope_mem_N=float(np.polyfit(np.log(a.N), np.log(np.maximum(a.peak_mb, 1e-3)), 1)[0])))
    pd.DataFrame(rows).to_csv(f"{out}/scalability_slopes.csv", index=False)


def transpile_block(res, out):
    d = pd.read_csv(f"{res}/transpile_sens.csv")
    im = an.instance_means(d.assign(env=d.env + "|" + d.regime))
    im[["env", "regime"]] = im.env.str.split("|", expand=True)
    summ = im.groupby(["regime", "env", "method"]).hv.mean().reset_index()
    summ.to_csv(f"{out}/transpile_hv.csv", index=False)
    # deployed objectives by regime (eps rule), KHEJRI and EFT
    dep = d.groupby(["regime", "env", "method", "instance"], as_index=False)[["eps_wait", "eps_lat", "eps_lam", "aasf_wait", "aasf_lat", "aasf_lam"]].mean()
    dep.groupby(["regime", "env", "method"]).mean(numeric_only=True).reset_index().to_csv(f"{out}/transpile_deployed.csv", index=False)
    # regime effect: paired over instances, KHEJRI, regime T against the others
    base = "T: transpiled everywhere"
    rows = []
    for env in d.env.unique():
        for m in d.method.unique():
            a = im[(im.env == env) & (im.method == m)].pivot(index="instance", columns="regime", values="hv")
            for reg in a.columns:
                if reg == base:
                    continue
                diff = a[reg] - a[base]
                try:
                    p = sps.wilcoxon(diff, method="exact").pvalue if (diff != 0).any() else 1.0
                except ValueError:
                    p = np.nan
                rows.append(dict(env=env, method=m, regime=reg, mean_hv_change=float(diff.mean()), p=float(p), n=len(diff)))
    pd.DataFrame(rows).to_csv(f"{out}/transpile_regime_effect.csv", index=False)
    # ranking stability across regimes (Kendall tau of mean-HV ranking)
    rk = []
    for env in d.env.unique():
        piv = summ[summ.env == env].pivot(index="method", columns="regime", values="hv")
        for reg in piv.columns:
            if reg == base:
                continue
            rk.append(dict(env=env, regime=reg, kendall_tau=float(piv[base].corr(piv[reg], method="kendall"))))
    pd.DataFrame(rk).to_csv(f"{out}/transpile_rank_stability.csv", index=False)
    # root-zone composition
    d[["regime", "rz_removed_pct"]].drop_duplicates().to_csv(f"{out}/transpile_root_zone.csv", index=False)
    # KHEJRI against matched and the heuristics, per regime
    t = []
    for (reg, env), g in im.groupby(["regime", "env"]):
        p = g.pivot(index="instance", columns="method", values="hv")
        r = pd.DataFrame(compare(p["KHEJRI"].to_numpy(), {m: p[m].to_numpy() for m in p.columns if m != "KHEJRI"}))
        r["regime"], r["env"] = reg, env
        t.append(r)
    pd.concat(t).to_csv(f"{out}/transpile_tests.csv", index=False)


# ---------------------------------------------------------------- part 4: confirmatory tests of the beam engine
PBC, CONTROL = "KHEJRI-PBC", "NSGA-II matched"
PRIMARY_ENVS = ("E2", "E3", "E4")


def confirm_pivot(df, env, value="hv"):
    im = an.instance_means(df[df.env == env], value)
    return im.pivot(index="instance", columns="method", values=value)


def h1(df):
    """Primary: KHEJRI-PBC against the strict control, Holm over E2, E3 and E4."""
    rows = []
    for env in ("E1",) + PRIMARY_ENVS + ("E3o",):
        p = confirm_pivot(df, env)
        r = compare(p[PBC].to_numpy(), {CONTROL: p[CONTROL].to_numpy()})[0]
        r["env"] = env
        rows.append(r)
    out = pd.DataFrame(rows)
    fam = out.env.isin(PRIMARY_ENVS)
    out.loc[fam, "p_holm_primary"] = holm(out.loc[fam, "p"].to_numpy())
    return out


def versus(df, ref, others):
    out = []
    for env in sorted(df.env.unique()):
        p = confirm_pivot(df, env)
        cols = [o for o in others if o in p.columns and o != ref]
        for r in compare(p[ref].to_numpy(), {o: p[o].to_numpy() for o in cols}):
            r["env"] = env
            out.append(r)
    return pd.DataFrame(out)


def confirm_main(d):
    a = f"{d}/analysis"
    os.makedirs(a, exist_ok=True)
    df, fronts, cells = an.load(f"{d}/confirm.csv")
    means = an.instance_means(df).groupby(["env", "method"]).hv.mean().unstack(0)
    means.to_csv(f"{a}/hv_means.csv")
    h = h1(df)
    h.to_csv(f"{a}/h1_primary.csv", index=False)
    methods = sorted(df.method.unique())
    h2 = versus(df, PBC, [m for m in methods if m != PBC])
    h2.to_csv(f"{a}/h2_all_comparators.csv", index=False)
    # deployed schedules (decision rules read the trimmed front of every method)
    an.deployed_summary(df).to_csv(f"{a}/deployed_summary.csv", index=False)
    an.deployed_tests(df, ref=PBC).to_csv(f"{a}/deployed_tests.csv", index=False)
    an.runtime_table(df, ref=CONTROL).to_csv(f"{a}/runtime.csv", index=False)
    an.hv_gap_table(df, fronts, cells).to_csv(f"{a}/hv_gap.csv", index=False)
    gap = pd.read_csv(f"{a}/hv_gap.csv").groupby(["env", "method"]).gap_pct.mean().unstack(0)
    gap.to_csv(f"{a}/hv_gap_summary.csv")
    dc = an.deployed_common(df, fronts)
    dc.to_csv(f"{a}/deployed_common_runs.csv", index=False)
    # equivalence in E1
    eq = an.equivalence_table(df[df.env == "E1"], PBC, [CONTROL, "KHEJRI", "NSGA-II seeded"])
    eq.to_csv(f"{a}/equivalence_E1.csv", index=False)

    pd.set_option("display.width", 200)
    print("Mean hypervolume (mean of instance means)\n", means.round(4), "\n")
    cols = ["env", "mean_diff", "ci_lo", "ci_hi", "rel_diff_pct", "wins", "n", "p", "p_holm_primary", "dz", "a12"]
    print("H1: KHEJRI-PBC minus NSGA-II matched (same work)\n", h[cols].round(5).to_string(index=False), "\n")
    print("Share of the pooled best-known hypervolume lost (percent)\n", gap.round(3), flush=True)


# ---------------------------------------------------------------- part 5: supplementary experiments
CONDITION = {"fleets": [], "sizes": ["N"], "budget": ["budget"], "library": ["regime"], "competitors": []}


def supp_cells(df, extra):
    keys = ["env"] + extra
    for key, g in df.groupby(keys):
        key = key if isinstance(key, tuple) else (key,)
        m = g.groupby(["instance", "method"]).hv.mean().unstack("method")
        yield dict(zip(keys, key)), m


def supp_table(df, extra):
    rows = []
    for tag, m in supp_cells(df, extra):
        if PBC not in m or len(m) < 2:
            continue
        others = {c: m[c].to_numpy() for c in m.columns if c != PBC and not m[c].isna().any()}
        for r in compare(m[PBC].to_numpy(), others):
            r.update(tag)
            r["n_instances"] = len(m)
            rows.append(r)
    return pd.DataFrame(rows)


def supp_online(df):
    pts = df.groupby(["instance", "env", "method"])[["wait", "lat", "lam", "point_hv"]].mean().reset_index()
    rows = []
    for env, g in pts.groupby("env"):
        m = g.pivot(index="instance", columns="method", values="point_hv")
        for plan in ("Offline", "Rolling"):
            for suffix in ("", " (batch 10)", " (batch 25)"):
                ref = f"{plan} PBC{suffix}"
                ctl = f"{plan} NSGA-II matched{suffix}"
                if ref in m and ctl in m:
                    r = compare(m[ref].to_numpy(), {ctl: m[ctl].to_numpy()})[0]
                    r.update(env=env, planner=ref)
                    rows.append(r)
    return pd.DataFrame(rows)


def supplementary_main(d):
    out = os.path.join(d, "analysis")
    os.makedirs(out, exist_ok=True)
    for name, extra in CONDITION.items():
        path = os.path.join(d, f"{name}.csv")
        if not os.path.exists(path):
            continue
        t = supp_table(pd.read_csv(path), extra)
        t.to_csv(os.path.join(out, f"supplementary_{name}.csv"), index=False)
    path = os.path.join(d, "online.csv")
    if os.path.exists(path):
        t = supp_online(pd.read_csv(path))
        t.to_csv(os.path.join(out, "supplementary_online.csv"), index=False)


# ---------------------------------------------------------------- driver
PARTS = ("first", "sensitivity", "audit", "confirm", "supplementary")


def part_first(res, out):
    N = {}
    df, fr, cells, tests, gains = main_tables(res, out, N)
    calibration(df, out, N)
    deployed_tables(df, out, N)
    robustness_tables(fr, cells, out, N)
    for name, fn in (("transpile_depths.csv", transpile_tables), ("surrogate_validation.csv", surrogate_tables)):
        if exists(res, name):
            fn(res, out, N)
    json.dump({k: float(v) for k, v in N.items()}, open(f"{out}/numbers.json", "w"), indent=1)


def part_sensitivity(res, out):
    N = {}
    for name, fn in (("exactness.csv", exactness), ("fleets.csv", fleets), ("more_instances.csv", more_instances),
                     ("budget.csv", budget), ("eta.csv", eta), ("online.csv", online),
                     ("complexity.csv", complexity), ("qcoem_orig.csv", qcoem_orig)):
        if exists(res, name):
            fn(res, out, N)
            print("done", name, flush=True)
    library(res, out, N)
    rank_tables(res, out, N)
    if exists(res, "transpile_depths.csv"):
        root_zone_variety(res, out, N)
    coverage(res, out, N)
    json.dump({k: float(v) for k, v in N.items()}, open(f"{out}/numbers2.json", "w"), indent=1)


def part_audit(res, out, only=()):
    if exists(res, "main.csv") and exists(res, "main_fronts.pkl") and (not only or "main" in only):
        main_block(res, out)
    for name, fn in (("ablation.csv", ablation_block), ("scalability.csv", scalability_block),
                     ("transpile_sens.csv", transpile_block)):
        if exists(res, name) and (not only or name.split(".")[0].replace("_sens", "") in only):
            fn(res, out)


def main():
    ap = argparse.ArgumentParser(description="Every analysis of the paper, written as CSV and JSON files.")
    ap.add_argument("--results", default="results", help="folder of the first-analysis experiments")
    ap.add_argument("--confirm", default="results_confirm", help="folder of the beam-engine and fleet experiments")
    ap.add_argument("--out", default=None, help="output folder of parts first/sensitivity/audit (default <results>/analysis)")
    ap.add_argument("--parts", default=",".join(PARTS), help="comma-separated subset of " + ",".join(PARTS))
    ap.add_argument("--only", default="", help="audit part only: subset of main,ablation,scalability,transpile")
    a = ap.parse_args()
    parts = [p for p in a.parts.split(",") if p]
    bad = set(parts) - set(PARTS)
    if bad:
        ap.error(f"unknown parts {sorted(bad)}")
    out = a.out or os.path.join(a.results, "analysis")
    os.makedirs(out, exist_ok=True)
    only = {x for x in a.only.split(",") if x}
    if "first" in parts and exists(a.results, "main.csv"):
        part_first(a.results, out)
        print("part first done", flush=True)
    if "sensitivity" in parts:
        part_sensitivity(a.results, out)
        print("part sensitivity done", flush=True)
    if "audit" in parts:
        part_audit(a.results, out, only)
        print("part audit done", flush=True)
    if "confirm" in parts and exists(a.confirm, "confirm.csv"):
        confirm_main(a.confirm)
        print("part confirm done", flush=True)
    if "supplementary" in parts and os.path.isdir(a.confirm):
        supplementary_main(a.confirm)
        print("part supplementary done", flush=True)


if __name__ == "__main__":
    main()
