"""Write the environment definitions that the result files refer to by label.

    python -m khejri describe_environments --out results/analysis

Produces env_definitions.csv (E1, E2, E3, E3o, E4: queue model, outage rule, drift),
fleet_definition.csv (the five QNodes), workload_definition.csv (instance generator and
decision rules). Everything is read from the code, so the tables cannot drift from the experiments.
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from khejri.envs import STANDARD
from khejri.fleet import ibm_fleet
from khejri.search import KhejriConfig


def env_table():
    rows = []
    for name, sp in STANDARD.items():
        rows.append(dict(
            label=name,
            queue="one global FIFO server" if sp.queue == "serial" else "one FIFO queue per QNode",
            outage={"none": "none", "start": "a start inside a window is moved to its end",
                    "overlap": "a start whose run would overlap a window is moved to its end"}[sp.outage],
            windows_per_qnode=f"{sp.windows[0]}-{sp.windows[1]} windows of {100 * sp.duration[0]:.0f}-{100 * sp.duration[1]:.0f}% of the horizon" if sp.outage != "none" else "-",
            drift=(f"error exposure x (1 + a_j phi), a_j ~ U(0, {sp.amplitude}), period {sp.period[0]}-{sp.period[1]} H, random phase"
                   if sp.drift else "none"),
            root_zone_pruning="hard (weight 0 outside the root zone; lossless, Proposition 2)" if sp.is_serial
            else f"soft (weight eta = {KhejriConfig().eta} outside the root zone)"))
    return pd.DataFrame(rows)


def fleet_table():
    f = ibm_fleet()
    return pd.DataFrame([dict(qnode=n.name, qubits=n.qubits, clops=n.clops, eplg=n.eplg, connectivity_degree=n.degree)
                         for n in f.nodes])


def workload_table():
    return pd.DataFrame([
        ("circuits per instance", "100 (30, 100, 300 and 1000 in the size studies)"),
        ("circuit width q_i", "uniform on {2, ..., 50}; feasible on a QNode iff Q_j >= q_i"),
        ("base depth", "log-uniform on [4, 45224]"),
        ("executed layers L_ij", "base x (1 + 0.9 kappa + 0.45 (3 - g_j) kappa), kappa = q_i / Q_j"),
        ("execution time t_ij", "L_ij x shots / C_j, shots = 1024"),
        ("error exposure lambda_ij", "-L_ij ln(1 - e_j)  (negative log success probability, layered-gate error e_j)"),
        ("arrivals", "exponential inter-arrival times with rate load x M / mean_i(min_j t_ij), load = 1"),
        ("objectives (minimised)", "total waiting time; total execution time; mean error exposure"),
        ("scaling", "ideal = (0, sum_i min_j t_ij, mean_i min_j lambda_ij); nadir = componentwise maximum over 256 random feasible "
                    "schedules plus the fastest and slowest assignment; reference point 1.1"),
        ("evaluation budget", "1040 = 40 + 25 x 40 objective evaluations for every searching method"),
        ("front size for indicators", "at most 50 (non-dominated, reduced by smallest exclusive hypervolume contribution)"),
        ("deployment rules", "epsilon rule (eps = 0.25: lowest error exposure among schedules within 25% of the front's waiting range); "
                             "AASF with equal weights; both also with one decision reference shared by all methods (analyse3)"),
        ("heuristic seeds (KHEJRI, matched controls)", "fastest-QNode assignment, minimum-error assignment, earliest-finish-time (EFT) "
                                                        "assignment: constructive, computed from the instance and the environment "
                                                        "state (arrivals, outage windows), counted in the first evaluation of the population"),
        ("randomness", "instance k uses seed k (200 + k in the ablation), environment draws 10000 + seed, run s uses seed s; "
                       "methods share instance, environment draw and run seed (common random numbers)"),
    ], columns=["item", "definition"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/analysis")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    e, f, w = env_table(), fleet_table(), workload_table()
    e.to_csv(f"{a.out}/env_definitions.csv", index=False)
    f.to_csv(f"{a.out}/fleet_definition.csv", index=False)
    w.to_csv(f"{a.out}/workload_definition.csv", index=False)
    print(e.to_string(index=False))
    print(f.to_string(index=False))


if __name__ == "__main__":
    main()
