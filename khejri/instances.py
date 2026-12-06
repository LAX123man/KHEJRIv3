"""Problem instances: circuits, arrival times and per-device execution data."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .fleet import Fleet, qaisim_fleet


@dataclass
class Instance:
    """N circuits on M QNodes.

    arrival  : (N,) arrival times a_i, non-decreasing
    qubits   : (N,) circuit widths q_i
    T        : (N, M) execution times t_ij (seconds)
    LAM      : (N, M) error exposure lambda_ij
    F        : (N, M) boolean feasibility mask
    """
    arrival: np.ndarray
    qubits: np.ndarray
    T: np.ndarray
    LAM: np.ndarray
    F: np.ndarray
    fleet: Fleet
    name: str = ""

    @property
    def n(self) -> int:
        return self.T.shape[0]

    @property
    def m(self) -> int:
        return self.T.shape[1]

    def horizon(self) -> float:
        """H = last arrival + per-device share of the fastest possible work."""
        tmin = np.where(self.F, self.T, np.inf).min(axis=1)
        return float(self.arrival.max() + tmin.sum() / self.m)


def lambda_from_layers(layers: np.ndarray, eplg: np.ndarray) -> np.ndarray:
    """Cumulative log-error exposure: -L ln(1 - e)."""
    return -layers * np.log1p(-eplg)[None, :]


def synthetic_instance(seed: int, n: int = 100, fleet: Optional[Fleet] = None,
                       load: float = 1.0, shots: int = 1024) -> Instance:
    """Synthetic batch following the depth model of the paper.

    Widths are uniform on {2,...,50}; base depths are log-uniform on [4, 45224]; the executed
    layer count grows with the fraction of the device a circuit occupies and with sparser
    connectivity. Inter-arrival times are exponential with rate load * M / mean(min_j t_ij).
    """
    fleet = fleet or qaisim_fleet()
    rng = np.random.default_rng(seed)
    m = fleet.size
    q = rng.integers(2, 51, size=n).astype(float)
    base = np.exp(rng.uniform(np.log(4.0), np.log(45224.0), size=n))
    kappa = q[:, None] / fleet.qubits[None, :]
    layers = base[:, None] * (1.0 + 0.9 * kappa + 0.45 * (3.0 - fleet.degree)[None, :] * kappa)
    feas = fleet.qubits[None, :] >= q[:, None]
    if not feas.any(axis=1).all():
        raise ValueError("a circuit does not fit on any QNode")
    t = layers / fleet.clops[None, :] * shots
    lam = lambda_from_layers(layers, fleet.eplg)
    tmin = np.where(feas, t, np.inf).min(axis=1)
    rate = load * m / tmin.mean()
    arrival = np.cumsum(rng.exponential(1.0 / rate, size=n))
    return Instance(arrival, q, t, lam, feas, fleet, name=f"syn{n}_{seed}")


def table_instance(seed: int, table, n: int = 30, fleet: Optional[Fleet] = None,
                   window: float = 60.0, shots: int = 1024) -> Instance:
    """Episode sampled from a table of circuits with per-width transpiled depths.

    `table` is a pandas DataFrame with a width column `qubits` and depth columns named
    `depth` (untranspiled) and optionally `depth_<Q>` holding the depth after transpilation
    for a device of Q qubits. Arrival times are uniform on [0, window).
    """
    fleet = fleet or qaisim_fleet()
    rng = np.random.default_rng(seed)
    rows = table.iloc[rng.choice(len(table), size=n, replace=False)]
    q = rows["qubits"].to_numpy(dtype=float)
    layers = np.empty((n, fleet.size))
    for j, node in enumerate(fleet.nodes):
        col = f"depth_{node.qubits}"
        layers[:, j] = rows[col].to_numpy(dtype=float) if col in rows else rows["depth"].to_numpy(dtype=float)
    feas = fleet.qubits[None, :] >= q[:, None]
    t = layers / fleet.clops[None, :] * shots
    lam = lambda_from_layers(layers, fleet.eplg)
    arrival = np.sort(rng.uniform(0.0, window, size=n))
    return Instance(arrival, q, t, lam, feas, fleet, name=f"tab{n}_{seed}")


def library_instance(depths, seed: int, n: int = 100, fleet: Optional[Fleet] = None,
                     untranspiled=(), shots: int = 1024, load: float = 1.0) -> Instance:
    """Instance whose layer counts are measured transpiled depths.

    `depths` is a table with columns family, qubits, device, base_depth, depth and optionally variant
    (one row per circuit and device it fits on), such as data/transpiled_depths.csv. Circuits are drawn
    with replacement among those that fit at least one QNode of the fleet. For the devices named in
    `untranspiled` the layer count is the untranspiled base depth, as in the QAISim environment for its
    27-qubit QNode. Arrivals follow the synthetic generator.
    """
    fleet = fleet or qaisim_fleet()
    rng = np.random.default_rng(seed)
    d = depths if "variant" in depths else depths.assign(variant=0)
    d = d[d.device.isin(fleet.names)]
    missing = sorted(set(fleet.names) - set(d.device))
    if missing:
        raise KeyError(f"no transpiled depths for {missing}; rebuild data with python -m khejri build_device_data")
    key = ["family", "qubits", "variant"]
    circuits = d[key].drop_duplicates().reset_index(drop=True)
    pick = circuits.iloc[rng.integers(0, len(circuits), size=n)].reset_index(drop=True)
    layers = np.full((n, fleet.size), np.nan)
    for j, node in enumerate(fleet.names):
        sub = d[d.device == node].set_index(key)
        col = "base_depth" if node in untranspiled else "depth"
        look = sub[col].to_dict()
        for i, k in enumerate(zip(pick.family, pick.qubits, pick.variant)):
            if k in look:
                layers[i, j] = look[k]
    feas = ~np.isnan(layers)
    layers = np.where(feas, layers, 1.0)
    t = layers / fleet.clops[None, :] * shots
    lam = lambda_from_layers(layers, fleet.eplg)
    tmin = np.where(feas, t, np.inf).min(axis=1)
    arrival = np.cumsum(rng.exponential(tmin.mean() / (load * fleet.size), size=n))
    return Instance(arrival, pick.qubits.to_numpy(dtype=float), t, lam, feas, fleet,
                    name=f"lib{n}_{seed}")


def transpiled_depths(path: Optional[str] = None):
    """The transpiled-depth library of the extended fleets (data/transpiled_depths.csv)."""
    import os
    import pandas as pd
    from .fleet import DATA_DIR
    return pd.read_csv(path or os.path.join(DATA_DIR, "transpiled_depths.csv"))
