"""Quantum processor fleets of any size.

A fleet is a tuple of QNodes. Four sources are supported, and `get_fleet` selects one from a short
specification string so that every experiment can be run on any fleet:

    qaisim5              the five devices of the QAISim environment (the fleet of the main experiments)
    ibm<M>               the first M devices of the IBM calibration snapshots in data/ibm_devices.csv
    ibm:<a>,<b>,...      named devices from the same file, e.g. ibm:fez,torino,kyiv,kolkata
    ibm-random:<M>:<s>   M devices drawn from the snapshot file with seed s
    random:<M>:<s>       M synthetic devices with independent draws of width, speed and error
    csv:<path>           your own table with the columns of data/ibm_devices.csv

The snapshot file is written by python -m khejri build_device_data from the calibration snapshots of IBM
devices that ship with qiskit-ibm-runtime (number of qubits, median two-qubit gate error, median gate
durations and coupling map). It is part of the repository, so qiskit is not needed to use it.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DEVICE_FILE = os.path.join(DATA_DIR, "ibm_devices.csv")


@dataclass(frozen=True)
class QNode:
    name: str
    qubits: int          # Q_j
    clops: float         # C_j, layers executed per second
    eplg: float          # e_j, error per layered gate
    degree: float        # mean connectivity degree g_j (used by the synthetic depth model)


@dataclass(frozen=True)
class Fleet:
    nodes: tuple
    label: str = ""

    @property
    def size(self) -> int:
        return len(self.nodes)

    @property
    def qubits(self) -> np.ndarray:
        return np.array([n.qubits for n in self.nodes], dtype=float)

    @property
    def clops(self) -> np.ndarray:
        return np.array([n.clops for n in self.nodes], dtype=float)

    @property
    def eplg(self) -> np.ndarray:
        return np.array([n.eplg for n in self.nodes], dtype=float)

    @property
    def degree(self) -> np.ndarray:
        return np.array([n.degree for n in self.nodes], dtype=float)

    @property
    def names(self) -> List[str]:
        return [n.name for n in self.nodes]

    def table(self):
        """The fleet as a pandas DataFrame (one row per QNode)."""
        import pandas as pd
        return pd.DataFrame([dict(name=n.name, qubits=n.qubits, clops=n.clops, eplg=n.eplg, degree=n.degree)
                             for n in self.nodes])


def qaisim_fleet() -> Fleet:
    """The five-device IBM fleet of the QAISim environment (CLOPS and EPLG as configured in QAISim)."""
    return Fleet((
        QNode("ibm_marrakesh", 156, 180_000, 3.71e-3, 3.0),
        QNode("ibm_torino", 133, 200_000, 8.95e-3, 3.0),
        QNode("ibm_brisbane", 127, 170_000, 1.82e-2, 2.5),
        QNode("ibm_quebec", 127, 32_000, 1.67e-2, 2.5),
        QNode("ibm_kolkata", 27, 66_000, 1.50e-2, 2.8),
    ), label="qaisim5")


# kept for code written against earlier versions
ibm_fleet = qaisim_fleet


def device_table(path: Optional[str] = None):
    """The IBM calibration-snapshot table (one row per device, in the order used by `ibm<M>`)."""
    import pandas as pd
    path = path or DEVICE_FILE
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found; run python -m khejri build_device_data")
    return pd.read_csv(path)


def _from_rows(rows, label: str) -> Fleet:
    return Fleet(tuple(QNode(str(r.name), int(r.qubits), float(r.clops), float(r.eplg), float(r.degree))
                       for r in rows.itertuples()), label=label)


def snapshot_fleet(names: Optional[Sequence[str]] = None, size: Optional[int] = None,
                   seed: Optional[int] = None, path: Optional[str] = None) -> Fleet:
    """Fleet built from calibration snapshots.

    names : device names (with or without the `ibm_` prefix), in the given order
    size  : the first `size` devices of the table, or `size` devices drawn with `seed`
    """
    t = device_table(path)
    if names:
        want = [n if n.startswith("ibm_") else f"ibm_{n}" for n in names]
        missing = [n for n in want if n not in set(t.name)]
        if missing:
            raise KeyError(f"unknown devices {missing}; available: {', '.join(t.name)}")
        rows = t.set_index("name").loc[want].reset_index()
        return _from_rows(rows, "ibm:" + ",".join(n.replace("ibm_", "") for n in want))
    size = len(t) if size is None else size
    if size < 1 or size > len(t):
        raise ValueError(f"fleet size must be between 1 and {len(t)}")
    if seed is None:
        return _from_rows(t.head(size), f"ibm{size}")
    pick = np.sort(np.random.default_rng(seed).choice(len(t), size=size, replace=False))
    rows = t.iloc[pick]
    if rows.qubits.max() < 50:      # every synthetic circuit must fit on some device
        rows = t.iloc[np.sort(np.r_[pick[:-1], int(t.qubits.values.argmax())])]
    return _from_rows(rows, f"ibm-random:{size}:{seed}")


def random_fleet(seed: int, size: int = 6) -> Fleet:
    """A synthetic heterogeneous fleet with independent draws of width, speed, error and connectivity.

    Widths are taken from sizes of existing devices; speed and error are log-uniform, so no device is
    systematically better than the others. If no device had 50 or more qubits, the last one is given 127, so
    that every synthetic circuit fits somewhere.
    """
    rng = np.random.default_rng(seed)
    widths = np.array([27, 65, 127, 133, 156])
    nodes = []
    for j in range(size):
        q = int(rng.choice(widths, p=[0.3, 0.15, 0.25, 0.15, 0.15]))
        if j == size - 1 and all(n.qubits < 50 for n in nodes) and q < 50:
            q = 127          # otherwise no device could run a 50-qubit circuit
        clops = float(np.exp(rng.uniform(np.log(2e4), np.log(2.5e5))))
        eplg = float(np.exp(rng.uniform(np.log(2e-3), np.log(3e-2))))
        deg = float(rng.uniform(2.2, 3.0))
        nodes.append(QNode(f"dev{j}_{q}q", q, clops, eplg, deg))
    return Fleet(tuple(nodes), label=f"random:{size}:{seed}")


def csv_fleet(path: str) -> Fleet:
    """Your own fleet: a CSV with columns name, qubits, clops, eplg, degree."""
    import pandas as pd
    t = pd.read_csv(path)
    need = {"name", "qubits", "clops", "eplg", "degree"}
    if not need <= set(t.columns):
        raise ValueError(f"{path} needs the columns {sorted(need)}")
    return _from_rows(t, f"csv:{os.path.basename(path)}")


def get_fleet(spec: str = "qaisim5") -> Fleet:
    """Fleet from a specification string (see the module docstring)."""
    spec = (spec or "qaisim5").strip()
    if spec in ("qaisim5", "ibm5-qaisim", "default"):
        return qaisim_fleet()
    if spec.startswith("csv:"):
        return csv_fleet(spec[4:])
    if spec.startswith("ibm:"):
        return snapshot_fleet(names=[s for s in spec[4:].split(",") if s])
    if spec.startswith("ibm-random:"):
        _, m, s = spec.split(":")
        return snapshot_fleet(size=int(m), seed=int(s))
    if spec.startswith("random:"):
        parts = spec.split(":")
        return random_fleet(int(parts[2]) if len(parts) > 2 else 0, size=int(parts[1]))
    if spec.startswith("ibm") and spec[3:].isdigit():
        return snapshot_fleet(size=int(spec[3:]))
    raise ValueError(f"unknown fleet specification '{spec}'")
