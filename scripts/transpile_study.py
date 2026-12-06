"""Real transpilation and noisy-simulation study on the simulated backends of the five QAISim devices
(the calibration snapshots shipped with qiskit-ibm-runtime, run in Qiskit Aer).

Part A  transpiles a library of circuits for every device, compares the executed depth with the
        synthetic depth model and rebuilds scheduling instances from the measured depths.
Part B  runs mirror circuits under each backend's noise model and compares the measured
        success probability with the error-exposure surrogate exp(-lambda_ij).

Requires qiskit, qiskit-aer and qiskit-ibm-runtime.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFT, EfficientSU2, QuantumVolume
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import fake_provider as fp

from khejri.fleet import ibm_fleet

FAKE = {"ibm_marrakesh": "FakeMarrakesh", "ibm_torino": "FakeTorino",
        "ibm_brisbane": "FakeBrisbane", "ibm_quebec": "FakeQuebec", "ibm_kolkata": "FakeKolkataV2"}


def backends():
    return {name: getattr(fp, cls)() for name, cls in FAKE.items()}


def ghz(n):
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    return qc


def qft(n):
    return QFT(n, do_swaps=True).decompose()


def esu2(n, seed=0):
    qc = EfficientSU2(n, reps=3, entanglement="full").decompose()
    rng = np.random.default_rng(seed)
    return qc.assign_parameters(rng.uniform(0, 2 * np.pi, qc.num_parameters))


def qv(n, seed=0):
    return QuantumVolume(n, seed=seed).decompose()


def bv(n):
    qc = QuantumCircuit(n)
    qc.x(n - 1)
    qc.h(range(n))
    for i in range(0, n - 1, 2):
        qc.cx(i, n - 1)
    qc.h(range(n - 1))
    return qc


FAMILIES = {"GHZ": ghz, "QFT": qft, "EfficientSU2": esu2, "QV": qv, "BV": bv}


def base_depth(qc, basis=("u", "cx"), level=1):
    """Depth in the given basis on an all-to-all device (no routing)."""
    return transpile(qc, basis_gates=list(basis), optimization_level=level, seed_transpiler=0).depth()


def part_a(widths, out, level, seed):
    be = backends()
    fleet = ibm_fleet()
    rows = []
    for fam, f in FAMILIES.items():
        for n in widths:
            qc = f(n)
            ell = base_depth(qc)
            for node in fleet.nodes:
                if n > node.qubits:
                    continue
                t0 = time.perf_counter()
                native = [g for g in be[node.name].operation_names if g not in ("measure", "reset", "delay", "if_else", "for_loop", "switch_case", "id")]
                ell_native = base_depth(qc, native, level)
                tq = transpile(qc, backend=be[node.name], optimization_level=level, seed_transpiler=seed)
                k = n / node.qubits
                model = ell_native * (1 + 0.9 * k + 0.45 * (3 - node.degree) * k)
                rows.append(dict(family=fam, qubits=n, device=node.name, base_depth=ell,
                                 native_depth=ell_native, depth=tq.depth(), twoq=tq.num_nonlocal_gates(),
                                 model_depth=model, seconds=time.perf_counter() - t0))
            print(fam, n, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/transpile_depths.csv", index=False)
    return df


def esp_surrogate(tq, backend):
    """Product of (1 - error) over executed gates and readouts, from backend calibration data."""
    target = backend.target
    logp = 0.0
    for inst in tq.data:
        name = inst.operation.name
        q = tuple(tq.find_bit(b).index for b in inst.qubits)
        if name in ("barrier", "delay"):
            continue
        try:
            props = target[name][q]
            err = props.error if props is not None and props.error is not None else 0.0
        except (KeyError, TypeError):
            err = 0.0
        logp += np.log1p(-min(err, 0.999))
    return logp


def mirror(qc):
    m = qc.copy()
    m.barrier()
    m.compose(qc.inverse(), inplace=True)
    m.measure_all()
    return m


def part_b(widths, out, level, seed, shots):
    be = backends()
    fleet = ibm_fleet()
    rows = []
    for fam in ("QFT", "EfficientSU2", "QV", "GHZ"):
        for n in widths:
            base = FAMILIES[fam](n)
            qc = mirror(base)
            for node in fleet.nodes:
                if n > node.qubits:
                    continue
                backend = be[node.name]
                tq = transpile(qc, backend=backend, optimization_level=level, seed_transpiler=seed)
                depth = tq.depth()
                sim = AerSimulator.from_backend(backend)
                res = sim.run(tq, shots=shots, seed_simulator=seed).result().get_counts()
                p0 = res.get("0" * n, 0) / shots
                lam = -depth * np.log1p(-node.eplg)
                rows.append(dict(family=fam, qubits=n, device=node.name, depth=depth,
                                 measured=p0, surrogate=float(np.exp(-lam)), lam=lam,
                                 esp=float(np.exp(esp_surrogate(tq, backend)))))
            print("B", fam, n, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/surrogate_validation.csv", index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["a", "b", "both"], default="both")
    ap.add_argument("--widths-a", type=int, nargs="+", default=[4, 8, 12, 16, 20, 27, 40])
    ap.add_argument("--widths-b", type=int, nargs="+", default=[3, 4, 5, 6, 8])
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--shots", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.part in ("a", "both"):
        part_a(a.widths_a, a.out, a.level, a.seed)
    if a.part in ("b", "both"):
        part_b(a.widths_b, a.out, a.level, a.seed, a.shots)
