"""Build the device and circuit data of the extended fleets from IBM calibration snapshots.

    python -m khejri build_device_data [--widths 4 6 8 ...] [--level 1] [--seed 0]

Writes two files under data/ (both are part of the repository, so this script is needed only to
rebuild them; it requires qiskit and qiskit-ibm-runtime):

data/ibm_devices.csv
    One row per device of DEVICES, in that order (the fleet `ibm<M>` is the first M rows). From the
    calibration snapshot shipped with qiskit-ibm-runtime: number of qubits; e_j, the median error of the
    native two-qubit gate (used as the error per layered gate); C_j, the number of layers per second,
    1 / (median two-qubit gate duration + median sx duration); and the mean degree of the coupling map.
    C_j is derived from gate durations and is therefore not IBM's CLOPS benchmark, which also counts
    compilation, loading and reset; it is used consistently for every device of the extended fleets.

data/transpiled_depths.csv
    Every circuit of the library transpiled for every device it fits on (optimization level 1, fixed
    seed): family, qubits, variant, device, base_depth (depth on an all-to-all device in u/cx),
    depth (executed depth on the device) and twoq (number of two-qubit gates). These depths are the
    layer counts L_ij of the library instances, so they differ from circuit to circuit and device to
    device as the routing on each coupling map requires.
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Interleaved by processor family so that every prefix ibm<M> mixes generations, widths and topologies.
DEVICES = ["fez", "torino", "brisbane", "kolkata", "nighthawk", "marrakesh", "kyiv", "hanoi",
           "kingston", "sherbrooke", "miami", "sydney", "aachen", "quebec", "osaka", "peekskill",
           "boston", "strasbourg", "brussels", "mumbai", "pittsburgh", "kawasaki", "cusco",
           "washington", "montreal", "paris", "brooklyn", "manhattan"]
# fake_cairo is left out: its snapshot has one-directional CX gates that the transpiler cannot route.
FAMILY = {156: "Heron r2", 133: "Heron r1", 120: "Nighthawk/Heron", 127: "Eagle", 65: "Hummingbird",
          27: "Falcon"}


def backend(name):
    from qiskit_ibm_runtime import fake_provider as fp
    cls = "Fake" + name.capitalize()
    if not hasattr(fp, cls):
        cls += "V2"
    return getattr(fp, cls)()


def device_row(name):
    b = backend(name)
    t = b.target
    g = next(x for x in ("cz", "ecr", "cx") if x in t.operation_names)
    props = [p for p in t[g].values() if p is not None]
    err = float(np.median([p.error for p in props if p.error is not None]))
    d2 = float(np.median([p.duration for p in props if p.duration]))
    d1 = float(np.median([p.duration for p in t["sx"].values() if p is not None and p.duration]))
    edges = {tuple(sorted(e)) for e in b.coupling_map.get_edges()}
    return dict(name=f"ibm_{name}", qubits=b.num_qubits, clops=1.0 / (d2 + d1), eplg=err,
                degree=2 * len(edges) / b.num_qubits, twoq_gate=g, twoq_ns=d2 * 1e9, sx_ns=d1 * 1e9,
                processor=FAMILY.get(b.num_qubits, ""), snapshot=f"{type(b).__name__} {getattr(b, 'backend_version', '')}".strip(),
                source="qiskit-ibm-runtime calibration snapshot")


def library(widths, seeds=(0, 1)):
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import QFT, EfficientSU2, QuantumVolume, RealAmplitudes
    from qiskit.circuit.random import random_circuit

    def bind(qc, seed):
        rng = np.random.default_rng(seed)
        return qc.assign_parameters(rng.uniform(0, 2 * np.pi, qc.num_parameters))

    def ghz(n):
        qc = QuantumCircuit(n)
        qc.h(0)
        for i in range(n - 1):
            qc.cx(i, i + 1)
        return qc

    def bv(n):
        qc = QuantumCircuit(n)
        qc.x(n - 1)
        qc.h(range(n))
        for i in range(0, n - 1, 2):
            qc.cx(i, n - 1)
        qc.h(range(n - 1))
        return qc

    out = []
    for n in widths:
        out.append(("GHZ", n, 0, ghz(n)))
        out.append(("BV", n, 0, bv(n)))
        out.append(("QFT", n, 0, QFT(n, do_swaps=True).decompose()))
        out.append(("EfficientSU2", n, 0, bind(EfficientSU2(n, reps=2, entanglement="full").decompose(), 0)))
        out.append(("HEA-linear", n, 0, bind(RealAmplitudes(n, reps=4, entanglement="linear").decompose(), 0)))
        for s in seeds:
            out.append(("QV", n, s, QuantumVolume(n, seed=s).decompose()))
            out.append(("Random", n, s, random_circuit(n, depth=12, max_operands=2, seed=s)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--widths", type=int, nargs="+", default=[4, 6, 8, 12, 16, 20, 24, 27, 32, 40, 50])
    ap.add_argument("--level", type=int, default=1, help="transpiler optimisation level")
    ap.add_argument("--seed", type=int, default=0, help="transpiler seed")
    ap.add_argument("--devices", nargs="+", default=DEVICES)
    ap.add_argument("--out", default=os.path.join(ROOT, "data"))
    a = ap.parse_args()
    from qiskit import transpile

    os.makedirs(a.out, exist_ok=True)
    dev = pd.DataFrame([device_row(d) for d in a.devices])
    dev.to_csv(os.path.join(a.out, "ibm_devices.csv"), index=False)
    print(dev[["name", "qubits", "clops", "eplg", "degree"]].to_string(index=False), flush=True)

    lib = library(a.widths)
    rows = []
    t0 = time.time()
    for name in a.devices:
        b = backend(name)
        for fam, n, var, qc in lib:
            if n > b.num_qubits:
                continue
            base = transpile(qc, basis_gates=["u", "cx"], optimization_level=a.level, seed_transpiler=a.seed)
            tq = transpile(qc, backend=b, optimization_level=a.level, seed_transpiler=a.seed)
            rows.append(dict(family=fam, qubits=n, variant=var, device=f"ibm_{name}",
                             base_depth=base.depth(), depth=tq.depth(), twoq=tq.num_nonlocal_gates()))
        print(f"{name}: {sum(r['device'] == f'ibm_{name}' for r in rows)} circuits, {time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "transpiled_depths.csv"), index=False)


if __name__ == "__main__":
    sys.exit(main())
