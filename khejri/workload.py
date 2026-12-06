"""The fleet and workload of an experiment, chosen on the command line.

Every experiment script calls `add_arguments(parser)` and `from_args(args)`, then builds its instances
with `Workload.instance(seed, n=..., load=...)`. Two options select what is scheduled:

    --fleet     any specification of khejri.fleet.get_fleet: qaisim5 (default), ibm8, ibm12, ibm24,
                ibm:fez,torino,kyiv, ibm-random:12:3, random:10:0, csv:my_fleet.csv
    --workload  synthetic   circuits of the synthetic depth model of the paper (default)
                transpiled  circuits of the library in data/transpiled_depths.csv, with the depth
                            measured after transpilation on each device of the fleet

With the synthetic depth model the ratio of execution times and of error exposures between two
devices is the same for every circuit, so all circuits share one root zone; with transpiled depths
the routing overhead differs between circuits and devices, so root zones differ between circuits.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .fleet import Fleet, get_fleet
from .instances import Instance, library_instance, synthetic_instance, transpiled_depths


@dataclass
class Workload:
    fleet_spec: str = "qaisim5"
    kind: str = "synthetic"
    depths_path: Optional[str] = None
    _fleet: Optional[Fleet] = field(default=None, repr=False)
    _depths: object = field(default=None, repr=False)

    @property
    def fleet(self) -> Fleet:
        if self._fleet is None:
            self._fleet = get_fleet(self.fleet_spec)
        return self._fleet

    @property
    def default(self) -> bool:
        """True for the fleet and workload of the paper's main experiments."""
        return self.fleet_spec in ("qaisim5", "default") and self.kind == "synthetic"

    def instance(self, seed: int, n: int = 100, load: float = 1.0) -> Instance:
        if self.kind == "synthetic":
            # the QAISim fleet is passed as None so that instances are bit-identical to earlier versions
            return synthetic_instance(seed, n=n, fleet=None if self.default else self.fleet, load=load)
        if self.kind == "transpiled":
            if self._depths is None:
                self._depths = transpiled_depths(self.depths_path)
            return library_instance(self._depths, seed, n=n, fleet=self.fleet, load=load)
        raise ValueError(f"unknown workload '{self.kind}'")

    def tag(self) -> dict:
        """Columns added to every result row, so that runs on different fleets can be told apart."""
        return dict(fleet=self.fleet.label or self.fleet_spec, devices=self.fleet.size, workload=self.kind)


def add_arguments(ap) -> None:
    ap.add_argument("--fleet", default="qaisim5",
                    help="fleet: qaisim5 (default), ibm<M>, ibm:<names>, ibm-random:<M>:<seed>, random:<M>:<seed>, csv:<path>")
    ap.add_argument("--workload", default="synthetic", choices=["synthetic", "transpiled"],
                    help="synthetic depth model (default) or depths measured after transpilation")
    ap.add_argument("--depths", default=None, help="transpiled-depth table (default data/transpiled_depths.csv)")


def from_args(a) -> Workload:
    return Workload(a.fleet, a.workload, a.depths)
