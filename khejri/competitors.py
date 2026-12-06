"""Registry entries for the external competitors of the paper (plant-inspired methods and MOEA/D)."""
from __future__ import annotations

from . import experiments as ex
from .plant import MoeadConfig, PLANT_METHODS, run_moead, run_plant
from .search import KhejriConfig, run_khejri

COMPETITORS = list(PLANT_METHODS) + ["MOEA/D"]
NO_DOMINANCE = "KHEJRI-PBC no dominance"


def registry(eta: float = 0.1):
    reg = _base_registry(eta)
    for name in PLANT_METHODS:
        reg[name] = lambda p, s, b, name=name: run_plant(p, name, b, s)
    reg["MOEA/D"] = lambda p, s, b: run_moead(p, MoeadConfig(budget=b), s)
    reg[NO_DOMINANCE] = lambda p, s, b: run_khejri(
        p, KhejriConfig(budget=b, beam=True, beam_share=1.0, beam_dominance=False,
                        variation="nsga2", restarts=False), s)
    return reg


_base_registry = ex.registry


def install() -> None:
    """Make the grid runner see the competitors (call before creating worker processes)."""
    ex.registry = registry
    ex.DETERMINISTIC.add(NO_DOMINANCE)
