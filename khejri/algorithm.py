"""KHEJRI as one algorithm: root-zone analysis followed by a search engine.

Stage 1 (the contribution of the paper) computes the root zone of every circuit, the QNodes that no other
QNode dominates in (execution time, error exposure), and uses it to restrict the search. Stage 2 searches
the restricted space for the Pareto set of schedules with one of two engines:

* ``"beam"``          root-zone-gated Pareto beam construction (registry name ``KHEJRI-PBC``). It places the
                      circuits one at a time in the queue model and so needs the queue state of the
                      environment.
* ``"evolutionary"``  the genetic search of the published version (registry name ``KHEJRI``), which only
                      needs an evaluator that returns the three objectives of a complete schedule.

The default engine is the one that the promotion rule of the variant comparison selected (see the README).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .envs import EnvState
from .experiments import registry
from .indicators import trimmed_index
from .instances import Instance
from .search import Problem, Result, aasf_rule, epsilon_rule

ENGINES = {"beam": "KHEJRI-PBC", "evolutionary": "KHEJRI"}
DEFAULT_ENGINE = "beam"


def solve(inst: Instance, st: EnvState, engine: Optional[str] = None, budget: int = 1040, seed: int = 0,
          eta: float = 0.1) -> Result:
    """Pareto front of schedules for `inst` in the environment state `st`."""
    engine = engine or DEFAULT_ENGINE
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {sorted(ENGINES)}, not {engine!r}")
    return registry(eta)[ENGINES[engine]](Problem(inst, st), seed, budget)


def deploy(result: Result, rule: str = "eps") -> np.ndarray:
    """The assignment (QNode of every circuit) a broker deploys from the front: `eps` or `aasf`."""
    idx = trimmed_index(result.Zs)
    Zr = result.Zr[idx]
    if rule == "eps":
        j = epsilon_rule(Zr)
    elif rule == "aasf":
        j = aasf_rule(Zr)
    else:
        raise ValueError("rule must be 'eps' or 'aasf'")
    return result.X[idx][j]
