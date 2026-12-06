"""Choosing the algorithms of a comparison.

A selection is a list of tokens. A token is

* a method name, exactly as in `method_registry.csv` ("KHEJRI-PBC", "NSGA-II matched"),
* a group, written with a leading `@` ("@khejri-variants", "@controls"),
* a pattern with `*` or `?` ("KHEJRI w/o *", "KHEJRI-PBC*"); names are matched without regard to case.

Tokens may be given as separate arguments or in one comma-separated string. Methods keep the order of
first mention and appear once. `exclude` removes methods after the groups are expanded.
"""
from __future__ import annotations

import difflib
import fnmatch
from typing import Dict, Iterable, List, Optional, Sequence

import pandas as pd

from . import competitors, experiments as ex

# The paper's algorithm (array v2) is the first entry of the first group.
V2 = "KHEJRI"

GROUPS: Dict[str, List[str]] = {
    "khejri-v2": ["KHEJRI"],
    "khejri-ablations": ["KHEJRI w/o RZ", "KHEJRI placebo RZ", "KHEJRI w/o seeds", "KHEJRI bare", "KHEJRI w/o TRE",
                         "KHEJRI w/o RB", "KHEJRI w/o SRF", "KHEJRI w/o restarts", "KHEJRI w/o adaptation",
                         "KHEJRI + random search"],
    "pbc": ["KHEJRI-PBC", "KHEJRI-PBC gate all", "KHEJRI-PBC gate rz", "KHEJRI-PBC placebo RZ",
            "KHEJRI-PBC + NSGA-II phase", "KHEJRI-PBC + KHEJRI phase", "KHEJRI-PBC + random search phase",
            competitors.NO_DOMINANCE],
    # the hybrids of the two engines with NSGA-II variation, KHEJRI variation and random search
    "hybrids": ["KHEJRI", "NSGA-II matched", "KHEJRI + random search", "KHEJRI-PBC", "KHEJRI-PBC + KHEJRI phase",
                "KHEJRI-PBC + NSGA-II phase", "KHEJRI-PBC + random search phase"],
    "controls": ["NSGA-II matched", "NSGA-II matched x2", "NSGA-II seeded", "NSGA-II RZ only", "NSGA-II bare",
                 "NSGA-II matched + restarts"],
    "baselines": ["QCOEM-like", "QCOEM-like + RZ", "NSGA-II", "Random search", "Heuristic portfolio", "EFT"],
    "competitors": list(competitors.COMPETITORS),
}
GROUPS["khejri-variants"] = GROUPS["khejri-v2"] + GROUPS["khejri-ablations"] + GROUPS["pbc"]
GROUPS["core"] = ["KHEJRI", "KHEJRI-PBC", "NSGA-II matched", "QCOEM-like + RZ", "NSGA-II", "Random search",
                  "Heuristic portfolio", "EFT"]
GROUPS["all"] = (GROUPS["khejri-variants"] + GROUPS["controls"] + GROUPS["baselines"] + GROUPS["competitors"])

DESCRIPTION = {
    "khejri-v2": "KHEJRI as published (array v2): root-zone pruning, seeds, SRF/TRE/RB operators, restarts",
    "khejri-ablations": "KHEJRI with one component removed or replaced",
    "pbc": "KHEJRI-PBC: root-zone-gated Pareto beam construction and its variants",
    "hybrids": "KHEJRI with NSGA-II variation, KHEJRI + random search, PBC and PBC followed by a KHEJRI, NSGA-II or random-search phase",
    "controls": "NSGA-II with KHEJRI's pruning, seeds, archive and budget (strict controls and their ablations)",
    "baselines": "QCOEM-style search, plain NSGA-II, random search, heuristics",
    "competitors": "plant-inspired methods and MOEA/D",
    "khejri-variants": "v2, its ablations and every PBC variant",
    "core": "the eight methods of the QAISim runs",
    "all": "every method",
}


# Names under which the hybrids are also known; they resolve to the registry name.
ALIASES = {"khejri + nsga-ii": "NSGA-II matched", "pbc": "KHEJRI-PBC", "khejri phase + pbc": "KHEJRI-PBC + KHEJRI phase",
           "pbc + khejri phase": "KHEJRI-PBC + KHEJRI phase", "pbc + nsga-ii": "KHEJRI-PBC + NSGA-II phase",
           "pbc + random search": "KHEJRI-PBC + random search phase"}


def all_methods() -> List[str]:
    """Every method that can be run by name (registry order, then the competitors)."""
    return list(competitors.registry().keys())


def group_of(method: str) -> str:
    for g in ("khejri-v2", "khejri-ablations", "pbc", "controls", "baselines", "competitors"):
        if method in GROUPS[g]:
            return g
    return "-"


def _expand(token: str, universe: Sequence[str]) -> List[str]:
    t = token.strip()
    if not t:
        return []
    if t.startswith("@"):
        name = t[1:].lower()
        if name not in GROUPS:
            raise ValueError(f"unknown group {t!r}; groups: {', '.join('@' + g for g in GROUPS)}")
        return list(GROUPS[name])
    lower = {u.lower(): u for u in universe}
    if t.lower() in ALIASES:
        return [ALIASES[t.lower()]]
    if t.lower() in lower:
        return [lower[t.lower()]]
    if any(c in t for c in "*?["):
        hits = [u for u in universe if fnmatch.fnmatchcase(u.lower(), t.lower())]
        if not hits:
            raise ValueError(f"pattern {t!r} matches no method")
        return hits
    near = difflib.get_close_matches(t, universe, n=3, cutoff=0.5)
    raise ValueError(f"unknown method {t!r}" + (f"; did you mean {', '.join(repr(n) for n in near)}?" if near else ""))


def resolve(tokens: Optional[Iterable[str]], exclude: Optional[Iterable[str]] = None,
            default: Sequence[str] = ()) -> List[str]:
    """Expand tokens into a list of method names; `default` is used when no token is given."""
    universe = all_methods()
    flat: List[str] = []
    for t in tokens or ():
        flat += [x for x in str(t).split(",")]
    if not [t for t in flat if t.strip()]:
        flat = list(default)
    out: List[str] = []
    for t in flat:
        for m in _expand(t, universe):
            if m not in out:
                out.append(m)
    drop: List[str] = []
    for t in ",".join(exclude or ()).split(","):
        drop += _expand(t, universe) if t.strip() else []
    return [m for m in out if m not in drop]


def read_list(path: str) -> List[str]:
    """Tokens from a text file: one per line, blank lines and lines starting with # ignored."""
    with open(path) as fh:
        return [ln.strip() for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]


def catalogue() -> pd.DataFrame:
    """One row per method: group and the settings that distinguish it (for --list)."""
    spec = ex.method_table().set_index("method")
    rows = []
    for m in all_methods():
        r = dict(method=m, group=group_of(m))
        if m in spec.index:
            s = spec.loc[m]
            beam = s.get("beam", False)
            r.update(engine=("beam" if pd.notna(beam) and bool(beam) else str(s["engine"])),
                     rz=s["rz"], seeds=s["seeds"], restarts=s["restarts"])
        else:
            r.update(engine="competitor", rz="-", seeds="-", restarts=False)
        rows.append(r)
    return pd.DataFrame(rows)


def add_arguments(ap, default: Sequence[str] = ()) -> None:
    """The three options every command that chooses methods shares."""
    ap.add_argument("--methods", nargs="+", default=None, metavar="TOKEN",
                    help="methods, @groups or patterns, space or comma separated (see --list-methods); "
                         "default: " + ", ".join(default) if default else "methods, @groups or patterns")
    ap.add_argument("--exclude", nargs="+", default=None, metavar="TOKEN", help="methods to leave out")
    ap.add_argument("--methods-file", default=None, help="text file with one method, @group or pattern per line")
    ap.add_argument("--list-methods", action="store_true", help="print the methods and groups, then exit")


def from_args(a, default: Sequence[str] = ()) -> List[str]:
    """Resolve the shared options (after `add_arguments`); prints the catalogue and exits on --list-methods."""
    if a.list_methods:
        print_catalogue()
        raise SystemExit(0)
    tokens = list(a.methods or [])
    if a.methods_file:
        tokens += read_list(a.methods_file)
    try:
        return resolve(tokens, a.exclude, default)
    except ValueError as e:
        raise SystemExit(f"error: {e}")


def print_catalogue() -> None:
    print("groups (use as @name):")
    for g, ms in GROUPS.items():
        print(f"  @{g:<17} {len(ms):>2} methods  {DESCRIPTION.get(g, '')}")
    print("\nmethods:")
    with pd.option_context("display.width", 160, "display.max_rows", 200, "display.max_colwidth", 40):
        print(catalogue().to_string(index=False))
