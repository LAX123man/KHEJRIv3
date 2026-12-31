# KHEJRI quantum task scheduler
<p align="justify">
KHEJRI is named after the khejri tree <em>Prosopis cineraria</em>, the characteristic tree of the Thar Desert, which has shallow lateral roots and a deep taproot and recovers from heavy lopping. <strong>KHEJRI</strong> is multipurpose tree renowned for its ecological resilience and ability to support diverse life forms in harsh environments. Similar to the tree's interconnected roots, trunk, and branches, KHEJRI employs a structured, multi-objective search strategy to explore and manage complex quantum cloud scheduling decisions. Just as the <strong>KHEJRI</strong> tree provides multiple ecological benefits, KHEJRI is designed as a versatile scheduling framework for resource-efficient and fidelity-aware quantum cloud task allocation.
</p>
Every command is run from the repository root as `python -m khejri <command> [options]`;
`python -m khejri` lists the commands and `python -m khejri <command> --help` gives the options of one.





## 1. Basics

### The problem

A cloud broker receives a batch of N quantum circuits and has M quantum processors (QNodes) to run
them on. Every circuit i arrives at time a<sub>i</sub>, needs q<sub>i</sub> qubits and s<sub>i</sub> shots; every QNode j has Q<sub>j</sub> qubits, executes C<sub>j</sub> layers per second and has an error rate e_j per layered gate. A **schedule** π assigns every circuit to one QNode with enough qubits (Q<sub>j</sub> ≥ q<sub>i</sub>); the queue model of the environment then decides when each circuit starts (σ<sub>i</sub>).

On QNode j, circuit i has L<sub>ij</sub> layers after transpilation, so

* execution time  t<sub>ij</sub> = L<sub>ij</sub> · s<sub>i</sub> / C<sub>j</sub>
* error exposure  λ<sub>ij</sub> = −L<sub>ij</sub> · ln(1 − e<sub>j</sub>), the negative logarithm of the probability that no layer fails

and a schedule is judged by three objectives, all minimised:

| objective | meaning |
|---|---|
| Z<sub>wait</sub> = Σ<sub>i</sub> (σ<sub>i</sub> − a<sub>i</sub>) | total waiting time in the queues |
| Z<sub>lat</sub> = Σ<sub>i</sub> t<sub>iπ(i)</sub> | total execution time |
| Z<sub>λ</sub> = (1/N) Σ<sub>i</sub> λ<sub>iπ(i)</sub> | mean error exposure |

<p align="justify">
Fast QNodes are often noisy and accurate ones are often busy, so no single schedule is best in all
three: the answer is a <strong>Pareto front</strong>, the set of schedules that no other schedule beats in every
objective. Fronts are compared by their <strong>hypervolume</strong> (HV): the volume of objective space they
dominate after scaling each objective to [0, 1], up to the reference point (1.1, 1.1, 1.1); larger is better, and the largest possible value is 1.331. From the front the broker deploys one schedule, by the <strong>ε rule</strong> (lowest error exposure among schedules whose waiting time is within ε = 0.25 of the front's range from the shortest) or by the <strong>AASF rule</strong> (the smallest achievement scalarising function with equal weights on the objectives scaled to the front's range, i.e. the schedule closest to the front's ideal point).
</p>


### Environments

| name | queue model |
|---|---|
| E1 | one serial queue: circuits run one after another in arrival order (as QAISim implements it) |
| E2 | one first-in-first-out queue per QNode |
| E3 | E2 with maintenance windows that block the start of a circuit |
| E3o | E3, but a circuit may not overlap a window at all |
| E4 | E2 with calibration drift: the error exposure grows with the time since the last calibration |

### The idea of KHEJRI: root zones
<div align="justify">
For circuit i, QNode k <strong>dominates</strong> QNode j when it is at least as fast and at least as accurate for that circuit (t<sub>ik</sub> ≤ t<sub>ij</sub> and λ<sub>ik</sub> ≤ λ<sub>ij</sub>, with one of them strictly smaller). The <strong>root zone</strong> R<sub>i</sub> is the set of feasible QNodes that no other feasible QNode dominates. Placing a circuit outside its root zone can never improve its own execution time or error, so KHEJRI searches only inside the root zones:

* under the serial queue (E1) this loses no Pareto-optimal schedule (Proposition 2 of the paper);
* under per-QNode queues (E2–E4) a dominated QNode can still be useful when the root-zone QNodes are
  busy, so dominated QNodes keep a small sampling weight η = 0.1 instead of being removed.

Example: if ibm_marrakesh is the most accurate device and ibm_torino the fastest, every slower and
noisier device is outside the root zone of a circuit, and the search space shrinks from M<sup>N</sup> to at most |R<sub>1</sub>| · |R<sub>2</sub>| ··· |R<sub>N</sub>| assignments.
</div>


### Words used in this repository

| term | meaning |
|---|---|
| QNode | one quantum processor of the fleet |
| fleet | the set of QNodes; any size, chosen with `--fleet` (section 4) |
| instance | one batch of circuits on one fleet (arrivals, qubits, shots, layer counts) |
| root zone (RZ) | the non-dominated feasible QNodes of a circuit |
| η (eta) | sampling weight of dominated QNodes in E2–E4 (0.1) |
| budget | number of evaluated schedules a search may use (1040 = 40 + 25 × 40) |
| KHEJRI | the evolutionary engine over the root zones |
| KHEJRI-PBC | the beam engine: Pareto beam construction gated by the root zones |
| NSGA-II matched | NSGA-II given exactly KHEJRI's root zones, seeds, archive and budget (the strict control) |
| QCOEM-like | an NSGA-II-based scheduler built after the QCOEM cloud scheduler, without pruning |

## 2. Architecture

![KHEJRI Architecture](khejri_architecture.png)

<p align="center"> 
<b>KHEJRI Architecture</b>
</p>

![KHEJRI Flowchart](KHEJRI_flowchart.png)

<p align="center"> 
<b>KHEJRI workflow</b>
</p>

KHEJRI works in two stages.

**Stage 1, root-zone pruning** (computed once per instance, costs no evaluations). For every circuit the feasible QNodes are found, their (t<sub>ij</sub>, λ<sub>ij</sub>) pairs are compared, and the non-dominated ones form the root zone. The result is a weight per circuit and QNode: 1 inside the root zone, η = 0.1 outside it in
E2–E4, 0 outside it in E1.

**Stage 2, a search engine over the reduced space**, one of two:

<div align="justify">

* **Beam engine (KHEJRI-PBC, the default).** Circuits are placed one at a time in arrival order. Every  partial schedule (state) in the beam is extended by each QNode of the circuit's root zone and by the earliest-starting QNode outside it; states that another state beats in every respect are dropped; the beam is cut back to K states by non-dominated sorting and crowding distance, with K chosen so that the work equals the budget. It needs the queue state of the environment and is deterministic.

* **Evolutionary engine (KHEJRI).** A population of 40 schedules, three of them heuristic seeds(fastest QNode, lowest-error QNode, earliest-finish list schedule), the others drawn with the root-zone weights. Three variation operators (SRF: crossover with biased mutation; TRE: crossover with archive segments; RB: objective-targeted moves) are chosen adaptively; NSGA-II survival keeps 40 parents; a partial restart replaces 30% of them after 5 generations without progress; an archive keeps up to 50 non-dominated schedules. It needs only a black-box evaluator of complete schedules.

</div>

Both engines return a Pareto front, and the decision rule picks the schedule to deploy.

**How the code is organised.** Each layer only uses the layers above it in this table.

| layer | modules of the `khejri` package | role |
|---|---|---|
| data | `fleet`, `instances`, `workload`, `qaisim_adapter` | fleets of any size, circuit batches (synthetic, transpiled, QAISim) |
| model | `envs` | the five environments and the vectorised evaluator of schedules |
| method | `pruning`, `beam`, `search`, `algorithm`, `plant`, `competitors`, `online` | root zones, the two engines, the competitors, batch-by-batch planning |
| experiment | `experiments`, `parallel`, `selection`, `compare` | method registry, one run per (instance, environment, method, seed), multicore grids, method selection, comparison tables |
| analysis | `indicators`, `stats`, `analysis` | hypervolume and other indicators, tests and effect sizes, tables |
| commands | `scripts/`, run as `python -m khejri <command>` | one command per experiment, check or analysis |

Data flow of the experiments:

```
data/ (device table, transpiled depths)
   └─> python -m khejri run_experiments | run_confirmatory | run_competitors | ...
          └─> results/*.csv, results_confirm/*.csv     (one row per run; fronts in *.pkl)
                 └─> python -m khejri analyse          -> results*/analysis/  (CSV tables, JSON numbers)
                 └─> python -m khejri figures          -> results/analysis/fig_*.pdf
```

## 3. Installation and tests

Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q tests            # or: python -m unittest discover -s tests -t .
```
<div align="justify">

`numba` compiles the hypervolume routine and the beam kernel on first use (a few seconds, cached
afterwards). The `qiskit` packages are needed only by the commands `build_device_data` and
`transpile_study`; the data they produce are part of the repository.

</div>

The three exhaustive checks of the propositions enumerate every assignment of small instances:

```bash
python -m khejri verify_prop1                       # Proposition 1: fastest-feasible assignment under the serial queue
python -m khejri verify_exactness --n 6 --instances 20   # Proposition 2: root-zone pruning loses no Pareto point in E1
python -m khejri verify_beam_exactness              # Proposition 3: the beam with state dominance is exact
```

## 4. Fleets and workloads

Every experiment can be run on any fleet. A fleet is chosen with `--fleet`:

| `--fleet` | fleet |
|---|---|
| `qaisim5` (default) | the five devices of the QAISim environment, with QAISim's CLOPS and EPLG (the fleet of the main experiments) |
| `ibm<M>`, e.g. `ibm6`, `ibm12`, `ibm24`, `ibm28` | the first M of the 28 IBM devices in `data/ibm_devices.csv` |
| `ibm:<name>,<name>,...`, e.g. `ibm:fez,torino,kyiv,kolkata` | named IBM devices |
| `ibm-random:<M>:<seed>` | M IBM devices drawn at random |
| `random:<M>:<seed>` | M synthetic devices with independent draws of width, speed and error |
| `csv:<path>` | your own fleet, a CSV with columns `name, qubits, clops, eplg, degree` |

<div align="justify">

`data/ibm_devices.csv` is built by `python -m khejri build_device_data` from the calibration snapshots of IBM devices that ship with `qiskit-ibm-runtime` (156-qubit Heron r2, 133-qubit Heron r1, 120-qubit Nighthawk, 127-qubit Eagle, 65-qubit Hummingbird and 27-qubit Falcon processors). For each device it records the number of qubits, the median error of the native two-qubit gate (used as e<sub>j</sub>), the layer rate C<sub>j</sub> = 1 / (median two-qubit gate duration + median sx duration) and the mean degree of the coupling map. C<sub>j</sub> is derived from gate durations, so it is not IBM's CLOPS benchmark; it is used for every device of these fleets alike.

</div>

`--workload` chooses the circuits:
<div align="justify">

* `synthetic` (default): the depth model of the paper, L<sub>ij</sub> = ℓ<sub>i</sub> [1 + 0.9 κ<sub>ij</sub> + 0.45 (3 − g<sub>j</sub>) κ<sub>ij</sub>] with κ<sub>ij</sub> = q<sub>i</sub> / Q<sub>j</sub>. With this model the ratio of execution times between two devices is nearly the same for every circuit, so all circuits of an instance share one root zone.
* `transpiled`: circuits drawn from the library in `data/transpiled_depths.csv` (99 circuits of   seven families, 4 to 50 qubits: GHZ, Bernstein–Vazirani, QFT, EfficientSU2, a linear hardware-  efficient ansatz, quantum volume and random circuits), with L<sub>ij</sub> the depth measured after Qiskit   transpilation on device j's coupling map. Routing overhead then differs between circuits and  devices, so root zones differ between circuits.

</div>

```bash
python -m khejri run_experiments main --fleet ibm12 --workload transpiled --out results_ibm12
python -m khejri run_confirmatory confirm --fleet random:10:0
python -m khejri compare run --methods KHEJRI KHEJRI-PBC @controls --fleet ibm16 --workload transpiled --out cmp_ibm16
```

## 5. Using the package

```python
from khejri.workload import Workload
from khejri.envs import E2, make_state
from khejri.search import Problem, KhejriConfig, run_khejri, epsilon_rule
from khejri.pruning import root_zones

inst = Workload("ibm12", "transpiled").instance(seed=0, n=100)   # 100 circuits on 12 IBM devices
print("root-zone size of the first circuits:", root_zones(inst).sum(axis=1)[:10])

state = make_state(inst, E2, seed=0)              # per-QNode queues
result = run_khejri(Problem(inst, state), KhejriConfig(budget=1040), seed=0)   # evolutionary engine

from khejri.algorithm import solve, deploy        # the same through the two-stage interface
res = solve(inst, state, engine="beam", budget=1040, seed=0)                   # beam engine (KHEJRI-PBC)
k = epsilon_rule(res.Zr, eps=0.25)                # schedule a broker would deploy
print("assignment:", res.X[k])
print("waiting per circuit, execution time, error exposure:", res.Zr[k] / [inst.n, 1, 1])
```

`Result.Zr` holds the raw objectives (total waiting time, total execution time, error exposure),
`Result.Zs` the scaled ones and `Result.X` the assignments (one QNode index per circuit).

<div align="justify">

**Model.** (See section 1.) Execution time t<sub>ij</sub> = L<sub>ij</sub> / C<sub>j</sub> · s<sub>i</sub> (s<sub>i</sub> shots); error exposure λ<sub>ij</sub> = −L<sub>ij</sub> ln(1 − e<sub>j</sub>), the negative logarithm of the success probability when every layer fails independently with probability e<sub>j</sub>. E1 serves circuits on one global server in arrival order; E2 keeps one FIFO queue per QNode; E3 adds maintenance windows that block starts (E3o: windows block any overlap); E4 scales the error exposure with the time since the last calibration.

**QAISim.** `khejri/qaisim_adapter.py` reads episodes of the QAISim environment as instances, and `python -m khejri run_qaisim` plans them with every method and executes the plans in QAISim. The folder that contains `qaisim/` is found by searching upwards from the working directory, or given with `--repo-root`. QAISim is not a dependency; run `python -m khejri check_qaisim` on your checkout first (the evaluator's waiting time must equal the environment's).

</div>

## 6. Files of the repository

```
khejri/                   the package
  fleet.py                QNode, Fleet, get_fleet(): QAISim, IBM-snapshot, random and CSV fleets of any size
  workload.py             --fleet / --workload options shared by every experiment script
  instances.py            Instance; synthetic generator; instances from transpiled depths or depth tables
  envs.py                 environments E1-E4, E3o; vectorised evaluator; constructive schedules
  pruning.py              root zones and sampling weights ('none', 'rz', 'placebo')
  search.py               NSGA-II machinery, archive, KHEJRI, NSGA-II / QCOEM-style search, random search, decision rules
  beam.py                 Pareto beam construction (KHEJRI-PBC); exact front of small instances
  algorithm.py            KHEJRI as two stages: solve() and deploy()
  indicators.py           scaling, exact 3-D hypervolume, archive truncation, IGD+, additive epsilon
  plant.py                plant-inspired methods (FOA, PA, IWO, APOA, ARFO, RTO, TPO) and MOEA/D
  competitors.py          registry entries for those competitors
  online.py               rolling-horizon planning in batches
  experiments.py          method registry, one (instance, environment) cell, result rows
  parallel.py             multicore grid runner (resumable with a cache)
  selection.py            method names, @groups and patterns for --methods
  compare.py              comparison tables of chosen methods; rule for the default variant
  analysis.py, stats.py   tests, effect sizes, equivalence, indicator robustness; Wilcoxon, Holm, A12, d_z, bootstrap, TOST
  __main__.py             the `python -m khejri <command>` entry point
  qaisim_adapter.py       QAISim episodes as instances; conformance check
  qaisim_bench.py         plan and execute QAISim episodes
scripts/                  one file per command (section 7); --help lists the options of each
  run_all.sh              every experiment, check and analysis in order
tests/                    unit tests (pytest or unittest)
data/                     ibm_devices.csv, transpiled_depths.csv (built by the build_device_data command)
```

Created when the commands are run (listed in `.gitignore`, never part of the repository):

```
results/                  experiments of the main comparison and its sensitivity studies
results_confirm/          experiments of the beam engine, competitors, variants and settings sweep
runs/                     date-and-time stamped copy of the output of every command, INDEX.csv, workbook
```

## 7. Reproducing the experiments
<div align="justify">

Run every command from the repository root. `bash scripts/run_all.sh` runs all of them in order, each through `python -m khejri khejri_run`, which copies its outputs to `runs/<date-time>_<name>/` and adds a line to `runs/INDEX.csv`; `python -m khejri collect_results` then writes one workbook with every result. Times are for two CPU cores.

</div>

| experiment | command | output |
|---|---|---|
| main comparison (13 methods, 10 instances, 5 environments, 10 seeds) | `python -m khejri run_experiments main` | `results/main.csv`, `results/main_fronts.pkl` |
| fleets of 6 to 24 devices (reviewer 2, comment 5) | `python -m khejri run_experiments fleets` (about 1 h) | `results/fleets.csv`, `results/fleets_rootzones.csv`, `results/fleets_devices.csv` |
| sensitivity to η | `python -m khejri run_experiments eta` | `results/eta.csv` |
| factorial and operator ablation | `python -m khejri run_experiments ablation` | `results/ablation.csv` |
| budgets and convergence | `python -m khejri run_experiments budget` | `results/budget.csv`, `results/convergence.csv` |
| published size of QCOEM | `python -m khejri run_experiments qcoem_orig` | `results/qcoem_orig.csv` |
| batch-by-batch planning | `python -m khejri run_experiments online` | `results/online.csv` |
| 30, 100 and 300 circuits | `python -m khejri run_experiments more_instances` | `results/more_instances.csv` |
| cost against N and M | `python -m khejri run_experiments complexity` and `scalability` | `results/complexity.csv`, `results/scalability.csv` |
| depth regimes of the QAISim fleet | `python -m khejri transpile_study`, then `python -m khejri run_experiments transpile` | `results/transpile_depths.csv`, `results/surrogate_validation.csv`, `results/transpile_sens.csv` |
| exhaustive check of pruning | `python -m khejri verify_exactness` | `results/exactness.csv` |
| the same on the 8- and 12-device IBM fleets | `python -m khejri verify_exactness --fleets ibm8 ibm12 --n 5 --instances 10 --out results/exactness_ibm.csv` | `results/exactness_ibm.csv` |
| beam engine on 30 held-out instances (18 methods, 6 seeds) | `python -m khejri run_confirmatory confirm` | `results_confirm/confirm.csv` |
| sizes, fleets, budget, depth library, online | `python -m khejri run_confirmatory sizes` (likewise `fleets`, `budget`, `library`, `online`) | `results_confirm/<name>.csv` |
| plant-inspired methods and MOEA/D | `python -m khejri run_competitors` | `results_confirm/competitors.csv` |
| every KHEJRI variant | `python -m khejri compare run --methods @khejri-variants @controls --from results_confirm/confirm.csv results_confirm/competitors.csv --out results_confirm/variants` | `results_confirm/variants/variants_*.csv` |
| settings of the evolutionary engine | `python -m khejri run_hyper` | `results_confirm/hyper_sensitivity.csv` |
| exactness of the beam | `python -m khejri verify_beam_exactness` | `results_confirm/beam_exactness.csv` |
| device and circuit data of the IBM fleets | `python -m khejri build_device_data` | `data/ibm_devices.csv`, `data/transpiled_depths.csv` |
| every analysis | `python -m khejri analyse` | `results/analysis/`, `results_confirm/analysis/` |
| independent recomputation of the tests | `python -m khejri validate_stats` | prints one line per test; all must be True |
| every figure | `python -m khejri figures` | `results/analysis/fig_*.pdf` |

<div align="justify">

Every experiment command accepts `--quick` (a small smoke run), `--workers N` (default: all cores), `--fleet` and `--workload`. Methods are chosen with `--methods`, `--exclude` and `--methods-file`(names, `@groups` or patterns; `python -m khejri compare list` prints them). Every option of a command is shown by `python -m khejri <command> --help`. Every command writes CSV, JSON, pickle or PDF files only.

**Seeds.** Instance k of an experiment uses seed k plus the offset of that experiment (main 0–9, fleets 300–309, confirmatory 7000–7029, see the protocol below), its environment draws use the same seed, and run s of a method uses seed s. Re-running a command reproduces its CSV with the same package versions.

**The paper's run.** The paper reports the authors' second complete run of 5 December 2026 (12 worker processes, WSL on Windows). It repeats the first complete run of that day result for result: every hypervolume, deployed objective and exactness check is identical, and only run times differ.

**Reproducibility across machines.** On one machine every command reproduces its CSV exactly. On another processor the last bits of some floating-point sums can differ, which changes how ties between equally good partial schedules are broken in the beam engine and, rarely, in the evolutionary engine. Comparing the run above with an independent run on a two-core Linux machine: every hypervolume in `results/` except `fleets.csv` was identical; in `results/fleets.csv` and in `results_confirm/`, where the beam engine is run, 3 to 28% of the runs differed, by at most 0.03 in hypervolume and by about 10<sup>-6</sup> on average, and no test result or conclusion changes. Run times depend on the machine.

**Fairness.** Every method receives the same instance, scaler, seeds and budget (1040 evaluations = 40 + 25 × 40). `Problem.evaluate` is the only way a search reads an objective vector, and it counts work in circuit placements; constructive searches are charged for the placements they simulate. `NSGA-II matched` receives KHEJRI's root-zone weights, heuristic seeds, archive and budget with textbook variation and no restarts. Heuristic seeds (fastest QNode, lowest-error QNode, earliest-finish list schedule) are given to KHEJRI, NSGA-II matched and NSGA-II seeded only; the unseeded searches start from random schedules.

**Confirmatory protocol of the beam engine.** The design of KHEJRI-PBC was chosen on development instances only (seeds 5000–5011, N = 100). The algorithm sources are hashed into `results_confirm/frozen_sources.json` when the first confirmatory experiment starts. Test data: seeds 7000–7029 (main), 7100–7399 (sizes), 7400–7409 (fleets), 7500–7509 (budget), 7600–7609 (library), 7700–7709 (online). Primary hypothesis H1: in E2, E3 and E4 the hypervolume of KHEJRI-PBC differs from that of NSGA-II matched at the same work (exact two-sided Wilcoxon over the 30 instance means, Holm over the three environments). Secondary: H2, KHEJRI-PBC against KHEJRI, NSGA-II seeded, QCOEM-like and QCOEM-like + RZ in E1–E4; H3, equivalence in E1 within 0.001 hypervolume (two one-sided tests); H4, against NSGA-II matched at twice the work (equal wall-clock time); H5, mechanism ablations (gate on all QNodes, hard root-zone gate, placebo root zone, state dominance, an added evolutionary phase). Superiority is claimed for an environment only if H1 holds there after Holm correction with a positive mean difference; a mechanism is credited with a gain only if its ablation is significant after Holm correction.

**Rule for the default variant** (`python -m khejri compare`). A variant in `@khejri-variants` replaces the reference as the default if (P1) its hypervolume is larger by more than the margin (0.1% by default, `--margin`), with Holm-adjusted p < 0.05, in at least three of E2, E3, E3o and E4; (P2) in E1 it is not smaller by more than the margin with p < 0.05; and (P3) its deployed waiting time is not significantly higher in any environment. Among qualifying variants the one with the largest mean hypervolume difference is chosen.

</div>

## 8. Output files

| file | content |
|---|---|
| `<experiment>.csv` | one row per run: `exp, instance, env, method, seed, hv, front, evals, seconds`, the schedule deployed by the ε rule (`eps_wait` per circuit, `eps_lat`, `eps_lam`) and by the AASF rule (`aasf_*`), the number of QNodes used by the ε schedule (`eps_devices`), the share of its circuits placed in their root zone (`eps_in_rz`), and the experiment's own columns (for example `fleet, devices, workload`) |
| `<experiment>_fronts.pkl` | raw objective vectors of every returned front and the instance and environment of every cell |
| `results/fleets_rootzones.csv` | per fleet and instance: devices, feasible and kept pairs, mean and largest root zone, distinct root zones, devices that appear in some root zone |
| `analysis/` | every test and summary table as CSV, `numbers.json` and `numbers2.json` (every number the paper quotes), figures as PDF |
| `runs/INDEX.csv` | one row per command run through `python -m khejri khejri_run`: time stamp, command, exit status, folder |

## 9. Scope

<div align="justify">

* The beam engine places circuits one at a time in the queue model, so it needs the queue state of the environment, not only a black-box objective.
* The error exposure is a model: it uses one error rate per device and ignores readout, idling and crosstalk errors. It was compared with noisy simulation (`python -m khejri transpile_study`), not with hardware.
* The QAISim episodes are read through the adapter and are not part of the shipped results, because the QAISim dataset is not distributed with this repository.
* The plant-inspired methods and MOEA/D are re-implemented from their published descriptions.
</div>
