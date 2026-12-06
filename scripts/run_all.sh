#!/bin/bash
# Every experiment, check and analysis of the paper, each run through the khejri_run command so that its
# outputs are also kept under runs/<date-time>_<name>/. Takes several hours on two cores.
#   bash scripts/run_all.sh [workers]          (workers: 0 = all cores, the default)
cd "$(dirname "$0")/.." || exit 1
W=${1:-0}
K="python3 -m khejri"
R="$K khejri_run --"
set -x
$R python3 -m pytest -q tests -p no:cacheprovider
# device and circuit data of the IBM fleets (needs qiskit; the files are in the repository)
$R $K build_device_data
# main comparison and its sensitivity studies (results/)
for e in main fleets eta budget qcoem_orig online complexity more_instances ablation scalability; do
  $R $K run_experiments $e --workers $W
done
$R $K transpile_study
$R $K run_experiments transpile --workers $W
$R $K verify_prop1
$R $K verify_exactness
$R $K verify_exactness --fleets ibm8 ibm12 --n 5 --instances 10 --out results/exactness_ibm.csv
# beam engine, competitors, variants and settings (results_confirm/)
for e in confirm fleets online library budget sizes; do
  $R $K run_confirmatory $e --workers $W
done
$R $K run_competitors --workers $W
$R $K verify_beam_exactness
$R $K compare run --methods @khejri-variants @controls --from results_confirm/confirm.csv results_confirm/competitors.csv --out results_confirm/variants --workers $W
$R $K run_hyper --workers $W
# analyses, checks and figures
$R $K analyse
$R $K validate_stats
$R $K figures
$K collect_results
