#!/usr/bin/env bash
# Run the rs_bench_v2 suite one job after another (finished jobs are skipped, unfinished ones resume).
# Paused since 2026-12-22: this was run_all.sh, which now runs only the probes of docs/PROBES_GENERALIZATION.md, so
# neither run_all.sh nor run_alice.sbatch starts this file. To queue the suite again through SLURM, make the last
# line of run_alice.sbatch call run_suite_v2.sh instead of run_all.sh.
#   bash run_suite_v2.sh                                   # every benchmark in BENCHMARKS, seed 1
#   BENCHMARKS="vh2pd_irrg" bash run_suite_v2.sh           # one benchmark (submit several jobs to run them in parallel)
#   SEEDS="2 3" bash run_suite_v2.sh                       # more seeds of the same queue
#   JOBS="dtst picst" bash run_suite_v2.sh                 # a subset of the methods
#   HOURS=40 bash run_suite_v2.sh                          # pause each run safely after ~40 h (min 0.25); rerun to resume
# Run it inside tmux on a GPU node. results_v2.zip is refreshed after every job: send it.
set -o pipefail    # no -u: conda's (de)activate hooks read unset variables
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
benchmarks=${BENCHMARKS:-"vh2pd_irrg vh2pd_rgb pd2vh_irrg pdrgb2vh loveda_r2u"}
seeds=${SEEDS:-1}
# Order inside a benchmark: each host with its main PIC-ST arms (label-free tree, gate G), the other baselines,
# then the PIC-ST variants/ablations on all three hosts. Gate arms finish instantly when G enables no class.
main="dtst picst_tree picst stable_st picst_tree_stable picst_stable s3t_sfda picst_tree_s3t picst_s3t snd prosfda stcgn dgle"
variants="picst_veg picst_veg_stable picst_veg_s3t picst_c0_tree picst_c0_tree_stable picst_c0_tree_s3t picst_c0 picst_c0_stable picst_c0_s3t"
methods=${JOBS:-"$main $variants"}
hours=${HOURS:-1000000}

env_name=${CONDA_ENV:-picst}
if ! command -v conda >/dev/null 2>&1; then
    for hook in "$HOME/miniforge3/etc/profile.d/conda.sh" "$HOME/miniconda3/etc/profile.d/conda.sh" "$HOME/anaconda3/etc/profile.d/conda.sh" /opt/conda/etc/profile.d/conda.sh; do
        if [[ -f "$hook" ]]; then . "$hook"; break; fi
    done
fi
command -v conda >/dev/null 2>&1 || { echo 'conda not found (load the conda module first)' >&2; exit 1; }
eval "$(conda shell.bash hook)"
conda activate "$env_name" || { echo "conda env '$env_name' not found; run bash setup.sh first" >&2; exit 1; }
cd "$root"

# fail fast if this torch build cannot run on this GPU (e.g. the default CUDA 12.8 build on a Pascal P100)
python -c 'import torch; assert torch.cuda.is_available(), "no GPU visible"; torch.ones(4, device="cuda").sum().item(); print("GPU", torch.cuda.get_device_name(0), "torch", torch.__version__)' || {
    echo "torch cannot use this GPU. On Pascal GPUs (P100) reinstall torch with: TORCH_CUDA=cu126 bash setup.sh" >&2; exit 3; }
awk -v h="$hours" 'BEGIN { exit !(h >= 0.25) }' || { echo 'HOURS must be >= 0.25' >&2; exit 2; }

job() {  # job benchmark seed
    echo "== $(date '+%F %T') $1:$2 seed$3"
    python code/scripts/run_v2.py --job "$1" --benchmark "$2" --seed "$3" --hours "$hours" || echo "!! $1:$2 seed$3 failed (see runs_v2/$2/$1)"
    if [[ "${COLLECT:-1}" == 1 ]]; then python collect_results.py >/dev/null || true; fi
}

for seed in $seeds; do
    for b in $benchmarks; do
        job source "$b" 1     # no-op for the VH->PD benchmarks (they use data/source_40000.pth)
        job gate "$b" 1
        for m in $methods; do job "$m" "$b" "$seed"; done
    done
done
if [[ "${COLLECT:-1}" == 1 ]]; then python collect_results.py; fi
