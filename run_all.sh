#!/usr/bin/env bash
# What run_alice.sbatch runs: the 99 training runs that the paper needs, docs/EXPERIMENTS_V3.md, section 7
# (code/scripts/queue_v3.py). Keep runs_v3/: the new runs are compared with the earlier ones.
#   bash run_all.sh                                  on a GPU node, or: sbatch run_alice.sbatch
#   python code/scripts/queue_v3.py --list           these jobs and their state
#   V3_ONLY=needed bash run_all.sh                   only the 19 most important of the last 37 runs
#   V3_ONLY=figures bash run_all.sh                  no training: only what the figures need, from all finished runs
#   V3_ONLY='love2vh/dtst' bash run_all.sh           instead, every job of the suite whose "block name" matches
# Finished work is skipped and interrupted runs resume. Submit it several times (a few minutes apart) to use several GPUs:
# every job takes the next free run. results_v3.zip is refreshed after every job: send it.
# It writes runs_v3/, results_v3/, results_v3.zip, probes_v2/, two small benchmark folders in data/rs_bench_v2/benchmarks/
# (love2pd, love2vh) and the source models that are still missing in runs_v2/<benchmark>/source/. The v2 suite is
# run_suite_v2.sh (unchanged); nothing of it runs from here. BENCHMARKS, JOBS, SEEDS and HOURS are ignored.
set -o pipefail    # no -u: conda's (de)activate hooks read unset variables
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)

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

if [[ -n "$BENCHMARKS$JOBS$HOURS" || "${SEEDS:-1}" != 1 ]]; then
    echo 'note: BENCHMARKS, JOBS, SEEDS and HOURS are ignored (they belong to run_suite_v2.sh)'
fi
exec python -u code/scripts/queue_v3.py
