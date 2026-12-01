#!/bin/bash
# ALICE3: runs the rs_bench_v2 suite one job after another on one P100.  Usage, from the repository folder:
#   sbatch run_alice.sbatch
# One benchmark per submission (several submissions then run in parallel, one GPU each):
#   sbatch --export=ALL,BENCHMARKS=pd2vh_irrg run_alice.sbatch
# The first run also does the one-time setup. Resubmitting is safe: finished jobs are skipped, an unfinished one resumes.
# results_v2.zip is refreshed after every job: send it.

#SBATCH --job-name=picst_sfda
#SBATCH --account=MY_HPC_PROJECT
#SBATCH --mail-user=MY_EMAIL@le.ac.uk
#SBATCH --mail-type=END,FAIL
#SBATCH --gres=gpu:pascal:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=7-00:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --export=None

# ---------- edit here ----------
BENCHMARKS=${BENCHMARKS:-"vh2pd_irrg vh2pd_rgb pd2vh_irrg pdrgb2vh loveda_r2u"}   # run in this order
JOBS=${JOBS:-""}     # empty = every method (see run_all.sh); e.g. "dtst picst stable_st"
SEEDS=${SEEDS:-1}
TORCH_CUDA=cu126     # torch build for Pascal (P100) GPUs; also works on Ampere (A100)
# -------------------------------

cd "$SLURM_SUBMIT_DIR"

# One-time setup (conda env "picst" + rs_bench_v2 data + weights). If it fails (e.g. no internet on GPU nodes),
# run on the login node:  TORCH_CUDA=cu126 bash setup.sh && touch .setup_v2_done   and submit again.
if [[ ! -f .setup_v2_done ]]; then
    TORCH_CUDA=$TORCH_CUDA bash setup.sh && touch .setup_v2_done || exit 1
fi

BENCHMARKS=$BENCHMARKS JOBS=$JOBS SEEDS=$SEEDS bash run_all.sh
