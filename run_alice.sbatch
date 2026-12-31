#!/bin/bash
# ALICE3: runs run_all.sh on one P100, i.e. the queue of docs/EXPERIMENTS_V3.md, section 7; the rs_bench_v2 suite
# (run_suite_v2.sh) is paused.
# Usage, from the repository folder:
#   sbatch run_alice.sbatch            every run that is left, the most important ones first
#   sbatch run_alice.sbatch needed     only the most important ones (19 runs)
#   sbatch run_alice.sbatch figures    no training: only collect what the figures need from all finished runs, old and new
# Each run first updates the code from GitHub (git pull; this file is kept), then does the one-time setup if needed.
# Resubmitting is safe: finished runs are skipped and interrupted ones resume. Several jobs may run at the same time (submit
# them a few minutes apart): each takes the next free run. results_v3.zip is refreshed after every run: send it.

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
# BENCHMARKS, JOBS and SEEDS apply only to the paused suite (run_suite_v2.sh); run_all.sh ignores them.
# To run other jobs than these: export V3_ONLY='love2vh/dtst'  (a regular expression on "block name").
BENCHMARKS=${BENCHMARKS:-"vh2pd_irrg vh2pd_rgb pd2vh_irrg pdrgb2vh loveda_r2u"}   # run in this order
JOBS=${JOBS:-""}     # empty = every method (see run_suite_v2.sh); e.g. "dtst picst stable_st"
SEEDS=${SEEDS:-1}
TORCH_CUDA=cu126     # torch build for Pascal (P100) GPUs; also works on Ampere (A100)
# -------------------------------
if [[ -n "$1" ]]; then export V3_ONLY=$1; fi   # sbatch run_alice.sbatch needed

cd "$SLURM_SUBMIT_DIR"

# Update the code to the latest version on GitHub (main). This file is kept as it is (account, e-mail, settings);
# any other local edit is stashed first (see `git stash list`). Runs and data are not tracked, so they are untouched.
keep=$(mktemp); cp run_alice.sbatch "$keep"
git checkout -q -- run_alice.sbatch 2>/dev/null
if ! git diff --quiet || ! git diff --cached --quiet; then
    git stash push -q -m "auto-stash by run_alice.sbatch $(date '+%F %T')" && echo "Local code edits stashed (git stash list)"
fi
if git pull -q --ff-only origin main; then
    echo "Code updated to $(git log -1 --format='%h %s')"
else
    echo "git pull failed; using the code already here ($(git log -1 --format=%h))" >&2
fi
cp "$keep" run_alice.sbatch; rm -f "$keep"
[[ -f code/scripts/run_v2.py ]] || { echo 'This folder does not have the rs_bench_v2 code; git pull is needed' >&2; exit 1; }

# One-time setup (conda env "picst" + rs_bench_v2 data + weights). If it fails (e.g. no internet on GPU nodes),
# run on the login node:  TORCH_CUDA=cu126 bash setup.sh && touch .setup_v2_done   and submit again.
if [[ ! -f .setup_v2_done ]]; then
    TORCH_CUDA=$TORCH_CUDA bash setup.sh && touch .setup_v2_done || exit 1
fi

BENCHMARKS=$BENCHMARKS JOBS=$JOBS SEEDS=$SEEDS bash run_all.sh
