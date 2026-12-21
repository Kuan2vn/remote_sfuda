#!/usr/bin/env bash
# The queue that run_alice.sbatch runs since 2026-12-22: only the inference-only probes of
# docs/PROBES_GENERALIZATION.md and the one source model they still need. The rs_bench_v2 suite that this file ran
# before is run_suite_v2.sh (unchanged); nothing of it runs from here.
#   bash run_all.sh      # on a GPU node, or: sbatch run_alice.sbatch. A rerun skips what is finished.
# 1. the probes that need no new model (VH->PD with data/source_40000.pth; LoveDA)  -> probes_v2.zip, send it
# 2. the v2 source model of pd2vh_irrg (job `source`, the registered 40k-step recipe; resumed if interrupted,
#    skipped when finished)
# 3. the PD->VH probes, including the decisive ea_pd2vh_irrg                         -> probes_v2.zip again, send it
# The probes write only probes_v2/ and probes_v2.zip; step 2 writes only runs_v2/pd2vh_irrg/source. BENCHMARKS,
# JOBS, SEEDS and HOURS from run_alice.sbatch are ignored. A second copy started while one runs exits at once.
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

data=${PROBES_DATA:-$root/data/rs_bench_v2}
runs=${PROBES_RUNS:-$root/runs_v2}
out=${PROBES_OUT:-$root/probes_v2}
mkdir -p "$out"
if command -v flock >/dev/null 2>&1; then
    exec 9>"$out/.lock"
    flock -n 9 || { echo 'run_all.sh is already running in this folder (another job); this one exits'; exit 0; }
else
    echo 'warning: flock not found; do not start two jobs in this folder at once' >&2
fi
if [[ -n "$BENCHMARKS$JOBS$HOURS" || "${SEEDS:-1}" != 1 ]]; then
    echo 'note: BENCHMARKS, JOBS, SEEDS and HOURS are ignored: this queue runs only the probes (the suite is run_suite_v2.sh)'
fi

source_of() {  # same rule as run_v2.py: the VH->PD benchmarks use data/source_40000.pth
    case $1 in
        vh2pd_*) if [[ -f "$data/../source_40000.pth" ]]; then echo "$data/../source_40000.pth"; else echo "$data/source_40000.pth"; fi ;;
        *) echo "$runs/$1/source/last.pth" ;;
    esac
}

probe() {  # probe <name> <benchmark> <script> [args...]
    local name=$1 bench=$2 script=$3; shift 3
    local src; src=$(source_of "$bench")
    if [[ -f "$out/$name/probe.json" || -f "$out/$name/residual.json" ]]; then echo "== $name already done"; return; fi
    if [[ ! -f "$src" ]]; then echo "== skip $name: no source model $src"; return; fi
    if [[ $bench != vh2pd_* ]] && ! grep -qs '"completed": *true' "$(dirname "$src")/source_training_report.json"; then
        echo "== skip $name: the source model of $bench has not finished its 40k steps"; return; fi
    echo "== $(date '+%F %T') $name"
    (cd "$root/code" && PYTHONPATH=. python -u "scripts/$script" --data-root "$data/benchmarks/$bench" --source "$src" \
        --output "$out/$name" "$@") > "$out/$name.log" 2>&1 && tail -n 3 "$out/$name.log" || echo "!! $name failed (see $out/$name.log)"
}

finish() {  # PROBES.md and probes_v2.zip (small: JSON, Markdown, logs; no checkpoints)
    (cd "$root/code" && python scripts/summarize_probes.py --probes "$out" > /dev/null) && echo "== summary: $out/PROBES.md"
    python -c "import shutil, sys; shutil.make_archive(sys.argv[1], 'zip', sys.argv[2], sys.argv[3])" \
        "$root/probes_v2" "$(dirname "$out")" "$(basename "$out")" && echo "== $(date '+%F %T') send $root/probes_v2.zip"
}

# 1. probes that need no new model. Sign s from the acquisition season: VH leaf-on, PD leaf-off, LoveDA the same.
probe ea_vh2pd_irrg vh2pd_irrg probe_acquisition.py --sign -1 --gate-json "$runs/vh2pd_irrg/gate/gate.json"
probe ea_vh2pd_rgb  vh2pd_rgb  probe_acquisition.py --sign -1 --gate-json "$runs/vh2pd_rgb/gate/gate.json"
probe ea_loveda_r2u loveda_r2u probe_acquisition.py --sign 0
probe eb_vh2pd_irrg_native vh2pd_irrg probe_acquisition.py --sign -1 --unit tiles --scale 1
probe eb_vh2pd_irrg_gsd    vh2pd_irrg probe_acquisition.py --sign -1 --unit tiles --scale 0.5555556
probe eb_vh2pd_rgb_native  vh2pd_rgb  probe_acquisition.py --sign -1 --unit tiles --scale 1
probe eb_vh2pd_rgb_gsd     vh2pd_rgb  probe_acquisition.py --sign -1 --unit tiles --scale 0.5555556
probe ed_loveda_r2u loveda_r2u probe_residual.py
finish

# 2. the source model of pd2vh_irrg, unless another job (e.g. one of the suite started before 2026-12-22) is
#    training it right now: its checkpoint is saved every 500 steps, so a change within 30 min means it is running.
src_run=$runs/pd2vh_irrg/source
if [[ -n "$(find "$src_run" -maxdepth 1 -name last.pth -mmin -30 2>/dev/null)" ]] \
        && ! grep -qs '"completed": *true' "$src_run/source_training_report.json"; then
    echo "== $src_run changed in the last 30 min: another job is training it, so this one does not"
else
    echo "== $(date '+%F %T') source model of pd2vh_irrg (40k steps; skipped if finished, resumed if interrupted)"
    python code/scripts/run_v2.py --job source --benchmark pd2vh_irrg --seed 1 --data "$data" --runs "$runs" \
        || echo "!! source pd2vh_irrg failed (see $src_run)"
fi

# 3. the PD->VH probes (PD leaf-off source, VH leaf-on target: s = +1); Vaihingen 9 cm -> Potsdam's 5 cm for E-B
probe ea_pd2vh_irrg pd2vh_irrg probe_acquisition.py --sign 1
probe eb_pd2vh_irrg_native pd2vh_irrg probe_acquisition.py --sign 1 --unit tiles --scale 1
probe eb_pd2vh_irrg_gsd    pd2vh_irrg probe_acquisition.py --sign 1 --unit tiles --scale 1.8
finish
