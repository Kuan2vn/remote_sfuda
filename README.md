# PIC-ST and SFDA baselines for remote-sensing segmentation (rs_bench_v2)

Internal copy for the authors. Source-free domain adaptation, SegFormer-B2, seven benchmarks.
**Current experiments: [docs/EXPERIMENTS_V3.md](docs/EXPERIMENTS_V3.md).** Method details: [docs/METHODS.md](docs/METHODS.md). Data and training: [docs/PROTOCOL_V2.md](docs/PROTOCOL_V2.md).
Needs Linux with one NVIDIA GPU and conda (Miniforge, Miniconda or Anaconda in the home folder, or a loaded conda module).

## 1. Setup (once)

```bash
bash setup.sh        # conda env "picst" (Python 3.11), requirements, ~12 GB data into ./data, public weights
```

- On Pascal GPUs (e.g. P100) use `TORCH_CUDA=cu126 bash setup.sh`: the default torch build (CUDA 12.8) does not support them.
- Data come from the Hugging Face dataset `kuan2/picst-rs-sfda-data` (no token while it is public; otherwise put `HF_TOKEN=hf_xxx` in `.env`).
- If Hugging Face is blocked by a firewall, copy the files to the machine some other way and run `python download_data.py --from-dir <folder>` (checksums are still verified).

## 2. Run

**The v3 suite (current).** `sbatch run_alice.sbatch` (edit `--account` and `--mail-user` in it once), or `bash run_all.sh` on a GPU node. The method is fixed; it now runs the 99 training runs that the paper needs ([docs/EXPERIMENTS_V3.md](docs/EXPERIMENTS_V3.md), section 7) and skips those that have already finished. Run it in the same folder: the new runs are compared with those in `runs_v3/`. If other jobs are training in that folder with a queue of their own, cancel them first; what they cut off is resumed. The rest of the suite is on hold.

- **Only the most important runs:** `sbatch run_alice.sbatch needed` (or `V3_ONLY=needed bash run_all.sh`) runs the 19 runs that fill the tables, writes the images below, and stops. Without `needed` these 19 come first and the others follow. In a copy of `run_alice.sbatch` older than 2026-12-31 the word is ignored: add the line `export V3_ONLY=needed` to its settings instead.
- **What the figures of the paper need** is collected by every submission from all finished runs in `runs_v3/`, old and new, and goes into `figures/` of `results_v3.zip` (400 to 500 MB: send a link, not an attachment): `curves.csv` and `metrics.csv` (every run), and for each benchmark label maps of the source model and of every finished method, with and without PIC-ST, in up to 16 regions where PIC-ST gains most, 4 for each class that the acquisition affects most (low vegetation and tree; road and forest with LoveDA) and 6 typical ones, plus the checkpoint of the best PIC-ST model in half precision. The images show the seed that is best on the dev tiles and are drawn again if a better one or another method finishes. `sbatch run_alice.sbatch figures` does only this, without training.
- **More GPUs:** submit it several times, a few minutes apart (each job first updates the code); every job takes the next free run.
- **Rerunning is safe:** finished runs are skipped, interrupted ones resume.
- **What is left:** `python code/scripts/queue_v3.py --list`. A job that was submitted while the queue was longer keeps its old list: cancel it and submit again.
- **Results:** send `results_v3.zip`, refreshed after every run. `results_v3/RESULTS_V3.md` holds the tables and the state of the rules fixed beforehand.
- The rs_bench_v2 suite below is paused; run_all.sh and run_alice.sbatch do not start it.

**The rs_bench_v2 suite (paused).** On one GPU machine, inside tmux:

```bash
bash run_suite_v2.sh      # finished jobs are skipped; rerun to resume an unfinished one
```

Options: `BENCHMARKS="vh2pd_irrg vh2pd_rgb"`, `JOBS="dtst picst"`, `SEEDS="2 3"`, `HOURS=40` (pause each run at its next evaluation after 40 h). To queue it through SLURM again, make the last line of `run_alice.sbatch` call `run_suite_v2.sh` instead of `run_all.sh`; submissions with `--export=ALL,BENCHMARKS=<name>` then run one benchmark each.

| Benchmark | Source → target | Source model |
|---|---|---|
| `vh2pd_irrg` | Vaihingen IRRG → Potsdam IRRG file | `data/source_40000.pth` |
| `vh2pd_rgb` | Vaihingen IRRG → Potsdam RGB | `data/source_40000.pth` |
| `pd2vh_irrg` | Potsdam IRRG file → Vaihingen IRRG | trained by job `source` |
| `pdrgb2vh` | Potsdam RGB → Vaihingen IRRG | trained by job `source` |
| `loveda_r2u` | LoveDA rural → urban | trained by job `source` |
| `love2pd`, `love2vh` (v3 only) | LoveDA rural → Potsdam RGB, Vaihingen IRRG | the one of `loveda_r2u` |

Jobs per benchmark (in order): `source`, `gate` (PIC-ST gate G), then the hosts with their main PIC-ST arms and the other baselines (`dtst`, `picst_tree`, `picst`, `stable_st`, `picst_tree_stable`, `picst_stable`, `s3t_sfda`, `picst_tree_s3t`, `picst_s3t`, `snd`, `prosfda`, `stcgn`, `dgle`), then the PIC-ST variants on all three hosts (`picst_veg*`, `picst_c0_tree*`, `picst_c0*`). PIC-ST job names are `picst[_<mode>][_<host>]`; see `docs/METHODS.md`. Gate arms (`picst`, `picst_c0*`) finish immediately as `not_applicable` when G enables no class. A single job:

```bash
python code/scripts/run_v2.py --job picst --benchmark vh2pd_irrg --seed 1
```

## 3. Results to send

The v3 suite: `results_v3.zip` (see section 2). The paused v2 suite:

```bash
python collect_results.py     # also run automatically after every job of run_suite_v2.sh
```

Send `results_v2.zip` (small; no checkpoints). `results_v2/summary.md` has one table per benchmark: test mIoU at the dev-selected checkpoint and at the last evaluation (mean ± std over seeds), and the status of every run.

The earlier single-benchmark release (`run.py`, `python download_data.py --set v1`) is kept for reference only.
