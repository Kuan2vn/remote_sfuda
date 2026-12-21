# PIC-ST and SFDA baselines for remote-sensing segmentation (rs_bench_v2)

Internal copy for the authors. Source-free domain adaptation, SegFormer-B2, five benchmarks.
Method details: [docs/METHODS.md](docs/METHODS.md). Protocol: [docs/PROTOCOL_V2.md](docs/PROTOCOL_V2.md).
Needs Linux with one NVIDIA GPU and conda (Miniforge, Miniconda or Anaconda in the home folder, or a loaded conda module).

## 1. Setup (once)

```bash
bash setup.sh        # conda env "picst" (Python 3.11), requirements, ~12 GB data into ./data, public weights
```

- On Pascal GPUs (e.g. P100) use `TORCH_CUDA=cu126 bash setup.sh`: the default torch build (CUDA 12.8) does not support them.
- Data come from the Hugging Face dataset `kuan2/picst-rs-sfda-data` (no token while it is public; otherwise put `HF_TOKEN=hf_xxx` in `.env`).
- If Hugging Face is blocked by a firewall, copy the files to the machine some other way and run `python download_data.py --from-dir <folder>` (checksums are still verified).

## 2. Run

**Current queue (since 2026-12-22): the probes.** `sbatch run_alice.sbatch` (edit `--account` and `--mail-user` in it once), or `bash run_all.sh` on a GPU node, now runs only:

1. the inference-only probes of [docs/PROBES_GENERALIZATION.md](docs/PROBES_GENERALIZATION.md) that need no new model;
2. the one source model they still need (`pd2vh_irrg`, job `source`);
3. the remaining probes.

- **Results:** send `probes_v2.zip`, refreshed after step 1 and at the end.
- **Rerunning:** finished steps are skipped. A second job started while one runs exits at once.
- **The suite is paused:** run_all.sh and run_alice.sbatch do not start the rs_bench_v2 suite below.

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

Jobs per benchmark (in order): `source`, `gate` (PIC-ST gate G), then the hosts with their main PIC-ST arms and the other baselines (`dtst`, `picst_tree`, `picst`, `stable_st`, `picst_tree_stable`, `picst_stable`, `s3t_sfda`, `picst_tree_s3t`, `picst_s3t`, `snd`, `prosfda`, `stcgn`, `dgle`), then the PIC-ST variants on all three hosts (`picst_veg*`, `picst_c0_tree*`, `picst_c0*`). PIC-ST job names are `picst[_<mode>][_<host>]`; see `docs/METHODS.md`. Gate arms (`picst`, `picst_c0*`) finish immediately as `not_applicable` when G enables no class. A single job:

```bash
python code/scripts/run_v2.py --job picst --benchmark vh2pd_irrg --seed 1
```

## 3. Results to send

Probes: `probes_v2.zip` (see section 2). Suite:

```bash
python collect_results.py     # also run automatically after every job of run_suite_v2.sh
```

Send `results_v2.zip` (small; no checkpoints). `results_v2/summary.md` has one table per benchmark: test mIoU at the dev-selected checkpoint and at the last evaluation (mean ± std over seeds), and the status of every run.

The earlier single-benchmark release (`run.py`, `python download_data.py --set v1`) is kept for reference only.
