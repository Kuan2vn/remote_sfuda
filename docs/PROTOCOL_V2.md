# rs_bench_v2 protocol

Same rules for every method, including the baselines. Built by `code/scripts/prepare_benchmarks.py` from the
official archives (`code/configs/benchmarks.json`).

## Splits

| Benchmark | source train / val | target train (unlabelled) | target dev (labelled, selection only) | target test (reporting only) |
|---|---|---|---|---|
| `vh2pd_irrg`, `vh2pd_rgb` | VH 16 / 17 tiles (stride 256) | PD 21 train tiles | PD 3 train tiles (`5_11`, `7_10`, `7_7`) | PD 14 official test tiles |
| `pd2vh_irrg`, `pdrgb2vh` | PD 24 train / 14 test tiles | VH 13 train tiles (stride 256) | VH 3 train tiles (`1`, `15`, `30`) | VH 17 official test tiles |
| `loveda_r2u` | rural train / rural val | urban train minus dev | 15% of urban train images | urban val (677 images; the official test labels are not public) |

- Chips are 512 px. PD and the VH dev/test chips use stride 512; LoveDA images are cut into 4 chips.
- Dev tiles/images are chosen by a fixed rule, the first k by `sha256("<dataset>:<id>")`, and are removed from the target training pool.
- Target-train labels are never written to the target-train manifest.
- **Potsdam "IRRG":** the official `3_Ortho_IRRG` file stores (IR, G, B); Vaihingen stores (IR, R, G). Both are used as published.
- **Labels:** PD masks come from `5_Labels_all_noBoundary`, with tiles `4_12` and `6_7` taken from `5_Labels_for_participants_no_Boundary`, because their masks in the first archive contain off-palette colours. VH masks are the eroded complete ground truth.
- The VH source chips are pixel-identical to those used to train `source_40000.pth` (1046/1046 checked).

## Training and selection

- **Source models:** SegFormer-B2 / MLP-768, ImageNet MiT-B2, 40000 updates (batch 2 × 3 accumulation, AdamW 6e-5, decoder ×10). The last checkpoint is canonical; no target data are read.
- **Adaptation:**
  - batch 6, AdamW 2e-5 (decoder ×10, readout ×1);
  - linear warm-up of 1500 updates, then linear decay over a 32000-update horizon.
- **Evaluation:** every 1000 updates on dev and test.
- **Stopping and checkpoint selection, on dev mIoU only:**
  - stop after 2 evaluations without a strictly higher dev mIoU;
  - cap at 9000 updates; if the cap evaluation is a new dev peak, continue until the first decline;
  - hard maximum 30000 updates.
- **Report:** test mIoU (and per-class IoU) at the dev-selected checkpoint, and at the actual last evaluation. Several seeds are reported as mean ± std.
- **PIC-ST gate G:** decided once per benchmark from the source model on dev only (`code/scripts/picst_gate.py`). Rule: enable a vegetation class when its forecast dev gain is ≥ +1 mIoU, and the joint forecast must be ≥ the best single class. When no class passes, PIC-ST equals its host on that benchmark.
- **Gate-free PIC-ST arms** (`picst_tree*`, `picst_veg*`, `picst_c0_tree*`) fix the classes a priori and read no target labels; all arms are queued on all three hosts.
