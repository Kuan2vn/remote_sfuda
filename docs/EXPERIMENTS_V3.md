# The v3 suite: does PIC-ST work, and why?

**Now running: the core (section 4), 15 training runs.** The rest of the suite (sections 5 and 6) is on hold until the core has
been read.

Fixed on 2026-12-22, before any run of this suite was read. The tables and the state of every rule below are written by
`code/scripts/collect_v3.py` into `results_v3/RESULTS_V3.md` after each finished job.

## 1. The method under test

In self-training, the teacher labels an image that the source sensor would never have produced: another ground sampling
distance (GSD), other bands, another season. What differs is written in the metadata of the two datasets. PIC-ST lets the
teacher read every target image twice, **as it was recorded** and **as the source acquisition would have recorded the same
ground**, and averages the two class probabilities:

y(x) = ½ [ softmax z(x) + softmax( z(R(x)) + s·d·e_veg ) ]

| Operator of the restored look R | What it does | Fixed by |
|---|---|---|
| GSD | resamples the image by GSD_target / GSD_source | metadata |
| bands | reads every source band from the target band closest in wavelength; a missing NIR band is rebuilt as R + max(2G − R − B, 0) | metadata |
| season | leaves cannot be drawn into an image, so it shifts the vegetation logit by s·d. s = +1 for a leaf-on source and a leaf-off target, −1 for the opposite, 0 for the same season. d is the median drop of the model's own vegetation margin under a leaf-off edit, measured on the recorded image | s: metadata; d: estimated without labels, every 50 updates |

- The student only sees the recorded image. The final model reads the recorded image once, so testing costs nothing extra.
- There is no threshold, no weight and no view to choose. If the acquisitions agree (LoveDA rural → urban), there is no
  restored look and PIC-ST equals its host by construction.
- Code: `code/scripts/restoration.py`. What is known about each dataset, with sources: `code/configs/acquisition.json`.

| Benchmark | GSD factor | Source planes, read from the target | Season s |
|---|---|---|---|
| `vh2pd_rgb` VH (NIR,R,G) → PD (R,G,B) | 5/9 | (rebuilt NIR, R, G) | +1 |
| `vh2pd_irrg` VH (NIR,R,G) → PD (NIR,G,B) | 5/9 | (NIR, G, G) | +1 |
| `pd2vh_irrg` PD (NIR,G,B) → VH (NIR,R,G) | 9/5 | (NIR, G, G) | −1 |
| `pdrgb2vh` PD (R,G,B) → VH (NIR,R,G) | 9/5 | (R, G, G) | −1 |
| `love2pd` LoveDA rural (R,G,B) → PD (R,G,B) | 1/6 | same | +1 |
| `love2vh` LoveDA rural (R,G,B) → VH (NIR,R,G) | 3/10 | (R, G, G) | 0 |
| `loveda_r2u` LoveDA rural → urban | 1 | same | 0: PIC-ST is its host |

`love2pd` and `love2vh` are new. They are built from chips that are already in the data folder and reuse the LoveDA source
model (`code/scripts/prepare_cross.py`). The model keeps LoveDA's classes; the score is the mean IoU of the three classes
that both datasets share: building, road / impervious surface, forest / tree. Low vegetation counts as background. Car and
clutter have no counterpart in LoveDA and are ignored.

## 2. How to run

`sbatch run_alice.sbatch`, or `bash run_all.sh` on a GPU node. It runs the core and stops. Nothing of the v2 suite is started.

- **More GPUs:** submit the job several times, a few minutes apart, because each job first updates the code in the shared
  folder. Each job then takes the next free run.
- **A job submitted before this change** keeps the long queue it started with. Cancel it and submit again: finished runs count,
  interrupted ones resume from their last checkpoint (after a kill, another job takes the run over after 30 minutes).
- **What is left:** `python code/scripts/queue_v3.py --list`; with `--only .` also the jobs on hold.
- **Something else than the core:** `V3_ONLY='love2vh/dtst' bash run_all.sh` runs every job, on hold or not, whose "block name"
  matches this regular expression.
- **Output:** one file, `results_v3.zip`, refreshed after every job. It holds the tables, curves and logs, no checkpoints.
- **Time:** roughly 2-3 GPU hours per run on a P100, judging from the v2 runs, so 28-42 hours for the 14 adaptation runs of the
  core, plus one source model of 40000 updates (not timed on a P100). More GPUs shorten this.
- **Disk:** about 0.1 GB per finished run (the last checkpoint), and 1-2 GB more while a run is active.

## 3. Protocol

- **Every run trains exactly 9000 updates and reports its last model.** No target label chooses a checkpoint or a step, for any
  method. The curve every 1000 updates is for reading only. SND first needs its published 20000-update warm stage, which only
  builds its label banks (those weights are discarded); its own stage then trains 9000 updates like the others.
- The rest is unchanged from [PROTOCOL_V2.md](PROTOCOL_V2.md): same source model, batch, optimiser, schedule and data for every method.
- **Score:** test mIoU over all classes; for `love2pd` and `love2vh` the mean over the three shared classes. mIoU without
  clutter is reported next to it for the ISPRS benchmarks.
- **Test and dev:** claims (K1, K2, R1, R2) read the test split. Decisions about the method (K3, R3, R4) read only `target_dev`, the
  labelled tiles held out from the target training set. They are read twice, with and without the clutter class, and a rule
  passes only if both readings pass: one of the three Potsdam dev tiles (`7_10`) holds most of the dev clutter.
- The last checkpoint is scored a second time, tile by tile, and must reproduce the curve. The tile scores give a paired
  95% interval for every gain.

## 4. The core: 15 training runs, in the order of the queue

| Training run (seed 1) | Question |
|---|---|
| 1-2. `vh2pd_irrg`: DT-ST, DT-ST + PIC-ST | Does it work when both cameras record the near infrared? |
| 3-4. `vh2pd_rgb`: the same pair | ... when the target has no NIR band? |
| 5-6. `love2pd`: the same pair | ... with another source dataset and a target six times finer? |
| 7. `vh2pd_irrg`: DT-ST + generic TTA teacher | Is it more than an ensemble of views? |
| 8. source model of `pd2vh_irrg` | needed for 9-10 |
| 9-10. `pd2vh_irrg`: DT-ST, DT-ST + PIC-ST | Does it work in the opposite direction, where the GSD factor and s flip? |
| 11-12. `vh2pd_rgb`: Stable-ST, Stable-ST + PIC-ST | Does it carry over to a different host? |
| 13-14. `vh2pd_irrg`: DT-ST + PIC-ST without GSD, without season | Which operator carries the gain? |
| 15. `vh2pd_rgb`: DT-ST + PIC-ST without bands | The same for the rebuilt NIR band, which only this benchmark needs |

Before each benchmark, and without training, the source model scores the first teacher labels of all arms of section 5 that change
them, and of PIC-ST with a wrong GSD factor or season shift. So the full ablation exists on four benchmarks for the labels, and
its decisive part for the trained models.

**Rules of the core**

| Rule | Passes if |
|---|---|
| **K1 It works** (test) | all five pairs gain; their mean gain is ≥ +2.0, and ≥ +1.0 over the four ISPRS pairs alone |
| **K2 More than an ensemble of views** (test) | `vh2pd_irrg`: PIC-ST − TTA teacher ≥ +1.0 |
| **K3 Each operator is needed** (dev) | PIC-ST − PIC-ST without the operator ≥ +0.5: GSD and season on `vh2pd_irrg`, bands on `vh2pd_rgb` |

| Outcome | What follows |
|---|---|
| K1 and K2 pass | The method stays as it is. Next come the missing cells of the main table and more seeds |
| K1 misses only because one pair lies between −1.0 and 0 | Seed 2 of that pair decides |
| K1 fails otherwise | Nothing else runs. Section 7 says where to look. The method changes once and only the PIC-ST runs of the core are repeated; hosts, TTA teacher and source model stay valid. What to change is read from the first labels, the dev split and the logs, not from the test split |
| K1 passes, K2 fails | No claim on acquisition knowledge yet: the TTA teacher runs on `pd2vh_irrg` and `love2pd` first |
| K3 fails for GSD or season | That operator is tested on a second benchmark before it is removed |
| K3 fails for bands | `visible_kept` runs on `vh2pd_rgb`: is the rebuilt NIR band at fault, or the visible bands that move with it? |

The core has one seed. The intervals in the results cover the variation between test tiles, not between training runs, so a
difference near a threshold is a hint and not yet a result for the paper.

## 5. On hold: the rest of the suite

| Block | What it adds to the core | Training runs | Question |
|---|---|---:|---|
| 1 decide | `vh2pd_rgb`: generic TTA teacher | 1 | Is it more than an ensemble of views? |
| 2 cross | `love2vh`: label quality; DT-ST: host, PIC-ST | 2 | Does it hold for another source dataset and larger gaps? |
| 3 probes | the probes of [PROBES_GENERALIZATION.md](PROBES_GENERALIZATION.md), skipped where already done | 0 | Background for the season and GSD operators |
| 4 reverse | `pd2vh_irrg`: TTA teacher; its probes | 1 | The same controls in the opposite direction |
| 5 hosts | S3T-SFDA and Stable-ST, with and without PIC-ST, on `vh2pd_*`, `pd2vh_irrg`, `love2pd`, `love2vh` | 18 | Main table: is it a plug-in? |
| 6 ablation | DT-ST, the arms below | 45 | Where does the gain come from? |
| 7 rgb-reverse | `pdrgb2vh`: source model, three hosts with and without PIC-ST | 6 | Main table; this benchmark takes no part in any design decision |
| 8 same | `loveda_r2u`: three hosts | 3 | Main table: nothing to restore |
| 9 baselines | ProSFDA, St-CGN on the seven benchmarks | 14 | Main table: other SFDA methods |
| 10 seeds | seeds 2 and 3 of all three hosts with and without PIC-ST | 72 | Mean ± std |
| 11 snd | SND on the seven benchmarks | 7 | Main table; last because one run takes 29000 updates |

This is the largest version of the suite, 169 runs. How much of it is needed is decided after the core, before any of it runs.
DGLE is not in this suite: one run costs several times more than any other method.

**Ablations and controls (DT-ST).** The core trains four of these arms; block 6 is the full set.

| Arm | What changes | Benchmarks |
|---|---|---|
| `gsd`, `bands`, `season`, `gsd_bands`, `gsd_season`, `bands_season` | only these operators; with host and PIC-ST a full 2×2×2 design (2×2 on `love2pd`, `love2vh`), which gives the main effect of each operator | all five |
| `tta` | four generic looks (recorded, flipped, ×0.75, ×1.25) instead of the restored one | all five |
| `reversed` | the metadata read backwards: inverse GSD factor, opposite season | the three ISPRS ones |
| `restored_only` | the teacher reads only the restored look | all five |
| `aligned` | input alignment: teacher, student and test all read the restored image | where the restored image is not larger |
| `source_reader` | the frozen source model reads the restored look | the three ISPRS ones |
| `season_both` | the season shift on both looks | the three ISPRS ones |
| `season_native` | the season shift alone, on the recorded look (C0 of the earlier PIC-ST) | the three ISPRS ones |
| `visible_kept` | only the NIR band is rebuilt, the visible bands stay as recorded | `vh2pd_rgb` |
| `picst_v2` | the earlier PIC-ST (tree class: C0 + plausible C1) | `vh2pd_rgb`, `vh2pd_irrg` |

Two studies need no training:

- **First labels** (`looks/<benchmark>`): the source model scores the teacher labels of every arm, and those of PIC-ST with a
  GSD factor or a season shift d that is wrong by ×½, ×0.71, ×1.41 or ×2. If the metadata are what matters, the labels are best
  near ×1. This only describes the method; no setting is taken from it.
- **Fused looks at test time:** the final DT-ST models are tested once more with fused looks, to see whether fusing at test
  time alone would do the same job.

## 6. Rules of the whole suite

They apply once the suite goes on after the core; until then the results show only K1-K3.

| Rule | Passes if |
|---|---|
| **R1 It works** (test) | over 6 benchmarks × 3 hosts, seed 1: mean gain ≥ +2.0, and ≥ +1.0 over the four ISPRS benchmarks alone; positive in ≥ 15 of 18 cells; no cell below −1.0 |
| **R2a More than an ensemble of views** (test) | PIC-ST − TTA teacher ≥ +1.0 on ≥ 4 of 5 benchmarks |
| **R2b The right metadata beat the wrong ones** (test) | PIC-ST − `reversed` ≥ +1.0 on all three benchmarks; both read two looks, only the metadata differ |
| **R3 Each operator is needed** (dev) | its main effect, averaged over the benchmarks where it acts, is ≥ +0.5. The two band rules are judged separately: the rebuilt NIR band on `vh2pd_rgb`, the nearest-band rule on `vh2pd_irrg`, `pd2vh_irrg`, `love2vh` |
| **R4 Two looks are the right use** (dev) | none of `restored_only`, `aligned`, `source_reader`, `season_both`, `season_native` is better than PIC-ST by more than 0.5, averaged over its benchmarks |

If R3 or R4 fails for an operator or a use, the method changes accordingly, once, and all runs with PIC-ST are repeated with
the changed method. `pdrgb2vh` takes no part in any of these decisions, not even with its dev split.

## 7. What a failure would mean

| Observation | Meaning | Next step |
|---|---|---|
| labels improve on the source model, but PIC-ST ≈ host after training | the gain is lost in self-training | compare the score with one look and with all looks at 3000, 6000 and 9000 updates (`all_looks` in `RESULT.json`): if only the fused labels stay better, the student needs the restored look too |
| PIC-ST is ahead early and falls back | the EMA teacher forgets the source's appearance | `source_reader` shows whether a fixed reader prevents it |
| TTA ≈ PIC-ST | an ensemble effect, not acquisition knowledge | drop the claim |
| the first labels are clearly better at another GSD factor on most benchmarks | the scale that helps is not the one of the metadata | drop "fixed by the metadata" and look for what sets the scale |
| one operator has no effect or a negative one | that part of the restoration is wrong or not needed | remove it once a second benchmark agrees (K3, R3) |
| `aligned` > PIC-ST | reading the restored image everywhere is enough | the simpler method wins where the target is finer than the source; it cannot train on enlarged images, so check there with `restored_only` |
| gains only on `love2pd`, `love2vh` | it matters only for large gaps | claim that range only |
| gains only on `vh2pd_rgb` | it is about the missing NIR band | claim that only |
| `picst_v2` > PIC-ST | the student-side edit C1 still matters | test C1 on top of the two looks |

## 8. What was known before

- The form of the method (two looks with equal weight, nearest-band rule, season shift on the restored look) was chosen with
  frozen source models on `target_dev` chips of `vh2pd_rgb`, `vh2pd_irrg` and `pd2vh_irrg` (for the last with a 20k-step
  source model), and with a DeepLabV2 LoveDA model on a few dev chips of PD and VH. The core and its rules were chosen with
  these label scores known. An earlier survey had looked at frozen source predictions on a few test regions of `vh2pd_*` and
  `pd2vh_irrg`. No model has been trained with the restored look.
- d could also be measured on the restored look. On the dev labels this makes little difference; the recorded image is used
  because then the season operator is the same in every arm of the 2×2×2 design (only `aligned`, which never reads the
  recorded image, measures d on the restored one).
- Results of the v2 suite (hosts and the earlier PIC-ST on `vh2pd_*` and `loveda_r2u`) were known.
- The acquisition season of Potsdam has no primary source; see `acquisition.json`.
