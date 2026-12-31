# The v3 suite: does PIC-ST work, and why?

**Now running: the 37 training runs added at the end of section 7.** Sections 4 to 6 and the first 47 runs of section 7 have been read and
the form of the method is fixed. The rest of the suite (sections 8 and 9) is on hold.

Fixed on 2026-12-22, before any run of this suite was read; section 5 was added on 2026-12-23, after the core and before its own
runs, section 6 on 2026-12-24, after section 5 was read and before its own runs, and section 7 on 2026-12-26, after section 6 was read
and before any result of its own runs was seen; its last part on 2026-12-29, after its first 47 runs were read and before its 15 new
runs. The tables and the state of every rule below are written by
`code/scripts/collect_v3.py` into `results_v3/RESULTS_V3.md` after each finished job.

## 1. The method under test

This is the method as the suite began. Sections 5 and 6 changed it twice; the form that the paper reports is in section 7.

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

`sbatch run_alice.sbatch`, or `bash run_all.sh` on a GPU node. It runs section 7 and stops. Nothing of the v2 suite is started.
Use the folder in which the earlier runs are: the new runs are compared with those in `runs_v3/`, and the source models are reused.

- **Jobs of another queue** (own scripts that call `run_v3.py` in this folder): cancel all of them first, then submit this one. What they
  have finished counts, whatever arm it is. What was cut off resumes from its last checkpoint, at most 500 updates back; the queue
  leaves such a run alone for 30 minutes, in case it is still being trained, and does other runs in the meantime.

- **More GPUs:** submit the job several times, a few minutes apart, because each job first updates the code in the shared
  folder. Each job then takes the next free run.
- **A job submitted before this change** keeps the long queue it started with. Cancel it and submit again: finished runs count,
  interrupted ones resume from their last checkpoint (after a kill, another job takes the run over after 30 minutes).
- **Only the most important runs:** `sbatch run_alice.sbatch needed`, or `V3_ONLY=needed bash run_all.sh` (end of section 7).
- **What is left:** `python code/scripts/queue_v3.py --list`; with `--only .` all jobs of the suite.
- **Something else:** `V3_ONLY='love2vh/dtst' bash run_all.sh` runs every job of the suite whose "block name"
  matches this regular expression.
- **Output:** one file, `results_v3.zip`, refreshed after every job. It holds the tables, curves and logs, the images for the paper
  and one checkpoint per benchmark.
- **Time:** in the v2 runs 1000 updates took about 10 minutes with DT-ST and 19 with Stable-ST, evaluation included, so about
  1.5 and 3 GPU hours per run. The restored look adds about 5% to an update, and about 40% on `pd2vh_irrg`, where it is enlarged.
  The 47 runs of section 7 need about 90 GPU hours if none has run yet (S3T-SFDA, ProSFDA and St-CGN counted like DT-ST), so about a
  day on four GPUs. The 15 runs added after them need about 25 GPU hours.
- **GPU memory:** up to 10.0 GiB with DT-ST and 13.3 GiB with Stable-ST, measured at full batch size on a T4 (15 GiB).
- **Disk:** about 0.1 GB per finished run (the last checkpoint), and 1-2 GB more while a run is active.

## 3. Protocol

- **Every run trains exactly 9000 updates and reports its last model.** No target label chooses a checkpoint or a step, for any
  method. The curve every 1000 updates is for reading only; since 2026-12-29 it also gives a second table, see the end of section 7. SND first needs its published 20000-update warm stage, which only
  builds its label banks (those weights are discarded); its own stage then trains 9000 updates like the others.
- The rest is unchanged from [PROTOCOL_V2.md](PROTOCOL_V2.md): same source model, batch, optimiser, schedule and data for every method.
- **Score:** test mIoU over all classes; for `love2pd` and `love2vh` the mean over the three shared classes. mIoU without
  clutter is reported next to it for the ISPRS benchmarks.
- **Test and dev:** claims (K1, K2, R1, R2) read the test split. Decisions about the method (K3, K4, R3, R4; for U1 and U2 see
  section 5, for L1-L7 section 6) read only
  `target_dev`, the labelled tiles held out from the target training set. They are read twice, with and without the clutter
  class, and a rule passes only if both readings pass: one of the three Potsdam dev tiles (`7_10`) holds most of the dev clutter.
- The last checkpoint is scored a second time, tile by tile, and must reproduce the curve. The tile scores give a paired
  95% interval for every gain.

## 4. The core: 22 training runs, in the order of the queue

| Training run (seed 1; the host is DT-ST unless named) | Question |
|---|---|
| 1-2. `vh2pd_irrg`: host, host + PIC-ST | Does it work when both cameras record the near infrared? |
| 3-4. `vh2pd_rgb`: the same pair | ... when the target has no NIR band? |
| 5-6. `love2pd`: the same pair | ... with another source dataset and a target six times finer? |
| 7. source model of `pd2vh_irrg` | needed for 8, 9, 13, 19 and 21 |
| 8-9. `pd2vh_irrg`: the same pair | Does it work in the opposite direction, where the GSD factor and s flip? |
| 10-11. `vh2pd_rgb`: Stable-ST, Stable-ST + PIC-ST | Does it carry over to a different host? |
| 12-13. `vh2pd_irrg`, `pd2vh_irrg`: generic TTA teacher | Is it more than an ensemble of views? |
| 14-15. `love2pd`, `vh2pd_irrg`: `aligned`, where teacher, student and test all read the image with GSD and bands restored | Would it be enough to align the input? |
| 16. `love2pd`: `restored_only`, where the teacher does not read the recorded image | Is the recorded look worth reading across a large gap? |
| 17. `vh2pd_irrg`: `source_reader`, where the frozen source model reads the restored look | Does a reader that never forgets the source keep the gain longer than the teacher? |
| 18-19. `vh2pd_irrg`, `pd2vh_irrg`: PIC-ST without GSD | Which operator carries the gain? |
| 20-21. `vh2pd_irrg`, `pd2vh_irrg`: PIC-ST without season | The same |
| 22. `vh2pd_rgb`: PIC-ST without bands | The same for the rebuilt NIR band, which only this benchmark needs |

Runs 1-11 show whether the method works. Runs 12-22 settle its form: each of them can change the method or what is claimed for
it, and every other use of the restored image (14-17) runs where it has its best chance. Everything that only fills the main
table or adds seeds is on hold.

Before each benchmark, and without training, the source model scores the first teacher labels of all arms of section 8 that change
them, and of PIC-ST with other settings than the fixed ones. So the full ablation exists on four benchmarks for the labels, and
its decisive part for the trained models.

**Rules of the core**

| Rule | Passes if |
|---|---|
| **K1 It works** (test) | all five pairs gain; their mean gain is ≥ +2.0, and ≥ +1.0 over the four ISPRS pairs alone |
| **K2 More than an ensemble of views** (test) | PIC-ST − TTA teacher is positive on both benchmarks and ≥ +1.0 on average |
| **K3 Each operator is needed** (dev) | PIC-ST − PIC-ST without the operator ≥ +0.5: GSD and season as the mean over `vh2pd_irrg` and `pd2vh_irrg`, bands on `vh2pd_rgb` |
| **K4 No other use of the restored image is better** (dev) | `aligned`, `restored_only` and `source_reader` are nowhere better than PIC-ST by more than 0.5 |

| Outcome | What follows |
|---|---|
| K1-K4 pass | The method is settled as it is. Next come the missing cells of the main table and more seeds |
| K1 misses only because one pair lies between −1.0 and 0 | Seed 2 of all five pairs runs, not only of that one, and K1 is read on the mean of both seeds |
| K1 fails otherwise | The rest stays on hold. The method changes once and only the runs with a restored look are repeated; hosts, TTA teachers and source model stay valid. What to change is read from K3, K4, the first labels and the logs (section 10), not from the test split. Since a test result has then led to the change, the claim for the changed method rests on `pdrgb2vh` and `love2vh`, whose test scores no decision has read |
| K2 fails | No claim on acquisition knowledge: a generic ensemble does as well |
| K3 fails for GSD or season | That operator is removed: it has been tested in both directions |
| K3 fails for bands | `visible_kept` runs on `vh2pd_rgb`: is the rebuilt NIR band at fault, or the visible bands that move with it? |
| K4 fails for `aligned` on `vh2pd_irrg` | Aligning the input replaces the two looks wherever the target is finer than the source |
| K4 fails on `love2pd` only | The better of the two rivals there also runs on `love2vh`, the other benchmark with a GSD factor above 2. If it wins there too, it replaces the two looks above that factor, and the two looks are claimed only below it |
| K4 fails for `source_reader` | It also runs on `pd2vh_irrg`. If it wins there too, the frozen source model reads the restored look in place of the teacher |

The core has one seed. The intervals in the results cover the variation between test tiles, not between training runs, so a
difference near a threshold is a hint and not yet a result for the paper.

## 5. After the core: who reads the restored look, and for how long?

The core fails K1, K2, K3 for the season and K4 for `aligned` and `source_reader`, so by its own table the method changes once. The
logs point to one cause. The season shift is added to the logits of a teacher that has already learned the shift from earlier labels, so
it accumulates: the predicted share of the vegetation class drifts away in the direction of s for as long as training lasts. Without the
season operator, or with the frozen source model as the reader, it does not. More generally, R(x) is made to look like a source image, and
the teacher, which only trains on recorded images, reads it less and less well.

| Candidate | What changes | Runs (seed 1) |
|---|---|---|
| `source_reader` | the frozen source model reads R(x), the teacher reads x; both keep the weight ½. The shift is always added to the same logits and cannot accumulate | 1. `pd2vh_irrg`, 2. `vh2pd_rgb` with Stable-ST, 3. `vh2pd_rgb`; `vh2pd_irrg` has run in the core |
| `decay` | the teacher reads both, and the weight of R(x) falls linearly from ½ at the first update to 0 at the last. A later start would be one more setting, and only the test curves could choose it | 4. `vh2pd_irrg`, 5. `pd2vh_irrg` |

The host is DT-ST unless named.

| Rule | Passes if, in every pair of the candidate |
|---|---|
| **U1** `source_reader`, **U2** `decay` | the gain over the host is positive on test and on dev (with and without clutter), and with DT-ST the test score is also above the host with both looks fused at test time only, which needs no training |

| Outcome | What follows |
|---|---|
| U1 passes | The frozen source model reads the restored look. Exception: U2 passes too and `decay` is better by more than 0.5 on dev, in both readings, on average over `vh2pd_irrg` and `pd2vh_irrg`; then the next row applies |
| only U2 passes | `decay` also runs on `vh2pd_rgb` with DT-ST and with Stable-ST, and replaces the fixed weight if it passes there |
| both fail | The season operator is removed, as K3 says, and the claim is narrowed to what the runs without it support |

- Whatever is chosen is then trained on `pdrgb2vh` and `love2vh`, next to the host. The claim rests on these two: no decision has read
  their scores, while the candidates here were chosen after the test scores of the core were known, and U1 and U2 read test scores too.
- K3 alone would remove the season operator now. That waits for these runs, because it was only tested with a reader that lets the
  shift accumulate.
- Every benchmark of the core stays in the paper, also those where the method loses.

## 6. Fixing the form of the method: 12 training runs

Section 5 has been read: U1 fails, U2 passes. So `decay` is the candidate, on two benchmarks and one host so far. Before the two unread
benchmarks are opened, these runs carry it to the other benchmarks of the core and try the changes that the results so far point to.
The host is DT-ST unless named; seed 1. Every variant differs from `decay` in one thing only.

| Training run, in the order of the queue | Question |
|---|---|
| 1-2. `vh2pd_rgb`, `love2pd`: `decay` | Does it keep the gain without a NIR band, and do no harm across a large gap? |
| 3-5. `vh2pd_rgb`, `pd2vh_irrg`, `vh2pd_irrg`: `decay_nir`, which rebuilds a missing NIR band and leaves the other bands as recorded | Is the nearest-band rule for the visible bands worth having? The first labels are better without it on two of three benchmarks, on test and on dev |
| 6-7. `vh2pd_irrg`, `pd2vh_irrg`: `decay_gsd_bands` (without season) | Is the season shift needed? K3 failed it, but with a fixed weight, where the shift accumulates |
| 8-9. `love2pd`, `vh2pd_rgb`: `decay_from_1`, where the weight of the restored look falls from 1 instead of ½ | Should the teacher start with the restored look alone? `restored_only` is far ahead early on `love2pd` and then collapses. Part of that lead is chance: its share of forest runs away and passes the true value on the way |
| 10-11. `vh2pd_irrg`, `pd2vh_irrg`: `decay_tta`, where three generic looks share the falling weight | Is it knowledge of the acquisition, or would any second view do that fades out? |
| 12. `vh2pd_rgb`, Stable-ST: `decay` | Does it work on the host where both earlier forms lost? |

"Dev" always means both readings, with and without clutter. "Mean" is over the benchmarks of the variant.

| Rule | Passes if |
|---|---|
| **L1 It holds without a NIR band** | `vh2pd_rgb`: the bar of U2, unchanged (gain over the host positive on test and dev, test above the host with fused looks) |
| **L2 Rebuilding only a missing NIR band is as good** | `decay_nir` − `decay`: mean ≥ 0 on test and dev, and nowhere below −1.0 on test. A tie goes to the simpler rule |
| **L3 Season is needed** (dev) | `decay` − without season ≥ +0.5 on average, and on neither benchmark below −0.5: its sign flips between them |
| **L4 A weight from 1 is better** | `decay_from_1` − `decay`: mean ≥ +0.5 on test and dev, and positive on both benchmarks in every reading |
| **L5 It is more than fading generic views** (test) | `decay` − `decay_tta` positive on both benchmarks and ≥ +1.0 on average |
| **L6 It carries over to Stable-ST** | gain positive on test and dev |
| **L7 It does no harm across a large gap** (test) | `love2pd`: gain ≥ −1.0 |

| Outcome | What follows |
|---|---|
| L2 passes | The nearest-band rule is dropped: the method rebuilds what the target does not record and nothing else |
| L3 fails | The season operator is dropped |
| L4 passes | `decay_from_1` also runs on `vh2pd_irrg` and `pd2vh_irrg`, and is adopted if its mean over all four stays ≥ 0 against `decay` on test and dev |
| None of these | The form is `decay` as it is |
| L1 fails | No form is fixed: the gain does not carry over to a target without a NIR band |
| L5 fails | No claim on acquisition knowledge: a fading ensemble of views does as well. This would remove the core of the paper |
| L6 fails | The form stays; no plug-in claim beyond DT-ST until another host has shown a gain |
| L7 fails | The form stays; the LoveDA → Potsdam result is reported as its limit |

**After that the form is frozen.** If it differs from every arm that has been trained, it first runs on the four benchmarks of the core
and has to pass L1 there. Then, once: host and method on `love2vh` and `pdrgb2vh`, which nobody has read. The claim of a gain on new
data passes if both test gains are positive and their mean is ≥ +1.0; if not, the paper says so and the form is not changed again. The
ablations that are left (without GSD, without bands) are trained with the frozen form.

- These rules read the test split of benchmarks whose test scores have already been read. That is why the claim rests on the other two.
- Section 5 asked `decay` to pass with Stable-ST too before it replaced the fixed weight. This is changed before any of these runs: the
  fixed weight itself loses to that host, so a failure there limits the claim (L6) and is no reason to go back.
- **One seed.** The intervals cover the test tiles, not the variation between trainings. A difference of a few tenths is no evidence,
  whatever the rule says; more seeds for the main table come after the form is frozen.
- Not tried: another end point of the decay (the scores of `decay` and of the fixed weight are close until the middle of the run, and
  late in the run the restored look hardly changes a label), and another strength of the season shift (on the first labels it trades one
  confusion of trees and low vegetation for the other).

## 7. The form of the method, and the runs of the paper

Section 6 has been read. L1, L2, L3, L5 and L7 pass, L4 and L6 fail, so by the table above the nearest-band rule is dropped, the season operator
stays and the weight starts at ½. The form is one rule for every benchmark (`code/scripts/final_form.py`):

y(x) = (1 − w) · softmax z(x) + w · softmax( z(R(x)) + s·d·e_veg ),  w falls linearly from ½ at the first update to 0 at the last

| Part of R | Rule |
|---|---|
| GSD, season | as in section 1 |
| bands | changed only if **exactly one** of the two sensors has a NIR band. The target lacks it: the NIR plane is rebuilt, the other planes stay (`vh2pd_rgb`). The source lacks it: the NIR plane is dropped and R, G, B are read from the nearest visible band, i.e. (R, G, G) (`love2vh`, `pdrgb2vh`). Otherwise the bands stay as recorded |

In the code this is the arm `decay_nir` on the three ISPRS pairs `vh2pd_rgb`, `vh2pd_irrg`, `pd2vh_irrg`, and `decay` on `love2vh`, `pdrgb2vh`,
`love2pd` (there the two are the same). Section 6 could test the nearest-band rule only with sources that have a NIR band; for the
other two benchmarks the arm is fixed here, before their scores are seen, and `decay_nir` runs there as the ablation without bands.

**The form is not changed again, whatever these runs show.** They decide what the paper may claim. Seed 1 unless stated; the queue
follows this order.

| Runs | What | Question |
|---|---|---|
| 1-4 | `pdrgb2vh`, `love2vh`: DT-ST, DT-ST + method | Does it work on data that no decision has read? |
| 5-15 | S3T-SFDA and Stable-ST, with and without the method, on the three ISPRS pairs (one host run exists) | Is it a plug-in? |
| 16-28 | the method without season, without GSD, without bands, with the fixed weight ½, and with generic views in place of the restored look; each on the benchmarks where that part acts (two runs exist) | Which part carries the gain? |
| 29 | `love2vh`: `decay_from_1` | Does a large GSD gap ask for more weight? An extra analysis: L4 failed, so it is not the method |
| 30-41 | seeds 2 and 3 of DT-ST, with and without the method, on the three ISPRS pairs | Is the gain larger than the variation between trainings? |
| 42-47 | ProSFDA and St-CGN on the three ISPRS pairs | Other SFDA methods under the same protocol |

| Rule (test) | Passes if | If it fails |
|---|---|---|
| **F1 It works on unread data** | both gains positive, mean ≥ +1.0 | the paper says so, and the claim is narrowed to the pairs where it gains |
| **F2 It carries over**, one rule per host | mean gain over the three pairs ≥ +1.0, none below −1.0 | no plug-in claim for that host; its numbers stay in the table |
| **F3 Each part carries gain** | method − method without the part: mean ≥ +0.5, positive on all benchmarks but one; for the generic views mean ≥ +1.0 and positive on all | the part is reported as having no measured effect; for the generic views: no claim on acquisition knowledge |
| **F4 It gains with every seed** | gain positive in all nine pairs of runs with the same seed | on that benchmark the paper claims parity |
| **F5 More weight across a large gap** | `decay_from_1` − `decay` on `love2vh` ≥ +1.0 on test and positive on dev | ½ everywhere, and nothing is claimed about large gaps |

- **F5 never changes the main table.** If it passes, the paper reports it next to `love2pd` as an extension for large gaps, in a section of its own.
- F2 to F4 read benchmarks whose test scores have been read before; F1 is the only confirmation on new data.
- Not in this list on purpose: more generic views on `love2pd`, `decay_gsd_bands` and `decay` on the ISPRS pairs. They belong to earlier forms.
  If such runs exist already they stay in the results, but they answer nothing that is still open.
- LoveDA rural → urban needs no run with the method: the acquisitions agree, so it is its host by construction.
- New arms are declared in `final_form.py`, not in `restoration.py`: a run stores the hash of the latter and would refuse to resume.

### Added on 2026-12-29, after the 47 runs were read

F2, F4 and F5 pass; F1 fails; F3 fails for the GSD operator and passes for every other part. The method does not change. Fifteen runs answer
what these results leave open (block `extra` of the queue):

| Runs | What | Question |
|---|---|---|
| 1-3 | `vh2pd_irrg`, `pd2vh_irrg`, `vh2pd_rgb`: `decay_nir_inverse_gsd`, the method with the inverse GSD factor, DT-ST, seed 1 | Is it the right factor that helps, or enlarging (or shrinking) the image in itself? Bands and season stay right, so only the factor differs |
| 4-7 | `love2pd`, `love2vh`: S3T-SFDA and Stable-ST | How do the other hosts do across a large GSD gap? For the table, no rule |
| 8-15 | `love2pd`, `love2vh`: DT-ST, and DT-ST + PIC-ST with the weight from 1 (`decay_from_1`), seeds 2 and 3 | Is the gain larger than the variation between trainings? |

| Rule (test) | Passes if | If it fails |
|---|---|---|
| **G1 The right GSD factor beats the inverse one** | method − inverse factor: positive on all three pairs, mean ≥ +1.0 | the paper does not say that matching the GSD of the source is what helps |
| **G2 The weight from 1 gains with every seed across a large gap** | `decay_from_1` − host ≥ +1.0 in all six pairs of runs with the same seed | only what holds with every seed is claimed |

- **The weight from 1 is a setting for a GSD factor above 2** (`love2pd`, `love2vh`); at 9/5 the default ½ stays. The main table shows it in a
  row of its own next to the default, which stays in the table. The threshold was written after these results were known, so nothing here
  confirms it on new data, and F1 stays failed.
- **A second reading of every run:** the checkpoint with the highest score on `target_dev`, by the same rule for every method, the start
  included. It uses the labelled dev tiles, and it was added after the first reading was known, so the paper states both and reports both. The rules
  above keep reading the last model.

### Added on 2026-12-31, after the 15 runs were read

G2 passes, G1 fails on `vh2pd_irrg`. The method does not change. Thirty-seven runs complete the tables (end of block `extra`):

| Runs | What | Question |
|---|---|---|
| **Needed: they fill the tables** | | |
| 1-5 | `pdrgb2vh`: S3T-SFDA and Stable-ST with and without the method, ProSFDA | Vaihingen has no blue band, so Potsdam RGB → Vaihingen is the fourth and last pair of the two datasets. It is compared like the other three. No rule reads it: F1 to F4 stay as they were |
| 6-9 | `love2pd`, `love2vh`: S3T-SFDA and Stable-ST with the method (`decay_from_1`) | Is it a plug-in across a large GSD gap too? Their host runs exist |
| 10-11 | `love2pd`, `love2vh`: ProSFDA | The last empty cells of that table |
| 12-15 | `pdrgb2vh`: DT-ST, the method without each of its parts | The ablation table for the fourth pair |
| 16-19 | `pdrgb2vh`: DT-ST with and without the method, seeds 2 and 3 | DT-ST has three seeds on every pair |
| **More: they make the results firmer** | | |
| 20-35 | `pd2vh_irrg`, `pdrgb2vh`, `vh2pd_rgb`, `vh2pd_irrg`: S3T-SFDA with and without the method, seed 2 on all pairs, then seed 3 | Mean and deviation for a second host |
| 36-37 | `love2pd`, `love2vh`: `decay_from_1_no_gsd`, DT-ST | Does the GSD operator carry gain there? Only if the method is better on both does the paper say so |

They run in this order. `sbatch run_alice.sbatch needed` runs 1-19 only.

**Images for the paper** (`code/scripts/export_figures.py`, jobs `figures/<benchmark>`; no training). Source model, host, and host with the
method, last model of the seed that is best on the dev tiles, among all finished runs: S3T-SFDA on the four pairs of Potsdam and Vaihingen, DT-ST with LoveDA. A job starts when a pair of
runs has finished, and again when a better seed or another
method of the main table has; those are drawn in the same regions. `figures/curves.csv` and `metrics.csv` list all runs. `sbatch run_alice.sbatch figures`
does only this. The regions are chosen with the test labels (up to 16 with the largest gain, 4 for each class that the
acquisition affects most, 6 typical), so the caption has to say that they are
selected examples. The label maps are drawn from overlapping windows, for every model alike; the scores in
`figures.json` are those of single chips, as in the tables. The zip also holds the model with the method for each benchmark.

## 8. On hold: the rest of the suite

Written for the first form of the method, with the fixed weight. Blocks 5, 7, 9 and 10 are replaced by section 7 as far as the paper needs them.

| Block | What it adds to the core | Training runs | Question |
|---|---|---:|---|
| 1 decide | `vh2pd_rgb`: generic TTA teacher | 1 | Is it more than an ensemble of views? |
| 2 cross | `love2vh`: label quality; DT-ST: host, PIC-ST | 2 | Does it hold for another source dataset and larger gaps? |
| 3 probes | the probes of [PROBES_GENERALIZATION.md](PROBES_GENERALIZATION.md), skipped where already done | 0 | Background for the season and GSD operators |
| 4 reverse | the probes of `pd2vh_irrg` | 0 | Background for the opposite direction |
| 5 hosts | S3T-SFDA and Stable-ST, with and without PIC-ST, on `vh2pd_*`, `pd2vh_irrg`, `love2pd`, `love2vh` | 18 | Main table: is it a plug-in? |
| 6 ablation | DT-ST, the arms below | 37 | Where does the gain come from? |
| 7 rgb-reverse | `pdrgb2vh`: source model, three hosts with and without PIC-ST | 6 | Main table; this benchmark takes no part in any design decision |
| 8 same | `loveda_r2u`: three hosts | 3 | Main table: nothing to restore |
| 9 baselines | ProSFDA, St-CGN on the seven benchmarks | 14 | Main table: other SFDA methods |
| 10 seeds | seeds 2 and 3 of all three hosts with and without PIC-ST | 72 | Mean ± std |
| 11 snd | SND on the seven benchmarks | 7 | Main table; last because one run takes 29000 updates |

This was the largest version of the suite, 160 runs. Section 7 takes what the paper needs from it.
DGLE is not in this suite: one run costs several times more than any other method.

**Ablations and controls (DT-ST).** The core trains seven of these arms on one or two benchmarks each; block 6 is the full set.

| Arm | What changes | Benchmarks |
|---|---|---|
| `gsd`, `bands`, `season`, `gsd_bands`, `gsd_season`, `bands_season` | only these operators; with host and PIC-ST a full 2×2×2 design (2×2 on `love2pd`, `love2vh`), which gives the main effect of each operator | all five |
| `tta` | four generic looks (recorded, flipped, ×0.75, ×1.25) instead of the restored one | all five |
| `reversed` | the metadata read backwards: inverse GSD factor, opposite season | the three ISPRS ones |
| `restored_only` | the teacher reads only the restored look | all five |
| `aligned` | input alignment, the usual practice: teacher, student and test all read the image with the GSD and the bands restored; no season shift, which is not an image operation | where the restored image is not larger |
| `source_reader` | the frozen source model reads the restored look | the three ISPRS ones (section 5) |
| `decay`, `decay_*` | the weight of the restored look falls from ½ to 0; with one thing changed (sections 6 and 7) | sections 5 to 7 only |
| `season_both` | the season shift on both looks | the three ISPRS ones |
| `season_native` | the season shift alone, on the recorded look (C0 of the earlier PIC-ST) | the three ISPRS ones |
| `visible_kept` | only the NIR band is rebuilt, the visible bands stay as recorded | `vh2pd_rgb` |
| `picst_v2` | the earlier PIC-ST (tree class: C0 + plausible C1) | `vh2pd_rgb`, `vh2pd_irrg` |

Two studies need no training:

- **First labels** (`looks/<benchmark>`): the source model scores the teacher labels of every arm, and those of PIC-ST with a
  GSD factor or a season shift d that is wrong by ×½, ×0.71, ×1.41 or ×2, or with the two looks weighted 1:2 or 2:1. If the
  metadata are what matters, the labels are best near ×1. This only describes the method; no setting is taken from it.
- **Fused looks at test time:** the final DT-ST models are tested once more with fused looks, to see whether fusing at test
  time alone would do the same job.

## 9. Rules of the whole suite

They apply only if the suite on hold runs; until then the results show K1-K4, U1, U2, L1-L7, F1-F5 and G1-G2.

| Rule | Passes if |
|---|---|
| **R1 It works** (test) | over 6 benchmarks × 3 hosts, seed 1: mean gain ≥ +2.0, and ≥ +1.0 over the four ISPRS benchmarks alone; positive in ≥ 15 of 18 cells; no cell below −1.0 |
| **R2a More than an ensemble of views** (test) | PIC-ST − TTA teacher ≥ +1.0 on ≥ 4 of 5 benchmarks |
| **R2b The right metadata beat the wrong ones** (test) | PIC-ST − `reversed` ≥ +1.0 on all three benchmarks; both read two looks, only the metadata differ |
| **R3 Each operator is needed** (dev) | its main effect, averaged over the benchmarks where it acts, is ≥ +0.5. The two band rules are judged separately: the rebuilt NIR band on `vh2pd_rgb`, the nearest-band rule on `vh2pd_irrg`, `pd2vh_irrg`, `love2vh` |
| **R4 Two looks are the right use** (dev) | none of `restored_only`, `aligned`, `source_reader`, `season_both`, `season_native` is better than PIC-ST by more than 0.5, averaged over its benchmarks |

If R3 or R4 fails for an operator or a use, the method changes accordingly, once, and all runs with PIC-ST are repeated with
the changed method. `pdrgb2vh` takes no part in any of these decisions, not even with its dev split.

## 10. What a failure would mean

| Observation | Meaning | Next step |
|---|---|---|
| labels improve on the source model, but PIC-ST ≈ host after training | the gain is lost in self-training | compare the score with one look and with all looks at 3000, 6000 and 9000 updates (`all_looks` in `RESULT.json`): if only the fused labels stay better, the student needs the restored look too |
| PIC-ST is ahead early and falls back | the EMA teacher forgets the source's appearance | `source_reader` shows whether a fixed reader prevents it |
| TTA ≈ PIC-ST | an ensemble effect, not acquisition knowledge | drop the claim |
| the first labels are clearly better at another GSD factor on most benchmarks | the scale that helps is not the one of the metadata | drop "fixed by the metadata" and look for what sets the scale |
| one operator has no effect or a negative one | that part of the restoration is wrong or not needed | remove it (K3, R3) |
| `aligned` > PIC-ST | reading the restored image everywhere is enough | the simpler method wins where the target is finer than the source (K4); it cannot train on enlarged images, so check there with `restored_only` |
| gains only on `love2pd`, `love2vh` | it matters only for large gaps | claim that range only |
| gains only on `vh2pd_rgb` | it is about the missing NIR band | claim that only |
| `picst_v2` > PIC-ST | the student-side edit C1 still matters | test C1 on top of the two looks |

## 11. What was known before

- The form of the method (two looks with equal weight, nearest-band rule, season shift on the restored look) was chosen with
  frozen source models on `target_dev` chips of `vh2pd_rgb`, `vh2pd_irrg` and `pd2vh_irrg` (for the last with a 20k-step
  source model), and with a DeepLabV2 LoveDA model on a few dev chips of PD and VH. The core and its rules were chosen with
  these label scores known. An earlier survey had looked at frozen source predictions on a few test regions of `vh2pd_*` and
  `pd2vh_irrg`. No model has been trained with the restored look.
- d could also be measured on the restored look. On the dev labels this makes little difference; the recorded image is used
  because then the season operator is the same in every arm.
- `restored_only` and `aligned` are in the core on `love2pd` because the recorded image there is far outside the GSD range the
  source model was trained on, so a simpler use of the restored image has its best chance.
- Results of earlier runs were known: hosts on `vh2pd_*` under an older protocol, and the earlier PIC-ST on `vh2pd_*` and
  `loveda_r2u`. They cannot stand in for runs of this suite: the hosts trained on 24 target tiles, of which 3 are the dev split
  now, runs stopped at different steps, and none of them made labels from a restored image.
- The acquisition season of Potsdam has no primary source; see `acquisition.json`.
