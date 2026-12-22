# Probes for generalising PIC-ST (inference only)

> Update 2026-12-22: these probes are on hold. They are block 3 (the PD→VH ones part of block 4) of the v3 suite, of which only
> the core runs now; see [EXPERIMENTS_V3.md](EXPERIMENTS_V3.md). `V3_ONLY='probe/' bash run_all.sh` would run them; finished
> ones are skipped. Results that exist come back in `results_v3.zip` instead of `probes_v2.zip`. The commands, decision rules
> and estimator below are unchanged.

Fixed on 2026-12-21, before any probe was run. Every decision below follows mechanically from `PROBES.md`, which
`code/scripts/summarize_probes.py` writes. The probes train nothing; labels are used only for scoring. The one model
they still need, the v2 source model of `pd2vh_irrg`, is trained by its registered recipe.

## 1. How to run (ALICE)

`sbatch run_alice.sbatch`, with your usual copy of the file (account and e-mail set). It updates the code from GitHub,
then runs `run_all.sh`, which since 2026-12-22 runs only this queue:

1. **Probes that need no new model.**
   - VH→PD: `data/source_40000.pth`.
   - LoveDA: `runs_v2/loveda_r2u/source/last.pth`, which exists, since its gate has run.
   - Then `probes_v2.zip` is written: please send it.
2. **The v2 source model of `pd2vh_irrg`.**
   - Job `source`: the registered 40k-step recipe, the same job the suite would run first.
   - It resumes if interrupted and is skipped when finished. We have no P100 timing for it.
3. **The PD→VH probes**, including the decisive `ea_pd2vh_irrg`. Then `probes_v2.zip` is written again: please send it.

Resubmitting is safe: finished probes and the finished source model are skipped. `pdrgb2vh` is not in the queue,
because its probe would only be reported (§2) and does not justify training another source model.

**Safety.**
- **What it reads:** `data/`, the source models and `runs_v2/vh2pd_*/gate/gate.json`.
- **What it writes:**
  - the probes write only `probes_v2/` and `probes_v2.zip`, outside `runs_v2/`, so `collect_results.py` and `results_v2.zip` are unaffected;
  - step 2 writes only `runs_v2/pd2vh_irrg/source/`.
- **One job at a time:** a second job started while one runs exits at once (lock `probes_v2/.lock`).
- **No double training:** step 2 is skipped when the source checkpoint changed in the last 30 minutes, meaning another job is training it.
- **Running suite jobs are not stopped:** jobs of the suite started before 2026-12-22 keep their old queue until they end. Cancel them if only the probes should run.

**Cost.** Steps 1 and 3: a few GPU-hours on one P100. This is a planning estimate, not a measurement; a CPU smoke test
on one Vaihingen tile took 0.4 min. Step 2: one 40k-step source training.

## 2. The probes

| Name | Question | Model, data | Settings |
|---|---|---|---|
| `ea_vh2pd_irrg`, `ea_vh2pd_rgb` | Is the existing estimate specific to leaf-off? Sanity check: it must reproduce gate G's δ̂ | VH source on PD | s = −1, 512 px chips |
| `ea_pd2vh_irrg` | **Does the leaf-off estimate work in the new direction?** (proposal 1) | PD source on VH | s = +1, chips |
| (`ea_pdrgb2vh`) | Not in the queue: it would only be reported, as the band mismatch dominates | PD RGB source on VH | s = +1, chips |
| `ea_loveda_r2u` | No-harm check: the method abstains | LoveDA source | s = 0, chips |
| `eb_<benchmark>_native`, `eb_<benchmark>_gsd` | Is the tree gap a ground-sample-distance effect? (vh2pd_irrg, vh2pd_rgb, pd2vh_irrg) | as above | whole tiles; scale 1 and 5/9 (PD to 9 cm) or 9/5 (VH to 5 cm) |
| `ed_loveda_r2u` | Can the source features separate the pixels that background absorbs? (proposal 2) | LoveDA source | absorber = background |

## 3. Estimator (E-A, E-B)

The vegetation class c is tree (ISPRS) or forest (LoveDA). Its margin is m = z_c − max_{k≠c} z_k. The ground classes are those of gate G.

- **D** is the median change of m under the leaf-off edit x' = μ_ground + 0.5 (x − μ_c), on the model's own c pixels. Gate G's δ̂ equals −D.
- **D_rand** is the same edit magnitude applied in a random spectral direction. This is the control.
- **Δ = s · D.** The sign s comes from the acquisition season:
  - s = +1 when the edit moves the target toward the source's state (source leaf-off, target leaf-on);
  - s = −1 when the edit moves it away (source leaf-on, target leaf-off);
  - s = 0 when both domains share the same state.
- **π\*** is the share of probe pixels with m + Δ > 0. **π_rand** is the same with s · D_rand.
- **The offset on logit c** is b = −Q_{1−π}(m), clipped between 0 and Δ. A positive b is a floor; a negative b is a ceiling.
  On the frozen source model, with π\* and b taken from the same margins, b equals Δ up to quantile discretisation.
  The `restore` score is therefore gate G's test-time check (+Δ on logit c), made on the test split.

The edit moves the c pixels both toward leaf-off and toward the ground classes. From a leaf-on source (VH→PD) both
lower the margin. From a leaf-off source (PD→VH) they act in opposite directions, so the sign of D there is itself
the test: if the ground effect wins, Δ has the wrong sign and A2 fails, which is the right verdict for this operator.

The estimate is computed twice:
- on `target_train`, which is the deployment estimate and gives the offsets. It uses gate G's chip sample when
  `--gate-json` is given (VH→PD, for S1); otherwise the chips are spread evenly over the whole split;
- on an evenly spread sample of `target_eval`, to compare it with the true mass on the same pixels.
  Its labels are used only to drop ignore pixels and to count the true mass.

**Where the signs come from.**
- **Vaihingen:** flown on 24 July and 6 August 2008 (DGPF camera test, Cramer 2010), so leaf-on.
- **Potsdam:** no primary source we found states the date. Secondary sources describe it as leaf-off or autumn.
  Our internal diagnosis (true bands, 2026-11-03) agrees: in median NDVI, Potsdam trees are less green than its low
  vegetation, the reverse of Vaihingen.
- **LoveDA:** the median forest greenness (GRVI) of rural and urban images is practically equal, so s = 0. Equal
  medians are a weak check.

## 4. Decision rules

### E-A, on `ea_pd2vh_irrg`

Definitions:
- q is the source argmax mass of c.
- π_GT is the true mass on the same pixels.
- closure(π) = 1 − |log(π/π_GT)| / |log(q/π_GT)|.

Rules:
- **A1 (gap):** the source's c pred/GT on `target_eval` lies outside [0.8, 1.25].
- **A2 (estimate):** closure(π\*) ≥ 0.5 on the `target_eval` sample.
- **A3 (specific):** A2 holds, and closure(π\*) ≥ 2 · max(closure(π_rand), 0).
- **A4 (test-time gain), reported only:** test mIoU with the restore offset minus test mIoU at offset 0. The offset is estimated on `target_train` only.
  - It is not a criterion. On VH→PD the same check, made by gate G on the dev split, lowered dev mIoU on both benchmarks.
  - Yet every v2 arm that compensates tree during training raised test mIoU there.
  - So a test-time gain does not predict the training effect; only E-T1 measures that.

Outcomes:
- **GO** (A1–A3 hold): implement the signed floor and run E-T1 (§5).
- **NO GAP** (A1 fails): PD→VH stays a no-harm check, and generality must come from a second seasonal dataset.
- **RETHINK** (A1 holds, but A2 or A3 fails).

Also reported:
- **On `ea_vh2pd_*`, rule A3:** if it fails on both IRRG and RGB, a random edit of the same size explains the existing estimate, and the phenology claim is at risk.
- **S1 (sanity check):** Δ must reproduce `gate.json`'s δ̂ within 0.05. If it does not, the probe is wrong: stop.

### E-B, per benchmark

r is the vegetation pred/GT on `target_eval`. The GSD share of the gap is 1 − |log r_gsd| / |log r_native|.

- **B1:**
  - a share ≥ 0.5 means the GSD explains most of the gap, and the method must be reframed as acquisition restoration that includes the GSD;
  - a share ≤ 0.2 means the phenology account stands;
  - in between, both contribute;
  - if r_native is already in [0.8, 1.25], there is no gap to explain.
- **B2, reported only:** the test-time gain of the restore offset at the source GSD. It is not a criterion, for the reason given under A4.
- Resampling Potsdam down to 9 cm imitates a coarser sensor. Resampling Vaihingen up to 5 cm cannot add detail, so
  `eb_pd2vh_irrg_gsd` sees a blurred 5 cm image. B1 is read mainly on the two VH→PD benchmarks.

### E-D, on `ed_loveda_r2u`

- **D1 (separable):** the cross-fitted oracle relabelling gain with features at K = 16, minus the same gain with the RGB null at K = 16, is ≥ +1.5 mIoU.
- **D2 (label-free):** among the confident absorber predictions (absorber probability ≥ 0.9), the best AUROC of runner-up
  probability, −margin, entropy or prototype gap for "true class ≠ absorber" is ≥ 0.70.
  - The AUROC on all absorber predictions is reported only: there the scores mostly find boundary errors, which any
    segmenter shows in its own domain.
  - The hosts already drop unconfident pixels, so a method for the residual class must find the confident absorption.

Outcomes:
- **GO** (D1 and D2 hold): write the method spec for proposal 2.
- **PARK** (D1 holds, D2 fails): the classes are separable, but no label-free score finds the absorbed pixels.
- **STOP** (D1 fails).

## 5. Conditional next runs (not in this package)

- **E-T1, only after GO.**
  - Signed C0 floor arms on `pd2vh_irrg` (and `pdrgb2vh` if its probe also passes).
  - Hosts: DT-ST, S3T-SFDA, Stable-ST. Seeds: 3. Primary result at the fixed 9k endpoint, compared with the same-seed host runs; seed 1 continues to 20k.
  - The training code (sign s in `dtst_phenology.py`, new job names in `run_v2.py`) is written only after GO.
- **E1 on VH→PD** keeps its own gate (hosts' checkpoints needed).

## 6. Label use

The `target_dev` and `target_eval` labels are read only for:
- the scores;
- the true masses;
- the oracle offset grid (headroom only; never used by any estimate or offset);
- the cross-fitted oracle relabelling of E-D;
- the AUROC truth.

## 7. Code

- **Probes:** `code/scripts/probe_acquisition.py` (E-A, E-B) and `code/scripts/probe_residual.py` (E-D).
- **Summary:** `code/scripts/summarize_probes.py`.
- **Runner:** `run_all.sh`, started by `run_alice.sbatch`.
- **Tests:** `code/tests/test_probes.py`, run on CPU with `cd code && PYTHONPATH=. python tests/test_probes.py`.
