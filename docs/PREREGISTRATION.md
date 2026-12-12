# Pre-registration: test-split evaluation of the evidence ladder and executed substitution

Status: FROZEN 2026-10-05 (evening) except Section "Addendum" which may add ONE hypothesis
about the unweighted-training ablation after its training-pool ladder finishes and BEFORE any test
run. The test splits of ICBHI 2017, SPRSound and CirCor DigiScope have not been read by any
analysis in this project: `run_clf.py` writes test-split classifier outputs to disk but prints
nothing about them; `run_dev.py`, `run_ladder.py`, `run_subst.py` and `tune_seg.py` index only the
fit and validation splits; `run_test.py` was rehearsed only in `PV3_DRYRUN=1` mode (train on fit,
score validation).

## Developed on the training pools (fit + validation), patient-grouped 5-fold CV, seed 42

* Classifier: the paper's CycleAggregator + heads on frozen AST (AudioSet) frame features;
  stopping epoch by 5-fold CV inside the fit split (ICBHI E*=8, SPRSound E*=17, CirCor E*=7);
  out-of-fold outputs for every fit recording; 5 seeds (42, 123, 456, 789, 1234).
* Step-2 label: SYMMETRIC boundary agreement (mean of the precision-side and recall-side mean
  best-match IoU) >= 0.5. Changed from the one-sided metric before any test run (2026-10-05).
* Verifier recipes, frozen after CV tuning on the ICBHI training pool only; never tuned on
  SPRSound or CirCor: steps 1/3/4 `HP = d 64, p_in 0.5, p 0.2, lr 1e-3, wd 0.05, 40 epochs,
  batch 64`; step 2 `HP_SEG = d 128, p_in 0.2, p 0.2, lr 1e-3, wd 0.05, 80 epochs, batch 64,
  4 synthetic segmentations per real one`.
* Arms: blind (logistic regression on predicted labels only), conf, mcd (20 passes), ens (5 seeds),
  rarity, Z, ZW, placebo, period (step 2), sites (step 4). See pv3/verifier.py docstring.

Training-pool point estimates (AUROC; paired differences with 95% patient-bootstrap CI):

| step | quantity | ICBHI | SPRSound | CirCor |
|---|---|---|---|---|
| segment | ZW - Z | +0.173 [+0.10,+0.25] | +0.215 [+0.18,+0.25] | +0.251 [+0.23,+0.28] |
| segment | placebo - Z | -0.074 [-0.12,-0.02] | +0.009 [-0.02,+0.04] | +0.009 [-0.01,+0.02] |
| segment | geom (AUROC) / geom - Z | 0.582 / -0.028 | 0.639 / +0.016 | 0.732 / +0.024 |
| segment | ZW - geom (audio beyond geometry) | +0.188 [+0.13,+0.26] | +0.192 [+0.16,+0.23] | +0.227 [+0.20,+0.25] |
| segment | placebo - geom | -0.034 [-0.08,+0.02] | -0.009 [-0.04,+0.03] | -0.019 [-0.03,-0.01] |
| finding | conf - blind | -0.004 [-0.14,+0.10] | -0.133 [-0.22,-0.04] | +0.130 [+0.06,+0.21] |
| finding | ZW - Z | -0.014 | +0.017 | +0.029 [-0.00,+0.06] |
| finding | Z - conf (repair) | +0.031 | +0.192 [+0.12,+0.26] | -0.033 |
| diagnosis | ZW - Z | +0.003 | +0.039 [+0.02,+0.06] | +0.059 [+0.04,+0.08] |
| diagnosis | placebo - Z | +0.004 | -0.009 | -0.005 |
| diagnosis | sites - conf | +0.015 | +0.058 [-0.00,+0.12] | +0.049 [+0.03,+0.07] |
| quality | Z - conf | +0.013 | +0.090 [+0.03,+0.17] | +0.042 [+0.02,+0.06] |
| subst | diag acc oracle - cascade | 0.000 | 0.133 | 0.010 |
| subst | diagnosis changed | 1.3% | 21.8% | 5.3% |
| subst | annotated cycles unreached (IoU<0.5) | 38.9% | 72.9% | 55.7% |
| subst | findings delivered oracle -> cascade | 0.546 -> 0.269 | 0.880 -> 0.173 | 0.842 -> 0.293 |

Class weights of the finding head: ICBHI [0.70,0.85,1.10,1.35] (mild), SPRSound
[0.5,4.0,1.2,5.0,3.5,1.1,4.5] (strong), CirCor none.

## Confirmatory hypotheses

Test splits; 5 classifier seeds; AUROC averaged over seeds; paired differences with 95% CI from
2000 patient-cluster bootstrap replicates (report_test.py). "CI excludes 0" means the whole
interval is on the predicted side.

H1 (new evidence where the step discarded it). Segmentation, each dataset: ZW - geom > 0, CI
excludes 0, point estimate >= +0.10 (geom = the ZW network with the audio zeroed, i.e. the full
boundary geometry; see Amendment 1). ZW - Z is reported alongside.

H2 (placebo null). Every step and dataset: the CI of (placebo - Z) is NOT entirely above 0. A
violation voids the new-evidence claim for that step on that dataset.

H3 (the gain is the evidence, not the capacity). Segmentation, each dataset: ZW - placebo > 0 with
CI excluding 0, and placebo - geom not significantly above 0.

H4 (no usable new evidence for the finding step from within-cycle max pooling). Finding step
(recording level), each dataset: point estimate of ZW - Z < +0.05.

H5 (same-patient sites are new evidence for the diagnosis where recordings share a patient-level
outcome and the pool is large). Diagnosis, SPRSound and CirCor: ZW - Z > 0 with CI excluding 0
AND ZW - placebo > 0 with CI excluding 0. Not predicted for ICBHI (79 training patients).

H6 (sites alone beat confidence on CirCor). Diagnosis, CirCor: sites - conf > 0 with CI excluding 0.

H7 (whether confidence beats the audio-blind floor follows the class re-weighting of the head).
Finding step: CirCor conf - blind > 0 with CI excluding 0; SPRSound conf - blind < 0 with CI
excluding 0; ICBHI CI includes 0.

H8 (consequence is dataset-specific and only execution measures it). Diagnosis accuracy with
annotated cycles minus with detector cycles: <= 0.03 on ICBHI and CirCor; >= 0.07 on SPRSound.
Fraction of recordings whose predicted diagnosis changes under substitution: < 8% on ICBHI and
CirCor; > 12% on SPRSound.

H9 (local errors without consequence). On every dataset more than 30% of annotated cycles are not
reached by any detector cycle at IoU >= 0.5, and the share of annotated findings delivered
correctly falls by more than 0.20 from oracle to detector cycles.

Exploratory (reported with CIs, not claimed in advance): repair gains Z - conf; ensemble and
MC-dropout; period; review-budget curves; per-seed spread; which step-2 detectors find the
consequential errors.

## Analysis plan

* One unblinding per dataset: `test_all.bat` runs `run_test.py <ds> audioset 42 123 456 789 1234`
  then `report_test.py <ds> audioset`. Nothing is re-run after test results are seen, except to
  fix a crash that prevents a pre-registered number from being produced; any such fix is logged
  below with the reason and may not change any model, label or recipe.
* All effects are reported with CIs whether or not the hypothesis holds; failures are reported
  as failures in the paper.

## Amendment 1 (2026-10-05, before any test run): geometry-only control arm
A label-permutation control (shuffle_control.py: training labels and annotations permuted across
recordings, patient-grouped fold 0, ICBHI) did not return chance: ZW 0.59-0.70, geom 0.64, Z 0.66
against the TRUE labels across two runs. Cause: the synthetic training segmentations (perturbations
of annotation-style cycles) teach a geometry-plausibility prior (regular, covering, typical count
= correct) that genuinely correlates with detector errors. This is not leakage (scrambling TEST
annotations changes the ZW scores by exactly 0.00), but it means the stats-only Z arm
under-represents what the detector's own output supports. Added arm `geom`: the ZW network with
all frame features zeroed, so only boundary-indicator channels remain. The audio's contribution
is now defined as ZW - geom. ICBHI training pool: geom 0.582 vs Z 0.610 (geom - Z = -0.028
[-0.050, +0.002]); ZW - geom = +0.188 [+0.129, +0.255]; placebo - geom = -0.034. H1 and H3 amended
accordingly; thresholds unchanged.

## Addendum (2026-10-05, before unblinding): class-weighting ablation, H10
Training-pool ladder of the SPRSound classifier retrained WITHOUT class weights on the finding
head (backbone tag `audioset-unw`: same features, data, splits, recipe; E*=13 by the same CV
rule; finding accuracy 0.892 vs 0.890 out-of-fold): finding conf 0.858 (was 0.658), blind 0.738
(was 0.791), conf - blind = +0.120 [+0.085, +0.161] (was -0.133 [-0.219, -0.041]); repair
Z - conf = -0.047 [-0.078, -0.017] (was +0.192); per-cycle conf - blind = +0.162 [+0.112, +0.226]
(was -0.061).

H10. On the SPRSound TEST split with the unweighted finding head: (a) finding conf - blind > 0
with CI excluding 0; (b) finding Z - conf < +0.05 (repair vanishes); (c) per-cycle conf - blind > 0
with CI excluding 0. The weighted and unweighted heads are compared on the same test recordings.

## Log
2026-10-05: frozen (except addendum). Amendment 1 and the H10 addendum added the same evening, before any test run. FINAL FREEZE 2026-10-05 21:53 local: test_A.bat (ICBHI, CirCor) and test_B.bat (SPRSound weighted, then unweighted) launched immediately after this line was written. No file in pv3/ or any run_*.py is to be edited afterwards except for a logged crash fix.

# Part 2 (frozen 2026-10-05 23:14, before any test run of the method): verify, then repair

Method: verifier-guided re-segmentation (pv3/repair.py, run_repair.py). Candidates per recording
(no annotation used): the detector's cycles, 12 random perturbations, merged pairs, split halves,
16 periodicity grids (3 autocorrelation peaks + detector median duration, 4 phases) = 31. Scorer:
the audio-aware step-2 verifier (ZW) trained on the training pool with the frozen HP_SEG recipe;
control scorer: the same network with audio zeroed (geom). Executed outcomes: symmetric boundary
agreement, share of annotated findings delivered correctly (IoU >= 0.5 matching), diagnosis
accuracy; references: detector, random candidate, oracle (annotated cycles). Classifier: each
seed's final model. 5 seeds, seed-averaged, patient-cluster bootstrap CIs (2000 reps).

Validation (seed 42; scorers trained on fit only): delivered findings detector -> ZW
ICBHI 0.192 -> 0.306 (+0.114 [+0.06,+0.17]), SPRSound 0.166 -> 0.246 (+0.080 [+0.04,+0.13]),
CirCor 0.294 -> 0.611 (+0.316 [+0.27,+0.37]); ZW - geom +0.138 / +0.062 / +0.131 (all CIs > 0);
agreement +0.126 / +0.070 / +0.124; diagnosis -0.009 / +0.014 / +0.009 (all n.s.).

R1. Delivered findings, ZW - detector > 0 with CI excluding 0 AND point estimate >= +0.05, on each dataset.
R2. Delivered findings, ZW - geom > 0 with CI excluding 0, on each dataset (the gain is the audio).
R3. Boundary agreement, ZW - detector > 0 with CI excluding 0, on each dataset.
R4. Predicted null: diagnosis accuracy ZW - detector within +/-0.03 on ICBHI and CirCor (SPRSound exploratory).
Scored mechanically by make_repair_tables.py. One run per dataset: PV3_TEST=1 run_repair.py <ds> audioset 42 123 456 789 1234.

# Part 3 (FROZEN 2026-10-06 23:27 -0400): guarded repair with a search-consistent scorer

Design and code: docs/METHOD_PLAN.md, pv3/method.py, run_method.py, make_method_tables.py. Nothing in
pv3/repair.py, pv3/verifier.py, pv3/clf.py or run_repair.py changes; the Part-2 arm (ZW) is re-run
inside the same job so every contrast is paired on the same candidates and classifier.

## Disclosures (what has already been seen of the test splits)
1. The test splits were read once for H1-H10 (Part 1) and once for R1-R4 (Part 2). Part 2 showed,
   on SPRSound, diagnosis accuracy ZW minus detector -0.104 [-0.166, -0.044] (five seeds, in order 42, 123, 456, 789, 1234:
   +0.009, -0.242, -0.124, -0.043, -0.118), which validation (seed 42: +0.014) had not shown.
   The guard below was designed after that observation; M2 is therefore test-informed and is
   labelled as such in the paper.
2. diag_harm.py was run in PV3_TEST=1 mode on the SPRSound test split for seed 42 (exploratory
   selection rules on executed candidate outcomes); its output overwrote the validation file
   dev/diag_harm_sprsound_audioset_seed42.npz (n = 355). No rule from that run is used by the
   method; the fix that writes test-mode output under test/ is logged below. The ICBHI and CirCor
   diag_harm files are validation (n = 113 and 453).
3. No method file (run_method.py, pv3/method.py) has been run on any split as of this draft.

## Method (fixed before the dev run)
Candidates: the 31 annotation-free candidates of Part 2 (R.candidates, n_perturb = 12).
Scorer SC: V.SegNet(True) with the frozen HP_SEG recipe, trained per batch on the detector's cycles,
4 perturb() synthetics and 4 of the 30 non-detector candidates per recording (drawn with
replacement), regressing the continuous symmetric boundary agreement (soft-target BCE). Cells: ZW
(binary label at 0.5, perturb only; the Part-2 recipe re-run with the Part-2 scorer seed, not
bit-identical to the Part-2 run), ZWc (continuous, perturb only), SCb (binary, with candidates),
SC (continuous, with candidates), SCgeom (SC with frames zeroed). All cells of one classifier seed
share one scorer seed (initial weights, perturbations and candidate draws), so cells that differ in
one ingredient differ only in that ingredient.
Guard: findings always from the chosen cycles. Diagnosis = the chosen cycles' executed diagnosis
only if it differs from the detector chain's AND the leave-one-out mean executed detector-chain
posterior of the same patient's other same-split recordings assigns it a strictly higher
probability (ties keep the detector); otherwise the detector chain's diagnosis. Variants: none,
hard (detector), sites (method), placebo (a randomly chosen other patient of the same split with at
least two recordings, count-matched to the recording's number of siblings), cons and sitescons
(exploratory; for the detector, random and oracle arms the consensus evidence is the uniform mean
over candidates). Boundary agreement of a candidate is computed on its own cycles, delivered
findings on the executed cycles (capped at the aggregator's maximum, as in Part 2).
Metrics: symmetric boundary agreement, share of annotated findings delivered correctly
(IoU >= 0.5 matching), diagnosis accuracy; macro recall of the diagnosis as the guard metric;
references detector, random candidate, oracle (annotated cycles). Five seeds, seed-averaged,
2 000-replicate patient-cluster bootstrap CIs (make_method_tables.py). Per-seed paired
differences are printed next to every SPRSound diagnosis CI.

## Amendments before the freeze (2026-10-06, local session; all before any Part-3 or Part-4 test run)
A1 (metric defect). pv3/repair.delivered used scatter_ with duplicate indices, so padding and unmatched
   executed cycles could overwrite a correctly delivered annotated cycle (a perfect segmentation plus
   padding scored 0.667 instead of 1.0; the GPU write order is undefined). Replaced by an order-free
   any-match reduction; regression test tests/test_delivered_fix.py. Every delivered-findings number
   computed before this date (Part 2 R1, R2 and the repair table; the dev census run_subst.py; the first
   Part-3 dev run) is affected. Part 1's census (report_test.py) used an order-free loop and is not.
A2 (pairing). The scorer cells drew candidates and perturbations from one generator, so cells with and
   without candidates were not paired on perturbations; candidate draws now use their own generator.
A3 (metric validity). With A1 fixed, the share of annotated findings delivered rewards over-segmentation:
   on SPRSound validation a random candidate set (4.4 executed cycles per annotated cycle) delivered 0.365
   against the detector's 0.273. Findings hypotheses are therefore scored on a precision-aware F1
   (pv3/repair.delivered_prf): recall = the delivered share; precision = distinct annotated findings
   delivered correctly / executed cycles; F1 = their harmonic mean. Recall is reported beside it.
A4 (scoring, B4-B7 of the pre-freeze audit). M2 is reported, not scored; M1 gains an interval clause;
   the M5 freeze rule scores only datasets whose validation point is >= +0.02.
What was seen before the freeze, all on VALIDATION, seed 42, scorers trained on FIT: (i) the first dev run
(defective metric, shared generator): M1 pass, M2 fail, M3 pass, M4 pass, M5 fail, SC minus ZW delivered
+0.050 / +0.002 / +0.020; (ii) the second (A1 fixed, shared generator) and (iii) the third (A1 and A2):
SC minus ZW delivered recall +0.027 / -0.088 / +0.032 with the over-segmentation reported in A3; (iv) the
final dev run with F1 (paper_out/method_thresholds.json) sets the M5 values below. The amendments were
motivated by the defects and by the validity problem, not by which hypothesis passed; the dev outputs of
runs (i)-(iii) are archived in dev_buggy_delivered/, dev_shared_gen/ and dev_recall_only/ on the GPU machine.

## Confirmatory hypotheses (test splits; "CI > 0" = the whole 95% interval above 0)
M1 (no harm). Diagnosis accuracy, SC+guard minus detector: point estimate >= -0.02 AND lower 95% bound
>= -0.05, on ICBHI, SPRSound and CirCor. The detector chain is the fallback, so a recording without
siblings or without disagreement cannot be harmed; harm can arise only where the sibling vote endorses a
wrong switch, which is what M1 measures. The informative case is SPRSound.
M2 (reported, not scored; amendment A4). SPRSound diagnosis, SC+guard minus ZW search, with its CI. It
equals (SC+guard minus detector) plus (detector minus the re-run ZW) and replicates the Part-2 harm.
M3 (findings gain). Findings F1, SC search minus detector (the guard never changes findings): point
>= +0.05 with CI > 0, on every dataset.
M4 (the gain is the audio). Findings F1, SC minus SCgeom: point > 0 with CI > 0, on every dataset.
M5 (the new scorer beats the old one on what it delivers). Findings F1, SC minus ZW >= t_ds on each
qualifying dataset, with CI > 0 where the validation CI lay entirely above 0.
  Freeze rule (amendment A4, mechanical; make_method_tables.py paper_out dev writes
  method_thresholds.json from the final dev run): a dataset qualifies if its validation point is
  >= +0.02; then t_ds = min(0.03, floor_to_0.01(0.5 x validation point)); non-qualifying datasets are
  reported, not scored; if none qualifies M5 is exploratory and the Part-3 total drops by one.
  VALUES AT FREEZE: ICBHI t = 0.02 (CI required: no) [validation +0.047, CI -0.002 to +0.089]; SPRSound t = 0.01 (CI required: yes) [validation +0.031, CI +0.009 to +0.056]; CirCor t = 0.01 (CI required: yes) [validation +0.028, CI +0.019 to +0.037]

## Exploratory (reported with CIs, not claimed)
The 2x2 scorer cells (ZWc, SCb) against ZW and SC; ZW+guard (the guard alone on the old scorer);
SC+placebo and SC+guard minus SC+placebo (the patient's evidence against the label prior,
predicted >= 0 on every dataset, null on ICBHI); the consensus guards; macro recall (SPRSound
SC+guard minus detector predicted within +/-0.02); share of grids chosen (SPRSound predicted to
fall from about 77% to below 40%); share of recordings where the repair lowers agreement; the
candidate-oracle bound (delivered findings at the true-agreement argmax and the per-recording
maximum) and the share of the oracle gap closed; zero-cycle recordings; per-seed spread.

## Predicted outcomes (test, five seeds; from docs/METHOD_PLAN.md Section 6)
Delivered findings SC+guard: ICBHI 0.33 to 0.36, SPRSound 0.26 to 0.30, CirCor 0.63 to 0.66.
Diagnosis: ICBHI and CirCor unchanged within 0.01; SPRSound SC+guard 0.59 to 0.63, SC without
guard 0.52 to 0.57, ZW+guard 0.58 to 0.61, SC+placebo 0.58 to 0.61. M2 at about +0.10 to +0.14.

## Analysis plan
"Every dataset" means all three: make_method_tables.py scores a hypothesis as a miss if any dataset
is missing and refuses to score an incomplete test set. Dev run: `method_dev.bat` (run_method.py
<ds> audioset 42 for the three datasets, then make_method_tables.py paper_out dev, which uses seed
42 only). Copy the t_ds values above, replace "DRAFT" by "FROZEN <timestamp>", commit. run_method.py
in PV3_TEST=1 mode refuses to start until method_thresholds.json exists and this Part reads FROZEN,
and make_method_tables.py test refuses if the frozen t values differ from the json. CIs resample
patients with the five seeds averaged per recording, as in Parts 1 and 2; seed variance is not in
the CI and is shown by the per-seed differences printed beside every SPRSound diagnosis CI. Test run: `test_p3p4.bat`, which calls `method_test.bat` (PV3_TEST=1 run_method.py <ds> audioset 42 123 456 789 1234 per dataset, then make_method_tables.py paper_out test and check_prereg.py paper_out) and then `edt_test.bat`, so that the test splits are read once for Parts 3 and 4; run_method.py in PV3_TEST=1 mode also refuses to start until Part 4 reads FROZEN and paper_out/edt_thresholds.json exists (amendment logged below). One run per dataset. Nothing is re-run after test results are seen except a logged
crash fix. All five hypotheses are scored mechanically; misses are reported as misses.

## Log
2026-10-06 (cloud session): Part 3 drafted; pv3/method.py, run_method.py, make_method_tables.py
and tests/test_method_cpu.py added (CPU tests pass on synthetic tensors); diag_harm.py now
writes test-mode output under test/ (path fix only, no model, label or recipe change);
check_prereg.py appends prereg_method_rows.tex to the hypothesis table when present.
2026-10-06 (cloud session, later the same day, Part 3 still DRAFT): run_method.py gained two save-only
additions for Part 4: the five scorer cells of a seed are saved to out/scorers_{ds}_{backbone}_{validation|test}_seed{s}.pt
after training, and run_seed accepts a constant-label floor written as const_dpred / const_diag into
the npz. No model, label, recipe, arm or guard changed; the Part-3 files and macros are unaffected.
2026-10-07 (cloud session, Part 3 still DRAFT): run_method.py's test-mode gate now also requires Part 4 to read
FROZEN and paper_out/edt_thresholds.json to exist, so that Parts 3 and 4 read the test splits in one launch
(test_p3p4.bat); make_method_tables.py test refuses, instead of warning, when a frozen M5 threshold is not
found in this document; prereg_method_rows.tex carries a first-line mode marker and check_prereg.py includes
only rows written in test or placeholder mode. Procedure only; no model, label, recipe or threshold changed.
2026-10-06 23:27 -0400 (local session): Part 3 FROZEN after the final dev run (F1, amendments A1-A4); M5 values copied mechanically from method_thresholds.json.

# Part 4 (FROZEN 2026-10-07 00:23 -0400): heads trained for their own repair

Design and code: docs/METHOD_PLAN_STAGE2.md, pv3/edt.py, run_edt.py, make_edt_tables.py,
tests/test_edt_cpu.py. Nothing in pv3/clf.py, pv3/repair.py, pv3/verifier.py or run_repair.py
changes; run_method.py gained a save of the scorer cells and a constant-floor label (Part 3 log).
Stage 1 (Part 3) and this Part are one method in the paper, the search-consistent cascade: both
learned components downstream of the detector (the segmentation scorer and the heads) are trained
on the annotation-free candidate distribution the repair searches.

## Disclosures (what has already been seen of the test splits)
1. Test looks so far: Part 1 (H1 to H10), Part 2 (R1 to R4), and the PV3_TEST=1 diag_harm run for
   SPRSound seed 42 (Part 3 disclosure 2; the file artifacts/dev/diag_harm_sprsound_audioset_seed42.npz,
   n = 355, holds per-candidate executed outcomes under the status-quo heads: per-kind accuracy
   detector 0.504, perturbations 0.490, merge 0.499, split 0.415, grids 0.552; the executed
   diagnosis is identical across the 31 candidates in 0.34 of recordings). Part 3's test run is
   the fourth look and this Part's the fifth; both are launched from one script after both freezes.
2. Known test numbers that informed this Part (SPRSound unless stated; artifacts/test/repair_sprsound_audioset_seed*.npz,
   artifacts/paper_out/repair_summary.json): detector+sq diagnosis 0.588 (per seed 42, 123, 456, 789, 1234: 0.504, 0.568, 0.692, 0.556, 0.622), oracle+sq 0.740 (per seed 0.669, 0.703, 0.816, 0.738, 0.775), ZW+sq 0.485, random candidate 0.519, geometry-only scorer 0.457, oracle minus detector +0.152 in the repair run (the H8 substitution census reports +0.150 for the same quantity under its own protocol), 19 recordings without detector cycles; ICBHI and CirCor oracle minus detector +0.001 and +0.022.
3. E1 is motivated by a test observation (the Part-2 harm and H8) but evidenced off the test split:
   the detector-versus-oracle gap on the training pool (0.133, Part 1 table) and the SPRSound
   validation pilot (seed 42, 251 recordings, 42 patients, FIT-trained heads: detector-executed
   diagnosis sq 0.687, edt 0.820, +0.133 [+0.073, +0.186]; jitter at sigma 0.05 +0.014, CI spans
   0; annotated-cycle accuracy edt minus sq +0.014, CI spans 0; delivered findings on detector
   cycles +0.017 [+0.006, +0.032]). E4's reference value (0.150 in the H8 census, 0.152 in the repair run) and the ZW clause reported beside E5 are test-informed and are labelled so in the paper.
4. No Part-4 head variant (det, edt, jit, grid) has been executed on any test split as of this draft.

## Method (fixed before the dev run)
Head variants (pv3/edt.py), all with the clf.R recipe (AdamW, lr 1e-4, wd 0.05, 3 warm-up epochs
then cosine over 30, batch 8, label smoothing 0.1, loss weights 0.3 / 2.0 / 0.5, the dataset's
class weights); finals trained on FIT only, in dev and test mode alike, like the existing sq finals:
* sq: the existing finals (out/{ds}_audioset_seed{s}_final.pt), nothing retrained.
* det (plain jackknife): per batch, with probability p_gold = 0.5 the annotated cycles, otherwise
  the detector's cycles.
* edt (search-trained): p_gold = 0.5, otherwise one candidate per recording drawn uniformly from
  the 31 of R.candidates (implied view weights: annotated 50%, detector 1.6%, perturbations 19.4%,
  merge 1.6%, split 1.6%, grids 25.8%). p_gold and the uniform draw are the pilot's untuned values;
  the claim is invariance of the heads, not optimality of the mixture.
* jit (matched boundary noise): p_gold = 0.5, otherwise the annotated cycles with Gaussian
  boundary jitter, no merge or drop, sigma on {0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0} x
  mean annotated duration, chosen once per dataset (seed 0) so that the mean symmetric agreement of
  the jittered views with the annotations, over FIT recordings with at least one detector cycle, is
  closest to the candidate set's mean agreement; target, achieved, both histograms and the share of
  jittered cycles with a valid finding label are stored in out/estar_{ds}_audioset_jit.json.
* grid (segmentation-free reference): p_gold = 0; K equal cells per recording tiling the window,
  K = round(median annotated cycle count on FIT) capped at the aggregator maximum, stored in
  out/estar_{ds}_audioset_grid.json; no detector, no audio-derived period, no annotated boundary
  at training or inference (annotations enter only as labels).
Finding labels on every non-annotated cycle by IoU >= 0.5 matching to an annotated cycle (the
R.delivered rule); unmatched cycles IGN; diagnosis and quality labels unchanged. Stopping epoch E*
per dataset and variant by clf.select_epoch's rule on the variant's own mixture objective (5
patient folds inside FIT, seed 42, fixed evaluation generator), fixed for all seeds; E* = 30 is
flagged as the schedule end.
Evaluation (run_edt.py eval): per seed the Part-3 scorer cells (trained on FIT in dev mode, FIT +
VAL in test mode; loaded from the file run_method.py saved, otherwise trained once and saved) are
shared by every head variant (file out/scorers_{ds}_audioset_{validation|test}_seed{s}.pt); run_method.run_seed executes the Part-3 arms (detector, random, ZW,
ZWc, SCb, SC, SCgeom, oracle) and guards once per variant, writing
dev|test/method_{ds}_audioset-{variant}_seed{s}.npz for all five variants, sq included (the Part-3
files method_{ds}_audioset_seed{s}.npz are never read or written by this Part). The grid head is
executed on its own K cells for every arm. Constant floor: predicted class = most frequent
diagnosis among the scorer training recordings (FIT in dev, FIT + VAL in test). Geometry-only
diagnosis floor (exploratory): logistic regression on the five cycle-set statistics of V.seg_stats
(count, mean and spread of durations, their ratio, coverage) of the annotated cycles, fit on the
scorer training recordings, evaluated on annotated and on detector cycles. Held-out candidate
families (exploratory, evaluation only): grids at 0.67x and 1.5x the detector-median period at 4
phases (8 cycle sets), executed per head; mean diagnosis accuracy.
Metrics: diagnosis accuracy on has_diag recordings (SPRSound 347 of 355), delivered findings
(IoU >= 0.5 matching) on has_find recordings, macro recall of the diagnosis (guard metric), share
of recordings whose executed diagnosis is identical across the 31 candidates. Five seeds (42, 123,
456, 789, 1234), seed-averaged, 2 000-replicate patient-cluster bootstrap CIs; per-seed paired
differences printed beside every SPRSound diagnosis CI. "CI > 0" = the whole 95% interval above 0.

## Amendments before the freeze (2026-10-06, local session; before any Part-4 head touched a test split)
P1. Disclosure 3 is incomplete: a second validation pilot (seed 123, same protocol) gave detector-cycle
    diagnosis sq 0.692, edt 0.791 (+0.100 [+0.035, +0.166]), jit 0.806 (edt minus jit -0.014, CI spans 0);
    annotated cycles sq 0.820, edt 0.858, jit 0.872; random candidate sets sq 0.374, edt 0.787, jit 0.711
    (edt minus jit +0.076*); median grids sq 0.137, edt 0.796, jit 0.697 (edt minus jit +0.100*). Both
    pilots used a FIXED 5% boundary jitter, not the matched jitter of this Part (sigma matched per dataset:
    ICBHI 0.50, SPRSound 1.00 x mean annotated duration, agreement target 0.323 achieved 0.284). The
    sentence "every cycle set executed within 0.06 of the oracle" (METHOD_PLAN_STAGE2.md) held for seed 42
    only and is withdrawn.
P2. E2 is redefined around what both pilot seeds support (invariance over the space the repair searches)
    and the old detector-cycle contrast becomes the reading E2c; E4 and E6 are reported, not scored
    (E4 equals the E1 difference minus the E3 diagnosis difference and its threshold was anchored on a
    test value; E6 depends on the Part-3 scorer); findings are scored on the F1 of Part 3 amendment A3.
P3. A secondary encoder replication (E8) is added, specified here before it is run on the test split; the
    internal replication CF1-CF3 is frozen separately as Part 5.
P5. Dev-informed amendment of E2 (five-seed validation, SPRSound, 251 recordings, 42 patients, scorers on
    FIT; run 2026-10-07 before the freeze; summary in paper_out_dev5/edt_summary.json on the GPU machine):
    detector-cycle diagnosis edt minus sq +0.096 [+0.065, +0.128], 5/5 seeds > 0; over the 30 search
    candidates edt minus jit +0.006 [-0.013, +0.026] (seeds -0.000, -0.025, -0.004, +0.028, +0.032), edt
    minus det +0.047 [+0.025, +0.070] (5/5 > 0), edt minus sq +0.164; detector cycles edt minus det
    -0.005, edt minus jit +0.013; fixed grid 0.801 vs edt 0.822. The pilot-based E2 (edt beats matched
    jitter) is therefore not what the dev data support: matched boundary noise gives the same invariance
    over the search space, while training on the detector's own cycles does not. E2 now tests the latter;
    the edt-versus-jit contrast is the reading E2d. Part 5 CF2 (frozen earlier, edt minus jit on the
    training pool) is unchanged and is expected to fail; it is reported as such.
P4. The scoring code is frozen with this text: make_edt_tables.py prints a hash of its thresholds and
    hypothesis text, which is quoted at the freeze (scoring hash 70d11404964b); test scoring refuses if the
    quoted hash differs.

## Confirmatory hypotheses (test splits)
E1 (primary; the sole confirmatory claim at alpha 0.05). SPRSound diagnosis accuracy, detector+edt
minus detector+sq: point >= +0.05, CI > 0, and all five seed-paired differences > 0. Guard: SPRSound
diagnosis macro recall, detector+edt minus detector+sq >= -0.02 (point; its CI is reported); a guard miss
fails E1. Power: P(CI > 0) about 0.75 to 0.9 at a true +0.08; P(all five seeds > 0) about 0.45 to 0.7 at a
true +0.11 under seed-independent heads, so the sign clause may be binding. Outcome branch 1b: point and
CI pass but one seed reverses: the mean gain holds on these patients but not uniformly over training
draws; E1 is scored as a miss and the per-seed table is shown.
E2 (mechanism: invariance over the search space needs more than the detector's own cycles; secondary;
amended P5). SPRSound diagnosis accuracy averaged per recording over the 30 annotation-free non-detector
candidates (identical cycle sets for every head within a seed), then over seeds: edt minus det, point
>= +0.03, CI > 0 and all five seed-paired differences > 0; AND detector+edt minus detector+det >= -0.03
(point). If the achieved jitter agreement differs from its target by more than 0.05, the jitter readings
E2c and E2d are exploratory.
E3 (no invariance cost; secondary). Every dataset, oracle+edt minus oracle+sq on diagnosis accuracy and on
findings F1: point >= -0.03 and lower 95% bound >= -0.08.
E5 (the repair is harmless to search-trained heads, unguarded; secondary). Every dataset, SC+edt without
guard minus detector+edt on diagnosis: point >= -0.03 and lower 95% bound >= -0.08.
E8 (encoder replication; secondary). SPRSound with the SAM encoder's frame features (heads sq and edt
trained by the identical recipe and E* rule; finals on FIT; Part-3 scorer cells trained on SAM features):
detector+edt minus detector+sq diagnosis accuracy, point >= +0.05 and CI > 0 (the per-seed signs are
reported, not scored). Validation before the freeze (sam_dev5, seeds 42 and 123 complete): detector-cycle diagnosis sq 0.718, edt 0.803, edt minus sq +0.085 [+0.021, +0.141]; annotated cycles sq 0.801, edt 0.818. E8 is kept as drafted.
## Reported, not scored (readings in the stated order; descriptive otherwise)
E2b. detector+edt minus detector+det: "the candidate family matters for the diagnosis" if CI > 0; "plain
detector training beats the candidate family" if the whole CI is below 0; "plain detector training
suffices for the diagnosis" if the whole CI lies within +/-0.08; otherwise inconclusive.
E2d. Search-space accuracy (mean over the 30 candidates), edt minus jit: "the candidate family beats
matched jitter over the search space" if CI > 0; "matched jitter beats the candidate family over the search
space" if the whole CI is below 0; "matched boundary noise gives the same invariance over the search space"
if the whole CI lies within +/-0.08; otherwise inconclusive.
E2c. detector+edt minus detector+jit: "the candidate family helps even on the detector cycles" if CI > 0;
"matched jitter beats the family on the detector cycles" if the whole CI is below 0; "on the detector
cycles matched boundary noise suffices; invariance over the search space needs the candidate family" if
the whole CI lies within +/-0.08; otherwise inconclusive.
E4. SPRSound residual gap oracle+edt minus detector+edt, and the interaction [(oracle minus detector)
under sq] minus [the same under edt], with CIs.
E6. Findings F1, SC+guard+edt minus SC+guard+sq, every dataset, with CIs.
E7. detector+edt minus grid on diagnosis: "cycles still matter for the diagnosis" if CI > 0; "the fixed
grid beats the trained heads" if the whole CI is below 0; "the diagnosis does not need cycles" if the
whole CI lies within +/-0.08; otherwise inconclusive.
Also: the per-family accuracy and the worst family per head; the majority vote over the 31 candidates
under sq and edt minus detector+sq; the constant and geometry-only floors; untrained grid periods per
head; across-seed SD (ddof 0, labelled population SD) with the five per-seed values.
Multiplicity: E1 is the only confirmatory primary at alpha 0.05; M1, M3, M4, M5, E2, E3, E5, and E8
are secondary, read as a pre-registered pattern without correction; readings are descriptive.
Limitations stated in advance: SC sees 9 views per recording and ZW 5; the "held-out" families are
untrained grid periods, not unseen structure; there is no count- and coverage-diverse augmentation
control; the oracle uses annotated cycles that may carry label geometry on SPRSound.

## Exploratory (reported with CIs, not claimed)
Constant and geometry-only floors; unanimity share across the 31 candidates, sq vs edt on SPRSound
(predicted to rise from 0.34 to above 0.6); per-kind executed accuracy per head variant;
across-seed SD of SPRSound diagnosis per arm and variant with the five per-seed values (expected
to fall toward the oracle-executed level, about 0.05; no threshold); zero-cycle recordings; E* per
variant; jitter target and achieved; implied view weights; macro recall of every displayed arm.

## Predicted outcomes (test, five seeds)
SPRSound diagnosis: constant floor 0.50 to 0.65 (unknown, reported); detector+sq 0.588;
detector+det 0.62 to 0.70; detector+jit 0.59 to 0.63; grid 0.64 to 0.72; detector+edt 0.66 to 0.71;
SC+edt 0.65 to 0.71; oracle+sq 0.739; oracle+edt 0.72 to 0.75; interaction E4 about +0.10. ICBHI
and CirCor diagnosis: every arm within 0.02 of 0.929 and within 0.845 to 0.87. Delivered findings
SC+guard: ICBHI 0.33 to 0.36 (sq) vs 0.33 to 0.37 (edt); SPRSound 0.26 to 0.30 vs 0.29 to 0.34;
CirCor 0.63 to 0.66 vs 0.66 to 0.70; grid delivers below the detector everywhere. The ranges are central predictions for each point estimate, not joint bounds; the hypotheses, not the ranges, are scored (the edges of two ranges are compatible with an E4 or E5 miss).

## Honest outcome statements, written in advance
1. E1 passes, E2 passes, E7 reads edt > grid: heads trained for the repair recover most of the
   oracle gap and cycles still carry diagnostic evidence; the repair delivers findings and feeds
   heads that can use them.
2. E1 passes, E2 fails: the gain is robustness to boundary perturbation of any structure
   (augmentation), not coverage of the executed distribution; the paper drops the "executed
   distribution" wording, keeps the invariance and no-harm claims, and reports det, jit and edt
   side by side.
3. E1 passes, E7 reads edt ~ grid: the SPRSound recording-level diagnosis does not need cycles;
   the H8 consequence was contingent on head training; the paper recommends decoupling the
   diagnosis from segmentation and keeping cycles for the findings; the Part-4 method claim is
   confined to E5 (no harm) and E6 (findings).
4. Branch 3 and E6 misses: edt is dominated by grid for the diagnosis and by the Stage-1 repair
   with sq heads for the findings; Stage 2 is reported as a clarifying negative result.
5. E1 fails: the loss under wrong cycles on the test split is lost evidence or split shift, not
   mismatch; Stage 1 stands as the method and Stage 2 is reported as a null with its controls.

## Analysis plan
Order: edt_train.bat (E* and finals for det, edt, jit, grid; touches no test split), edt_dev.bat
(run_edt.py eval, seed 42, three datasets, then make_edt_tables.py paper_out dev, which writes
paper_out/edt_thresholds.json with E6's CirCor status, the dev CI and the jitter match), copy the
E6 values above, replace "DRAFT" by "FROZEN <timestamp>" (format "FROZEN YYYY-MM-DD HH:MM"),
commit; then test_p3p4.bat runs method_test.bat and edt_test.bat back to back (one read of the
test splits for Parts 3 and 4). run_edt.py in PV3_TEST=1 mode refuses to start unless Parts 3 and 4 read FROZEN with a parsable timestamp, method_thresholds.json and edt_thresholds.json exist, and no test/method_*_seed*.npz predates the Part-4 freeze timestamp; run_method.py in PV3_TEST=1 mode also requires Part 4 FROZEN and edt_thresholds.json; make_edt_tables.py test refuses if the frozen E6 status is missing or differs from the json, or if fewer than five seeds are present for any variant. Dev results may trigger only a logged amendment before any test run.
Nothing is re-run after test results are seen except a logged crash fix. "Every dataset" means
all three; a hypothesis is a miss if any dataset is missing, and an incomplete test set is refused.
All six hypotheses are scored mechanically; misses are reported as misses.

## Log
2026-10-06 (cloud session): Part 4 drafted after a six-reviewer design panel on
docs/METHOD_PLAN_STAGE2.md (decisions recorded there); pv3/edt.py, run_edt.py, make_edt_tables.py,
tests/test_edt_cpu.py, edt_train.bat, edt_dev.bat, edt_test.bat and test_p3p4.bat added (CPU tests
pass on synthetic tensors); check_prereg.py appends prereg_edt_rows.tex when present.

## Analysis plan (amended at the freeze; supersedes the order above where they differ)
Dev runs used: edt_train.bat (E*, finals), run_edt.py eval on VALIDATION for all five seeds (descriptive; the
seed-42 run sets edt_thresholds.json), the SAM-encoder heads (sam_clf.bat, sam_edt.bat) and their validation
eval (sam_dev5.bat). The test splits are read ONCE, by one launcher, test_final.bat, run after this freeze:
method_test.bat (Part 3), edt_test.bat (Part 4, E1-E5 and readings), the SAM eval in test mode scored by
score_e8.py (E8), then p2corr.bat (the logged Part-2 correction; writes test_p2corr/, never test/).
make_edt_tables.py test refuses unless this Part reads FROZEN and quotes the scoring hash below. Part 5
(crossfit) uses no validation or test recording and runs independently.
2026-10-07 00:23 -0400 (local session): Part 4 FROZEN (amendments P1-P5; scoring hash 70d11404964b); test_final.bat launched after this commit.

# Part 5 (FROZEN 2026-10-06 23:41 -0400): internal replication of Part 4 on the training pool

Text written 2026-10-06 about 23:00 -0400, before any Part-4 validation output existed. The seed-42
validation rows of the head variants were read afterwards (about 23:35); this text was not changed.
Frozen before run_crossfit.py was run on any data.
Scored mechanically by make_crossfit_tables.py (prereg_crossfit_rows.tex). Run once: crossfit.bat.

CF1-CF3 (internal replication on the training pool; secondary). SPRSound FIT, the five patient folds of
run_seed for every seed; each head (sq, det, edt, jit) is trained on four folds with its frozen E*
(training seed seed*10+k) and executed on the held-out fold on identical cycle sets (run_crossfit.py,
scored by make_crossfit_tables.py; 2000-replicate patient-cluster bootstrap over the FIT patients):
  CF1. detector+edt minus detector+sq diagnosis: point >= +0.05, CI > 0, all five seeds > 0.
  CF2. search-space accuracy (mean over the 30 non-detector candidates) edt minus jit: point >= +0.03,
       CI > 0, all five seeds > 0.
  CF3. annotated cycles, edt minus sq diagnosis: point >= -0.03 and lower 95% bound >= -0.08.
  Disclosure: E* for each variant was chosen by the loss on these same held-out folds for seed 42 (one
  scalar per variant); validation and test recordings are not used.

## Log
2026-10-06 23:41 -0400 (local session): Part 5 FROZEN; crossfit.bat launched immediately after.

# Part 6 (FROZEN 2026-10-07 09:06 -0400): the composed cascade

Design and code: pv3/lseg.py (joint frame tagger, `joint=True`), run_compose.py (runner),
make_compose_tables.py (scoring), probe_diag_from_find.py (composability probe). No Part 1-5 code
changes. Scored mechanically by make_compose_tables.py (prereg_compose_rows.tex). Run once: compose_test.bat.

## Disclosures
1. Every Part 1-5 test result is known (paper_v5). Part 6 is motivated by them (test-informed motivation):
   findings F1 under every executed method stayed far below annotated cycles (SPRSound test: status-quo
   heads on detector cycles 0.231, guarded SC repair 0.274, annotated cycles 0.808), and on SPRSound no
   head executed on the detector's cycles reached the majority-class floor (test: constant 0.695;
   status quo 0.588, detector-trained 0.680, jitter-trained 0.674, search-trained 0.644, grid 0.640).
2. No Part-6 code path (frame tagger, decoder, composition) has been executed on any test split.
3. Development used FIT and VALIDATION only: dev_lseg.py (seed 42; learned segmentation with the sq/edt
   heads), dev_cotrain.py (seed 42; heads trained on the learned step's cross-fitted cycles: no gain beyond
   the learned step, SPRSound findings F1 +0.019, diagnosis 0.777 vs search-trained heads on detector cycles
   0.834; dropped), dev_joint.py (seed 42; the joint tagger labels its own units as well as the heads do),
   dev_compose.py (seeds 42, 123; consumers: logistic regression 0.851, tree 0.818, annotation rule 0.822 on
   SPRSound; the logistic regression was chosen), and run_compose.py on VALIDATION for five seeds (three
   times: see 5 and the review below). The tagger hyperparameters (pv3/lseg.py LS) are the first values written; no override was ever
   passed and the decoding thresholds are untuned.
   An independent code review before the freeze (no leakage found) led to four changes, after which the
   five-seed validation run was repeated and the thresholds recomputed (unchanged): decoded unit times carry a
   1e-3-frame offset so that pooling uses exactly the decoded frames (float rounding had shifted 19 of 300
   boundaries by one frame); decoded units are capped at the heads' cycle cap (60 on CirCor); cuDNN is set
   deterministic; the scoring hash covers every method and scoring file and is checked before the test split
   is read, and a second test run is refused.
4. The composability probe (probe_diag_from_find.py) read FIT and VALIDATION annotations: accuracy of the
   annotated finding-set -> diagnosis map, FIT / VALIDATION: SPRSound 1.000 / 0.981, CirCor 1.000 / 0.998,
   ICBHI 0.803 / 0.903 (equal to the majority on both).
5. Gate 2 (below) was added after the first five-seed validation run, on a label-provenance finding and not
   on a result: CirCor has no time-stamped murmur annotations, and its per-cycle finding is the patient's
   murmur timing repeated on every annotated segment (phasechain data/circor.py), so a diagnosis composed
   from CirCor findings is circular. CirCor's composed diagnosis was favourable on validation (0.840 vs
   status quo 0.793, search-trained 0.787, constant 0.711); gate 2 removes it from scoring and it is
   reported as exploratory only.
6. A prior-art check (2026-10-07; verified references) found: composing a recording label from detected
   units is done on CirCor by McDonald et al. (CinC 2022), the SPRSound record labels follow the presence
   of continuous/discontinuous adventitious sounds by definition, and training the label predictor on
   cross-fitted predicted concepts is the sequential concept-bottleneck mode (Koh et al., ICML 2020) with
   stacking (Wolpert 1992). The novelty claimed is the executed, pre-registered per-step measurement, not
   the rule or the training mode.

## Method (fixed before the five-seed validation run)
Joint frame tagger (pv3/lseg.py, LS): LayerNorm, dropout 0.1, Linear 768->128, GELU, 2-layer BiGRU (128 per
direction, dropout 0.2), per frame three outputs: inside a unit and unit start (sigmoid, BCE with positive
weights clamped to [0.2, 20] and [1, 50]; start targets with +-1 frame tolerance) and the finding class
(softmax, cross-entropy on frames inside annotated units with a valid label; where units overlap the later
one labels the frame). AdamW lr 1e-3, weight decay 0.01, OneCycle, 40 epochs, batch 32, training seed =
classifier seed; trained on FIT only (dev and test alike, like the Part-4 heads).
Decoding: runs of inside probability > 0.5, split at local maxima of start probability > 0.5 at least two
frames apart; units shorter than 0.15 s dropped; at most min(max_seg, max_gt) units (16 ICBHI/SPRSound, 60 CirCor).
Findings: each unit's finding = argmax of its mean frame log-probability; every unit is a reported finding
(precision-aware findings F1 of Part 3 amendment A3, R.delivered_prf, IoU >= 0.5).
Composability gates (FIT annotations only; computed by run_compose.py): gate 1, the annotated finding-set
-> diagnosis map beats the FIT majority by >= 0.10 in FIT accuracy; gate 2, at least 5% of FIT recordings
with >= 2 labelled units carry more than one finding class. Validation values: SPRSound 1.000 vs 0.738,
mixed 0.179 (composed, scored); CirCor 1.000 vs 0.759, mixed 0.000 (composed, exploratory); ICBHI 0.803 vs
0.803 (findings only).
Composed diagnosis: per recording, presence of each finding class = the maximum over its units of the unit's
class probability (0 without units); multinomial logistic regression (C = 1, lbfgs, max_iter 5000) fitted on
FIT presence from five patient-fold cross-fitted taggers (clf.patient_folds(seed), tagger seeds seed*10+k).
Comparators (same recordings, same seed): status-quo (sq) and search-trained (edt) Part-4 finals executed on
the detector's and on annotated cycles; the majority constant (FIT + VAL majority in test mode, as Parts
3-4); the Part-3 guarded SC repair's findings F1 under sq heads (Part-3 test files, five seeds).
Executed blame (reading): the composed diagnosis re-run with annotated units carrying the tagger's own labels
(segmentation fixed) and with the annotated presence (segmentation and labelling fixed); each composed error
is blamed on segmentation if the first fixes it, else on labelling if the second fixes it, else on the rule.

## Confirmatory hypotheses (test splits; five seeds 42, 123, 456, 789, 1234; paired within seed; 2000-replicate patient-cluster bootstrap; "CI > 0" = the whole 95% interval above 0)
Thresholds by the Part-3 rule from the five-seed validation run (paper_out/compose_thresholds.json): a
hypothesis qualifies if its validation difference is positive with CI > 0, and its threshold is
min(margin, 0.5 x the validation point floored to 0.01); otherwise it is reported only.
C1 (co-primary). Every dataset, findings F1, composed cascade minus sq heads on the detector's cycles:
point >= t (ICBHI 0.08, SPRSound 0.10, CirCor 0.10), CI > 0, and all five seed-paired differences > 0.
Validation: +0.179 [+0.121, +0.279], +0.384 [+0.323, +0.447], +0.313 [+0.266, +0.359]; 5/5 seeds each.
C2 (secondary). Findings F1, composed minus the Part-3 guarded SC repair (sq heads): point >= t, CI > 0
(SPRSound t 0.05, CirCor t 0.05; ICBHI reported only: validation +0.034 [-0.057, +0.122] over four seeds does
not qualify). Validation SPRSound +0.305 [+0.254, +0.354] (five seeds), CirCor +0.124 [+0.091, +0.157] (seed 42
only: the other validation SC files do not exist for CirCor).
C3 (co-primary). SPRSound diagnosis accuracy, composed minus sq heads on the detector's cycles: point >= 0.05,
CI > 0, all five seed-paired differences > 0; guard: diagnosis macro recall, composed minus sq, >= -0.02
(point; its CI is reported). Validation +0.106 [+0.056, +0.153], 5/5 seeds; guard +0.088.
C4 (secondary). SPRSound diagnosis accuracy, composed minus the majority constant: CI > 0.
Validation +0.117 [+0.024, +0.221].
C5 (secondary). SPRSound diagnosis accuracy, composed minus edt heads on the detector's cycles: point >= -0.03
and lower 95% bound >= -0.08 (the non-inferiority rule of E3 and E5). Validation +0.010 [-0.038, +0.055].

## Reported, not scored
C6. SPRSound, composed (consumer fitted on cross-fitted predicted presence) minus the annotation rule (a tree
fitted on annotated FIT presence) applied to predicted presence (validation +0.027 [+0.004, +0.053]).
C7. Executed blame shares of composed SPRSound errors (validation: 177 errors over five seeds; segmentation
0.50, labelling 0.44, rule 0.06). The consumer was fitted on soft presence, so the last substitution feeds it
binary presence it never saw; the same shares with the annotation rule in that substitution are also reported
(validation: labelling 0.49, rule 0.01). Also: share of the detector-to-annotated findings gap closed; the tagger's
labels on annotated units; macro recall of every displayed arm; CirCor composed diagnosis (exploratory,
circular labels); per-seed values.
Multiplicity: C1 (all three datasets) and C3 are co-primary as an intersection: the Part-6 method claim
needs all four to pass, so no alpha adjustment is made; C2, C4 and C5 are secondary and uncorrected.

## Predicted outcomes (test, five seeds; central guesses, not scored)
Findings F1, composed: ICBHI 0.38-0.46, SPRSound 0.50-0.65, CirCor 0.50-0.57 (sq on detector cycles: 0.275,
0.231, 0.253). SPRSound composed diagnosis 0.64-0.80: every head lost 0.10 to 0.24 from validation to test,
and the composed cascade may lose as much.

## Honest outcome statements, written in advance
1. C1 and C3 pass and C4 passes: composing the diagnosis from detected findings serves both consumers and
   clears the majority-class floor that no Part-4 head cleared on the detector's cycles.
2. C1 and C3 pass, C4 misses: the composed cascade improves on the status quo for both consumers but does not
   show usefulness against the floor on the SPRSound test split; the floor caveat stays in the paper.
3. C1 passes, C3 misses: the learned step serves the findings, but the composed diagnosis does not carry
   to the SPRSound test split; the method claim is confined to the findings.
4. C1 misses on any dataset: the validation gain of the learned step does not transfer there; reported as such.

## Analysis plan
compose_test.bat runs run_compose.py with PV3_TEST=1 for ICBHI, SPRSound and CirCor (five seeds each), then
make_compose_tables.py paper_out test. run_compose.py refuses unless this Part reads
"# Part 6 (FROZEN YYYY-MM-DD HH:MM +-hhmm", compose_thresholds.json exists and predates the freeze, and no
test/compose file predates it; make_compose_tables.py test refuses unless the scoring hash below appears in
this text, the thresholds exist, five seeds are present and the Part-3 SC files exist for all five seeds.
The test splits are read once; nothing is re-run except a logged crash fix.
Scoring hash: c89fa8930886 (run_compose.py, make_compose_tables.py, pv3/lseg.py, pv3/repair.py, pv3/data.py,
pv3/metrics.py, pv3/clf.py, pv3/edt.py; line endings normalised).

## Log
2026-10-07 (local session): Part 6 drafted after the five-seed validation run.
2026-10-07 09:06 -0400 (local session): Part 6 FROZEN after the code review and the repeated five-seed validation run
(thresholds file written 09:05:35 -0400 on the GPU machine); compose_test.bat launched after this commit.

# Part 7 (FROZEN 2026-10-07 09:27 -0400): external replication of the frozen composed cascade on later SPRSound test sets

Design and code: build_spr_ext.py (data build), run_external.py (runner), make_external_tables.py (scoring),
check_ext_build.py (pre-freeze sanity checks), probe_sprsound_external.py (annotation inventory). The method is Part 6
unchanged: run_external.py calls run_compose.py's own functions, trains on the identical FIT recordings with the same
seeds, and the Part-7 hash covers every Part-6 method and scoring file. Run once: external_test.bat.

## Disclosures
1. Part 6's test results are known (read 2026-10-07 about 09:20 -0400): C1, C2, C3, C5 passed; C4 (composed minus the
   majority constant on the 41-patient SPRSound test split) missed with +0.034 [-0.083, +0.158], above the constant on
   every seed. Part 7 was conceived after that read, to test the frozen method on many more unseen patients. It is a
   replication, not a new method; nothing in the method was changed after the Part-6 read.
2. The external data are the SPRSound test sets released for the BioCAS 2023, 2024 and 2025 challenges (already on
   disk with the public SPRSound repository). No model in this project had ever been run on them. Before this freeze
   the following were seen, all from annotations or the build, none from a model: per-set recording and patient
   counts, record-label and event-type distributions (probe_sprsound_external.py), the build logs, and
   check_ext_build.py (per-set recordings, patients, record-labelled class counts, median detector cycles and
   annotated units, recordings without detector cycles).
3. Build (build_spr_ext.py): identical preprocessing, rule-based cycle detector, event parsing, finding and diagnosis
   ids as the BioCAS-2022 data (the 2022 loader's own functions), and the identical frozen AST encoder; re-extracting 48
   BioCAS-2022 training recordings with this path reproduces the stored features exactly (max relative error 0).
   Exclusions by the 2022 loader's rules plus one new rule: 390 files whose name carries no patient number (they
   cannot be patient-clustered or checked for overlap). 2023 has record labels (Poor Quality -> no diagnosis, as in
   2022); 2024 and 2025 have event annotations only, so they are scored on findings only.
4. Patients: none of the external patients appears in BioCAS-2022 train or inter-patient test (by patient number);
   one patient appears in two of the later sets. Counts after exclusions: 2023 824 recordings, 92 patients (784
   record-labelled: Normal 495, CAS 135, DAS 133, CAS & DAS 21); 2024 1598 recordings, 323 patients; 2025 1072
   recordings, 161 patients.

## Method
Part 6 exactly (joint frame tagger, decoding, unit findings, composability gates on FIT, logistic consumer on
cross-fitted FIT presence; FIT only; seeds 42, 123, 456, 789, 1234). Comparators as Part 6: status-quo (sq) and
search-trained (edt) Part-4 finals on the detector's and annotated cycles; the majority constant from FIT + VAL.

## Confirmatory hypotheses (external sets; five seeds; paired within seed; 2000-replicate patient-cluster bootstrap
## within each set; "CI > 0" = the whole 95% interval above 0). Thresholds fixed here (no development data exist).
X1 (co-primary). EACH of BioCAS 2023, 2024 and 2025: findings F1, composed cascade minus sq heads on the detector's
cycles: point >= +0.10, CI > 0, and all five seed-paired differences > 0.
X2 (co-primary). BioCAS 2023 diagnosis accuracy, composed minus sq heads on the detector's cycles: point >= +0.05,
CI > 0, all five seed-paired differences > 0; guard: macro recall difference >= -0.02 (point).
X3 (secondary). BioCAS 2023 diagnosis accuracy, composed minus the majority constant: CI > 0.
X4 (secondary). BioCAS 2023 diagnosis accuracy, composed minus edt heads on the detector's cycles: point >= -0.03 and
lower 95% bound >= -0.08.
Reported, not scored: X5 (composed minus the annotation rule on predicted presence, 2023); executed blame shares of
composed 2023 errors (as Part 6 C7, with both rule variants); macro recall of every arm; per-set levels of every arm;
the tagger's labels on annotated units.
Multiplicity: X1 (three sets) and X2 are co-primary as an intersection (the replication claim needs all four); X3
and X4 are secondary and uncorrected.

## Predicted outcomes (central guesses, not scored)
Findings F1 composed 0.45-0.60 on each set, status quo 0.20-0.27. BioCAS 2023 diagnosis: constant about 0.63 (the
majority share of the record-labelled recordings); status quo 0.50-0.65; composed 0.65-0.78.

## Honest outcome statements, written in advance
1. X1, X2 and X3 pass: the composed cascade replicates on 576 unseen patients across three later releases and clears
   the majority-class floor on the larger 2023 set, which Part 6's 41-patient split could not show.
2. X1 and X2 pass, X3 misses: the gains over the status quo replicate; usefulness against the floor in accuracy is
   still not shown.
3. X2 misses: the diagnosis gain does not carry to a later release; the Part-6 diagnosis result is split-specific.
4. X1 misses on any set: the findings gain does not carry to that release; reported as such.

## Analysis plan
external_test.bat runs run_external.py for the five seeds, then make_external_tables.py paper_out. run_external.py
refuses unless this Part reads "# Part 7 (FROZEN YYYY-MM-DD HH:MM +-hhmm" with the Part-7 hash below in its text, the
stamp is not in the future, and no ext/external_seed*.npz exists; it asserts that the FIT and VAL recordings and their
features are identical to Part 6's. make_external_tables.py refuses without the freeze, the hash or all five seeds.
The external sets are read once; nothing is re-run except a logged crash fix.
Part-7 hash: b5a818f068eb (run_external.py, make_external_tables.py, build_spr_ext.py and every Part-6 hashed file;
line endings normalised).

## Log
2026-10-07 (local session): Part 7 drafted after the Part-6 read and the external build checks.
2026-10-07 09:27 -0400 (local session): Part 7 FROZEN; external_test.bat launched after this commit.

# Part 8 (FROZEN 2026-10-07 20:06 -0400): PhaseChain on a fresh dataset (HF_Lung_V1)

Design and code: build_hflung.py (data build), hf_common.py (runtime registration), run_clf_hf.py (status-quo heads),
run_hf.py (runner), anchor_hf.py (event anchor), make_hf_tables.py (scoring), tests/test_hf_scoring.py, probe_hflung.py,
probe_hf_data.py. The PhaseChain method is Part 6 unchanged (run_compose.py functions); no Part 1-7 file changes.
Run once: hf_test.bat.

## Disclosures
1. All Part 1-7 results are known; Part 8 was designed after them (planned by an independent design panel on
   2026-10-07) to test the paper's claims on data no part of this project has read, and to anchor the pipeline against
   published results.
2. Data: HF_Lung_V1 (Hsu et al., PLOS ONE 2021, doi:10.1371/journal.pone.0254134; https://gitlab.com/techsupportHF/HF_Lung_V1;
   CC BY 4.0). Only the official TRAIN archive has been downloaded (2026-10-07, SHA-256 of the joined train.7z
   960d06f9a9971fecc6bf88091093a898851f6304971bb714e9d7aabc8761b1d2; 7,809 recordings). The TEST archive (1,956 recordings)
   will be downloaded only after this Part is frozen; its SHA-256 and file count will be logged before any model runs on it.
3. No patient IDs exist. Clusters are recording date x device (the README says files with the same date are very likely
   from one subject; dates are randomly shifted for de-identification, possibly per file, which is UNVERIFIED). The
   official split is by recording day; the paper never calls the test set patient-independent. The runner prints the
   number of test clusters that also occur in train.
4. Everything below was developed on the TRAIN folder only: FIT (6,799 recordings, 105 clusters) and VALIDATION (1,010
   recordings, 25 clusters) by the repository's cluster hash. Seen on validation (five seeds): see the dev values under
   each hypothesis. The status-quo heads use the unchanged Part-1 recipe (E* = 4 chosen by 5-fold CV inside FIT; 6 in the
   first run).
   The frame-tagger settings are Part 6's (untuned). The event anchor's seed-42 validation was run once before its
   five-seed run; nothing was tuned from it.

## Definitions (build_hflung.py)
Units: full breath cycles, one per labelled inhalation: [I_k.start, end_k], end_k = the next inhalation's start if it
begins within 4.0 s after I_k ends, else the end of the exhalation joined to I_k (starting between I_k.end - 0.1 s and
I_k.end + 0.5 s), else I_k's end. Unit findings: none / crackle (DAS, label D) / wheeze-type (CAS: Wheeze, Rhonchi,
Stridor) / both, an event belonging to a unit if they overlap by >= min(0.1 s, half the event). Record label: Normal /
CAS / DAS / CAS & DAS from all events of the file (presence-defined, like SPRSound). Audio, detector and AST features as all
other datasets (16 kHz, 20 s padded window, T = 202 frames).
Disclosed change before the freeze: the first definition (inhalation plus a joined exhalation, overlap >= 0.1 s) was used
for one five-seed validation run; an independent code review then found that 18% of adventitious events fell in no unit
and that those units (median 1.26 s) were shorter than the breath cycles the rule-based detector targets (1.5-8 s), which
would inflate its local error by definition. The full-cycle definition was chosen from TRAIN label statistics only
(probe_hf_cycles.py: events in no unit 0.103, files whose unit findings do not reproduce the record label 0.055, unit
median 2.15 s; caps of 2 and 3 s were also computed), labels were rebuilt, the status-quo heads retrained (E* re-selected)
and the validation run repeated; the values below are from the repeated run. First-run values (record-label accuracy
PhaseChain 0.612, status quo 0.483, constant 0.415; P1 AUROC 0.592) are reported here for completeness.

## Arms (same recordings, same seed; all trained on FIT only)
det: status-quo heads (trained on annotated units) on the rule-based detector's cycles. orc: the same heads on annotated
units (executed substitution). lrn: the same heads on PhaseChain's tagger units. cc: PhaseChain (joint tagger units and
findings; record label composed by a logistic regression on per-class unit presence fitted on FIT presence from five
cluster-fold cross-fitted taggers). geo: audio-blind geometry twin (logistic regression on the tagger units' count, mean
and SD duration, coverage and mean gap, cross-fitted the same way). const: the FIT + VAL majority record label (Normal).

## Confirmatory hypotheses (official TEST folder; five seeds 42, 123, 456, 789, 1234; paired within seed; 2000-replicate
## bootstrap resampling CLUSTERS; "CI > 0" = the whole 95% interval above 0)
P1 (co-primary). Local error is a poor guide to consequence: per recording, the detector's local error (share of annotated
units reached by no detector cycle at IoU >= 0.5) is a poor predictor of whether executed substitution (det -> orc)
changes the record label: the seed-averaged AUROC's 95% interval lies inside (0.25, 0.75) (two-sided). Validation: 0.616 [0.576, 0.657]; 61% of annotated units
are unreached while 15% of record labels change.
P2 (co-primary). Record-label accuracy, PhaseChain minus status quo (cc - det): point >= 0.04 (t by the Part-3 rule),
CI > 0, all five seed-paired differences > 0; guard: macro recall difference >= -0.02 (point). Validation: +0.098
[+0.010, +0.182], seeds +0.116 +0.101 +0.137 +0.135 +0.002 (5/5, one marginal: the all-seeds clause may bind); guard +0.033.
P3 (co-primary). PhaseChain minus the majority constant (cc - const): CI > 0. Validation: +0.204 [+0.050, +0.356].
P4 (secondary, anchor). Inhalation event F1 (HF_Lung_V2 rule: one-to-one matching at Jaccard >= 0.5, pooled; same-class
overlapping ground-truth events merged) >= t, lower bound > 0; t = min(0.80, validation point - 0.05, floored to 0.01)
(not the Part-3 rule). Validation: 0.804 [0.714, 0.879]; published on the test split
(V2 rule) 0.856. Exhalation, CAS and DAS event and segment F1 are readings against the published values.
P5 (secondary). PhaseChain minus the geometry twin: CI > 0. Validation: +0.205 [+0.055, +0.354].
P6 (secondary). Findings F1, PhaseChain minus status quo: point >= 0.10, CI > 0. Validation: +0.275 [+0.150, +0.363].
P7 (secondary). PhaseChain minus status-quo heads on the same learned units (cc - lrn), the consumer alone: CI > 0.
Validation: +0.067 [+0.004, +0.123], 4/5 seeds.
Multiplicity: P1, P2 and P3 are co-primary as an intersection (the Part-8 claim needs all three); P4-P7 secondary,
uncorrected. The composability gates are reported (validation: map 0.960 vs majority 0.352, mixed 0.276)
but do not condition any hypothesis: P2-P7 apply unconditionally. The constant is the FIT + VAL majority in both modes.
## Reported, not scored
Oracle gap (orc - det; validation +0.043 [+0.010, +0.063]); signed two-step Shapley blame with the annotation rule as
consumer (validation: segmentation net +0.035, labelling net +0.343 of record labels; errors introduced 0.011 and 0.015);
ordered executed blame of PhaseChain errors (validation: segmentation 4%, labelling 84%, rule 12%); macro recall of every arm; per-class event and segment F1
against published values (frame rate ~10 per second vs 31-62 published, so approximate); Littmann-only (steth_) P2 and P3
signs; number of test clusters and of test clusters shared with train. If the test split has fewer than 10 clusters,
every Part-8 interval is reported as descriptive and no hypothesis is scored.

## Predicted outcomes (central guesses, not scored)
Record-label accuracy: PhaseChain 0.55-0.65, status quo 0.45-0.55, constant 0.35-0.42. Findings F1: PhaseChain 0.40-0.50,
status quo 0.15-0.22. P1 AUROC 0.55-0.68. Inhalation event F1 0.75-0.82.

## Honest outcome statements, written in advance
1. P1, P2, P3 pass: on a fresh, independently annotated adult dataset, local segmentation error is a poor guide to its cost,
   and PhaseChain beats both the status quo and the majority constant; the paper's two central claims generalise beyond
   SPRSound and its small test split.
2. P2 and P3 pass, P1 misses: PhaseChain's gains replicate, but on this dataset local error does track consequence; the
   local-versus-consequential claim is dataset-dependent.
3. P2 or P3 misses: PhaseChain's record-label gain does not carry to this dataset; reported as such.
4. P4 misses: the frozen 10 fps features fall short of the published segmenters; the anchor is reported as a limitation.

## Analysis plan
After this freeze: (1) the user is asked for permission to download test.7z.001-003 (about 235 MB) from the same
repository; (2) download, join, record the SHA-256 and file count in this log; (3) build_hflung.py labels test and feats
test (dataset hflung_test = train rows verbatim + test rows); (4) hf_test.bat: run_hf.py and anchor_hf.py with PV3_TEST=1
(both refuse unless this Part reads FROZEN with the hash below, the stamp is not in the future, hf_thresholds.json predates
the freeze, and no test output exists; run_hf.py asserts identical FIT/VAL recordings and features), then
make_hf_tables.py test. One read; nothing re-run except a logged crash fix (PV3_CRASHFIX=1 re-runs only missing seeds).
Both test-mode scripts also require exactly the five seeds, refuse if any of their test outputs exists, check the
artifact fingerprint below (the repository's preprocessing, cycle detector, encoder and configs; the development labels,
features and ids; the stopping epoch, the five head finals and the thresholds file), and assert identical FIT/VAL
recordings and features; run_hf.py stores a FIT probe of each seed's tagger to check determinism against development.
Pre-freeze code review (2026-10-07, independent agent; no leakage, no critical issue): fixes applied before the freeze:
letters-only macro names, wider scoring hash, the definition change above, hard checks in the test build (known label
codes, every wav labelled, no failed rows, no id clash with train), one-read guards for both scripts, the artifact
fingerprint, anchor merging of same-class overlaps, alignment asserts in the scorer, and a two-sided P1.
Part-8 hash: fbfd6ed87b52
Artifact fingerprint: da8dc2df5c4a

## Log
2026-10-07 (local session): Part 8 drafted after the five-seed validation run.
2026-10-07 (local session): first five-seed validation run; code review; definition change; repeated validation run
(thresholds file written 20:04:38 -0400).
2026-10-07 20:06 -0400 (local session): Part 8 FROZEN; next: ask the user for permission to download the test archive.
2026-10-07 ~20:15 -0400 (local session): the user approved the test download; test.7z.001-003 downloaded and joined, SHA-256
6ea773086c5c705d774b1c0307aed07dc6348c41934b8e61c6215ce5ca92d75f, 1,956 wav and 1,956 label files; hf_test.bat launched (build, then the single read).
Logged launcher issue: run_hf.py completed all five test seeds (outputs written, HF_DONE TEST printed) but returned a non-zero
exit code at interpreter shutdown; hf_test.bat's failure branch then stopped before anchor_hf.py and make_hf_tables.py.
Nothing was re-run: anchor_hf.py (which had not read the test split) and make_hf_tables.py test were then run once, unchanged.
2026-10-07 (local session, after the read; referee follow-up): the launcher hf_test.bat (test download, join, hash, build
and the single read) is not in the Part-8 hash; every script that reads test data (build_hflung.py, run_hf.py, anchor_hf.py,
make_hf_tables.py and their imports) is. Its file time in this repository is 2026-10-07 20:18:04 -0400, after the 20:06
freeze stamp, and no edit to it after the freeze was logged, so whether it was edited after the freeze (for example to add
the approved download steps) is not recorded. Its current content calls only the hashed scripts, unchanged. Running the
anchor and scorer by hand is a deviation from 'Run once: hf_test.bat' that the crash-fix clause does not cover; nothing
was re-run.
2026-10-07 (local session, after the read): make_hf_extra.py added (post-hoc; not hashed, scores nothing). It reads
hf_summary.json, hf_thresholds.json and the saved test predictions and writes paper_v6/numbers_hf_extra.tex: signed bounds
for difference intervals, P1's pass band and P4's pass mark as macros, and per-seed readings (status-quo accuracy per
seed: one seed collapsed below the constant; PhaseChain minus status-quo heads on annotated cycles per seed).

# Part 9 (FROZEN 2026-10-07 22:40 -0400): PhaseChain against a strong whole-recording classifier; cross-dataset transfer as readings

Design and code: run_transfer.py (runner), make_transfer_tables.py (scoring), tests/test_transfer_scoring.py. PhaseChain
is the Part-6 method unchanged (run_compose.py functions). No earlier file changes. Run once: transfer_test.bat.

## Disclosures
1. Designed after all Part 1-8 results, in response to an independent review panel (2026-10-07) whose agreed weakness was
   the absence of a strong whole-recording classifier. Planned as a transfer study first; development showed every
   method transfers poorly across the two datasets (validation balanced accuracy 0.27-0.38 against 0.25 chance), so
   transfer is reported as readings and the confirmatory tests are the in-domain comparisons. Stated here before the read.
2. The test targets were already read by other models in earlier parts: SPRSound 2022 inter-patient test (Parts 1-6),
   SPRSound BioCAS 2023 (Part 7), HF_Lung test (Part 8). PhaseChain's own-dataset accuracy on each is therefore known
   (Part 6 0.729, Part 7 0.672, Part 8 0.619; this runner reproduces those models deterministically). The clip classifier,
   the transfer models and every contrast below have never been evaluated on any test target.
3. Development used FIT and VALIDATION only (SPRSound VAL 251 recordings, 42 patients; HF_Lung VAL 1,010 recordings,
   25 clusters), five seeds; the run was repeated once to add the own-dataset PhaseChain arm (no other change).
4. The clip classifier was not tuned: one architecture (LayerNorm, linear 768->256, GELU, attention pooling over frames,
   linear to 4 labels, dropout 0.2), AdamW lr 1e-3, weight decay 0.01, batch 32, plain cross-entropy (as the composer);
   epochs by 5-fold CV inside each dataset's FIT (seed 42): HF_Lung 4, SPRSound 10 (transfer/clip_epochs.json).

## Arms (five seeds 42, 123, 456, 789, 1234; same recordings, paired within seed)
pc_own / clip_own / const_own: PhaseChain, the clip classifier and the majority label, trained on the TARGET's own FIT.
pc / clip / sq / const (transfer readings): trained on the OTHER dataset (sq = that dataset's status-quo heads on the
target's detector cycles).

## Confirmatory hypotheses (record-label accuracy, PhaseChain minus clip, own-dataset arms; 2000-replicate bootstrap over
## the target's patients, clusters on HF_Lung)
Rule (pre-declared in make_transfer_tables.py): superiority (CI > 0) if the matching validation difference had CI > 0,
otherwise non-inferiority (point >= -0.03 and lower 95% bound >= -0.08, the rule of E3, E5 and C5). Validation:
HF_Lung +0.066 [-0.040, +0.186] (PhaseChain 0.619, clip 0.554; seeds +0.066 +0.086 +0.096 +0.119 -0.040);
SPRSound +0.028 [-0.009, +0.072] (0.832 vs 0.804). Both intervals include zero, so all three tests are non-inferiority:
B-HF   HF_Lung test: PhaseChain minus clip, point >= -0.03 and lower bound >= -0.08.
B-SPR22 SPRSound 2022 inter-patient test: same rule.
B-SPR23 SPRSound BioCAS 2023 test (record-labelled recordings): same rule.
Multiplicity: three secondary tests, uncorrected; the Part-9 claim ("PhaseChain is not worse than a strong
whole-recording classifier while also giving findings and step blame") needs all three.
## Reported, not scored
Macro recall of every arm and of the B contrasts; transfer accuracy and macro recall of pc, clip, sq and const in both
directions (HF -> SPRSound targets, SPRSound -> HF target) and PhaseChain minus clip under transfer, with intervals.
Validation transfer readings: HF -> SPRSound accuracy PhaseChain 0.363 vs clip 0.649 (macro 0.361 vs 0.382); SPRSound ->
HF 0.421 vs 0.339 (macro 0.266 vs 0.317).

## Honest outcome statements, written in advance
1. All three pass: PhaseChain is not worse than a strong whole-recording classifier on either dataset, while also
   delivering findings and executed step blame, which the classifier cannot.
2. One or more fail: on that test target a strong whole-recording classifier beats PhaseChain on the record label; the
   paper says so and confines PhaseChain's advantage to findings and step blame there.
3. Transfer (readings): if PhaseChain transfers worse than the clip classifier in either direction, the paper states that
   composition does not buy cross-population robustness.

## Analysis plan
transfer_test.bat: run_transfer.py with PV3_TEST=1 (refused unless this Part reads "# Part 9 (FROZEN YYYY-MM-DD HH:MM
+-hhmm" with the hash and artifact fingerprint below, exactly the five seeds, and no transfer/test output exists), then
make_transfer_tables.py test (refused unless frozen with the hash). One read; nothing re-run except a logged crash fix.
Part-9 hash: b64305029432
Artifact fingerprint: 449171c20247

Pre-freeze code review (independent agent, 2026-10-07; no critical issue, no leakage): fixes applied before the freeze:
wider hash (incl. the launcher) and artifact fingerprint (features, ids and labels of every target dataset, the original
repository's aggregator and heads, the development outputs, head finals, clip epochs, thresholds); an assertion that the
record-label ids mean the same in both datasets (checked on SPRSound FIT); config equality asserts; FIT/VAL identity check
for HF_Lung; a STARTED marker and a crash fix that re-runs only missing seeds; outputs saved before anything is printed and
stamped with the hash; the scorer checks the hash, the target set, and reports how often PhaseChain's own-dataset test
predictions reproduce those of Parts 6-8 (any mismatch is a deviation, reported).

## Log
2026-10-07 (local session): Part 9 drafted after the repeated validation run.
2026-10-07 22:40 -0400 (local session): Part 9 FROZEN; transfer_test.bat launched after this commit.

# Part 10 (FROZEN 2026-10-08 11:04 -0400): Acting on blame. Does executed blame pick the step whose REAL annotation upgrade pays more, and which 2 seconds should a clinician re-listen to?

Code (all in the frozen hash below): part10_gate.py (hash, artifact fingerprint, freeze gate), part10_common.py
(verbatim copies of patient_folds, unit_presence, annotated_presence and the Part-9 clip classifier; a test checks
token identity), part10_rules.py (decision rules and outcomes, shared by rehearsal and scorer), run_alloc.py (grid
runner: rehearsal, cf and hftest modes), run_triage.py (listen-again triage), build_spr_intra.py (clean data),
make_part10_rehearsal.py (rehearsal -> constants), score_part10.py (two-stage scorer), make_part10_tables.py and
make_fig_part10.py (paper inputs), freeze_part10.py, launchers p10_runA/B/C.bat; tests/test_part10.py. Design record:
docs/PART10_BRIEF.md, docs/PART10_SYNTHESIS.md (prior-art search, adversarial design critique, synthesis), and
docs/PART10_REVIEW_FIXES.md (independent pre-freeze review of this text and the code; every verified issue was fixed or
is disclosed below). No earlier file changes.

## Disclosures
1. Designed after all Part 1-9 results, in response to review panels whose agreed request was a pre-registered test of
   blame-guided REAL fixes on clean data. The closest prior practice is "ceiling analysis" (Ng, Machine Learning
   Yearning ch. 53-56; CS229 slides): plug in a perfect output for one component, re-run, and work on the component
   with the largest jump (ch. 55), or on the component farthest from perfect (ch. 56). The search recorded in
   PART10_SYNTHESIS.md found no study comparing the ceiling-analysis rule with the local-gap rule head to head on real
   component upgrades scored out of sample; nearby work validates attribution by acting on it in other ways (per-instance
   repair of agent trajectories; Shapley values over real module upgrades scored in sample). Executed blame here is
   ceiling analysis with a two-step Shapley split; L1 below is the ch. 56 rule (perfect performance as reference).
2. Clean data. The SPRSound BioCAS-2022 INTRA-patient test set (379 recordings, 162 patients, all of whom also appear in
   train2022) was never read by Parts 1-9; only its record-label counts were looked at during the inventory (Normal 241,
   DAS 75, CAS 42, CAS & DAS 19, Poor Quality 2). It is built (build_spr_intra.py, freeze-gated) only after this freeze.
3. Out-of-patient outcomes. Every outcome is read on recordings whose patient (SPRSound) or date-device cluster
   (HF_Lung; clusters only approximate patients) was held out of every model, composer, constant and decision that scores
   it (outer groups g = md5('part10outer_<id>') mod 5). SPRSound outcomes: FIT rows plus the intra-patient rows of
   patients who are NOT validation patients (the rehearsal read realized gains on validation recordings, so those
   patients' other recordings are excluded; the builder prints the counts). VALIDATION rows are never outcomes. FIT
   recordings were training data in earlier parts, but no Part-10 outcome (the realized gain of a real upgrade of a
   decoupled pipeline) has been computed on any of them. HF_Lung (arena A2): outcomes are FIT rows of the train folder;
   decisions use all HF VALIDATION rows (clusters disjoint from FIT). The HF_Lung test set, read once in Part 8, enters
   only S7, labelled as re-use.
4. Rehearsal (development): FIT -> VALIDATION only, VALIDATION split by patient into halves (md5('part10_<id>') mod 2;
   decide on one half, score the other, swap). Iterations, in order: a 4-level grid (5 seeds, SPRSound; no probabilities)
   08:29-08:40; the 5-level grid with probabilities (10 seeds, SPRSound) about 09:00-10:00; the final fields (L2/L3
   inputs) on SPRSound (10 seeds) and HF_Lung (5 seeds) 09:35-11:20; triage 5 seeds (first script) 08:50-09:03, and the
   refactored script about 09:35 and again with the final code before this freeze (identical numbers required). The
   constants below were set from the final rehearsal by the rules in make_part10_rehearsal.py; the rehearsal results are
   listed in the block below.
5. The pipeline under test is a DECOUPLED PhaseChain (segmenter and labeller trained separately so that each step can
   receive more annotation independently). Anchor: at full data its validation accuracy is 0.819 vs joint PhaseChain 0.832 (same seeds [42, 123, 456, 789, 1234]; tolerance 0.02: met). If the anchor is not met, every claim says "a decoupled
   PhaseChain".
6. Changes after the independent pre-freeze review (docs/PART10_REVIEW_FIXES.md): (a) the triage comparator set is the
   best of {least-confident unit, highest abnormal frame probability, clip attention}, as in the design record; an
   earlier draft had left the abnormal-probability guide out after seeing that it ties V* on the rehearsal. With it in,
   the P2 gate fails (below), so triage is NOT a primary; its comparisons with the two other guides are secondary tests
   (S8, S9) and the tie is reported. (b) The secondary analyses S4-S6 of the design record (forecast rank, easy-first
   partial-substitution curves, attainable-blame rule) were dropped before this freeze because they were not
   implemented; S4 below is a different test. (c) The attainability ratio is a reading only: the labelling oracle feeds
   the composer yes/no presence it never saw in training, so its "oracle jump" is not a ceiling (negative in a share of
   states, reported); the confirmatory real-fix contrast is S3/S4. (d) The arena-gate stakes criterion is state-level.
   (e) Collapse flags are computed on the outcome records per model; annotation spend is counted in recordings per arena.

## Levers and cells
Fractions of training clusters for each step: 1/16, 1/8, 1/4, 1/2, 1 (nested per seed and outer group; the two steps'
subsets drawn independently). Action = double one step's annotated clusters (real retraining of that step, composer
refit on cross-fitted presence). Decision states: both fractions <= 1/2 (16 states). Cell = (arena, outer group, seed,
state). Seeds (frozen in the constants and enforced by the runners and the scorer): A1 42, 123, 456, 789, 1234, 2024, 7, 99, 314, 2718; A2, S7 and triage
42, 123, 456, 789, 1234. G = 5 outer groups in both arenas.

## Rules (part10_rules.py; read on DEV_g only)
Blame: phi_seg - phi_lab = M10 - M01 (two-step Shapley with the state's composer as consumer; it prefers the step whose
single-step oracle fix scores higher; ties go to labelling). Local rules: L1 = ch. 56 gap (1 - event F1 vs 1 - unit
accuracy); L2 = commensurable event loss (annotated adventitious units lost at segmentation, i.e. no segmenter unit
matches them one-to-one at IoU >= 0.5, vs lost at labelling, i.e. matched but mislabelled); L3 = error analysis by parts
without re-running (wrong records attributed to an unreached adventitious unit, else to a mislabelled reached one); L4 =
trend (larger relative fall of the L1 error in the step's previous doubling; falls back to L1 at the smallest fraction).
DRG = pilot retraining (the action with the larger realized gain on DEV_g). ALab / ASeg = constants. Unif = the step
with the smaller fraction (ties alternate by seed parity).
Selection rules applied to the rehearsal (make_part10_rehearsal.py): R* = the local rule (L1-L4) with the highest mean
realized gain; always-k* = the better constant; currency (accuracy or minus multiclass Brier) and confidence multiplier
m in {0, 1, 1.5} maximise the rehearsal z of blame vs R* among pairs with >= 10 contested-and-confident cells; arena
gate = >= 10 such cells AND state-level stakes >= 0.005 (mean over states of |mean over seeds and halves of G_seg -
G_lab|); triage V* = the better of {flip probability, EVSI (the expected value of the re-listen under the model's own
posterior)}, C* = the best of the three guides, P2 enters only if V* - C* has patient-bootstrap z >= 1.
Frozen values: A1 SPRSound: currency brier, m 1.5, R* L4, always-k* ALab, gate PASS; A2 HF_Lung: currency brier, m 1.5, R* L2, always-k* ALab, gate PASS; triage V* evsi, C* abn, P2 gate FAIL (triage secondary).

## Rehearsal results (VALIDATION halves; these set the frozen values)
SPRSound (A1), seeds [7, 42, 99, 123, 314, 456, 789, 1234, 2024, 2718]:
  acc: mean realized gain per rule blame +0.0132 L1 +0.0007 L2 +0.0010 L3 +0.0008 L4 +0.0029 DRG +0.0140 ALab +0.0149 ASeg +0.0004 Unif +0.0119; hindsight best +0.0237; R* L4; stakes (state-level) 0.0152
     attainability seg 0.012 lab 0.783 (reading; labelling oracle not a ceiling)
     blame vs L4, m 0.0: cells 158, T +0.0154, SE 0.0077, z +2.00
     blame vs L4, m 1.0: cells 68, T +0.0264, SE 0.0134, z +1.97
     blame vs L4, m 1.5: cells 45, T +0.0277, SE 0.0181, z +1.53
     blame vs L1 (m 0): cells 119, T +0.0257, z +2.81
     blame vs ALab (m 0): cells 173, T -0.0031, z -0.50
     blame vs DRG (m 0): cells 138, T -0.0025, z -0.32
  brier: mean realized gain per rule blame +0.0155 L1 +0.0025 L2 +0.0027 L3 +0.0019 L4 +0.0068 DRG +0.0231 ALab +0.0246 ASeg +0.0014 Unif +0.0177; hindsight best +0.0298; R* L4; stakes (state-level) 0.0232
     attainability seg 0.038 lab 2.016 (reading; labelling oracle not a ceiling)
     blame vs L4, m 0.0: cells 174, T +0.0161, SE 0.0102, z +1.58
     blame vs L4, m 1.0: cells 58, T +0.0474, SE 0.0220, z +2.16
     blame vs L4, m 1.5: cells 38, T +0.0646, SE 0.0266, z +2.43
     blame vs L1 (m 0): cells 90, T +0.0465, z +3.23
     blame vs ALab (m 0): cells 228, T -0.0127, z -2.12
     blame vs DRG (m 0): cells 159, T -0.0152, z -2.61
  frozen: currency brier, m 1.5, R* L4, always-k* ALab, rehearsal z 2.43, gate PASS
HF_Lung (A2), seeds [42, 123, 456, 789, 1234]:
  acc: mean realized gain per rule blame +0.0343 L1 +0.0212 L2 +0.0329 L3 +0.0109 L4 +0.0215 DRG +0.0299 ALab +0.0365 ASeg +0.0004 Unif +0.0124; hindsight best +0.0467; R* L2; stakes (state-level) 0.0407
     attainability seg undefined lab 0.126 (reading; labelling oracle not a ceiling)
     blame vs L2, m 0.0: cells 17, T +0.0133, SE 0.0186, z +0.71
     blame vs L2, m 1.0: cells 13, T +0.0285, SE 0.0176, z +1.62
     blame vs L2, m 1.5: cells 12, T +0.0253, SE 0.0210, z +1.20
     blame vs L1 (m 0): cells 49, T +0.0426, z +1.70
     blame vs ALab (m 0): cells 7, T -0.0498, z -1.32
     blame vs DRG (m 0): cells 41, T +0.0170, z +0.64
  brier: mean realized gain per rule blame +0.0207 L1 +0.0114 L2 +0.0175 L3 +0.0077 L4 +0.0139 DRG +0.0149 ALab +0.0207 ASeg +0.0004 Unif +0.0053; hindsight best +0.0291; R* L2; stakes (state-level) 0.0285
     attainability seg undefined lab 0.103 (reading; labelling oracle not a ceiling)
     blame vs L2, m 0.0: cells 16, T +0.0322, SE 0.0144, z +2.23
     blame vs L2, m 1.0: cells 16, T +0.0322, SE 0.0144, z +2.24
     blame vs L2, m 1.5: cells 16, T +0.0322, SE 0.0144, z +2.24
     blame vs L1 (m 0): cells 46, T +0.0323, z +2.38
     blame vs ALab (m 0): cells 0, T +nan, z +nan
     blame vs DRG (m 0): cells 54, T +0.0173, z +1.21
  frozen: currency brier, m 1.5, R* L2, always-k* ALab, rehearsal z 2.24, gate PASS
Triage (SPRSound VALIDATION, 5 seeds, 211 records): accuracy none 0.832 voi 0.905 evsi 0.910 conf 0.888 abn 0.907 sal 0.867 rand 0.866 oracle 0.959
  V* evsi; C* abn; V* - C* +0.0028 (z 0.31) -> P2 gated out (triage is secondary: S8, S9); V* - conf +0.0218 (z 2.00); V* - sal +0.0427 (z 3.00); V* - abn +0.0028 (z 0.31)

## Primary hypothesis
P1 (decision; one-sided 0.025, the only primary because the P2 gate failed). On contested-and-confident cells (blame !=
R* and |phi_seg - phi_lab| > m x its 200-draw patient-bootstrap SE on DEV_g), T1 = equal-weight mean over entering
arenas of [mean over cells of the mean per-record difference in realized gain (arena currency) between the action
blame chooses and the action R* chooses], on OUT_g. Two-level bootstrap (10,000; seeds, then patients or clusters within
arena; cells paired). If A2's frozen (seed, group) set is incomplete when scoring starts, A2 does not enter and T1 is A1
alone (stated in the output). Pass: rejection AND guard g1 (accuracy-currency point estimate >= 0 in every entering arena)
AND guard g2 (A1 point estimate on the intra-patient outcome records alone >= 0). Spend guard (wording only): "at equal
cost" is claimed only if blame's mean annotation spend on the P1 cells does not exceed R*'s in that arena.

## Secondary hypotheses (Holm over S1, S2, S3, S4, S7, S8, S9; one-sided 0.025; scored whatever P1 gives)
S1 adaptivity: blame minus always-k* > 0 on cells where they differ (equal-weight over arenas).
S2 no pilot needed: blame minus DRG > -0.01 (arena currency) on cells where they differ.
S3 real-fix contrast, A1 (accuracy): mean over decision states and (seed, group) files of the realized gain of doubling
   labelling annotation minus that of doubling segmentation annotation > 0.
S4 the same on A2.
S7 HF_Lung test replication of P1 (re-used test; full-FIT models, decisions on HF VAL): passes only if the
   cluster-bootstrap p is significant after Holm AND the leave-one-cluster-out jackknife lower bound exceeds 0
   (otherwise its p is set to 1 before Holm).
S8 triage V* minus clip attention > 0;  S9 triage V* minus least-confident unit > 0 (A1 out-of-patient, five seeds;
   one 2.0-s window per record, hop 0.5 s, inside the active span; simulated re-listen: predicted units in the window are
   removed and the annotated events there are added with their annotated findings).

## Readings (no thresholds; computed by the frozen scorer from saved outputs)
Share of P1 cells on which blame chose labelling; always-labelling vs R* and Unif vs R* on the P1 cells; blame vs L1
(accuracy) on cells where they differ; mean realized gain of every rule and of the hindsight-best action; per-seed P1
signs; attainability (realized gain per doubling / first-order oracle jump, defined only above 0.005) and the share of
states with a negative labelling oracle jump; agreement of blame's direction under the annotation-rule consumer;
collapse counts; triage accuracy of every policy including the abnormal-probability guide (V* minus it), random, none
and oracle; accuracy surfaces over the grid (figure).

## Honest outcome statements, written in advance
P1 pass: on the k contested-and-confident cells where executed blame (ceiling analysis) and the strongest local-error
   rule disagreed, the step blame named received the larger out-of-patient gain from a real annotation upgrade. The
   paper reports the share of those cells where blame said "labelling" and how a constant "annotate findings" rule did
   on the same cells; if it did as well, the claim is that blame named the step that real upgrades rewarded while every
   local-error rule named the other one, not that blame adapts per state.
P1 fail: on out-of-patient data, ceiling analysis did not pick better real upgrades than the strongest local-error rule.
S1 fail (expected; the rehearsal showed blame close to "always labelling"): a constant rule did at least as well as
   blame; blame's advantage reflects avoiding the local rules' preference for segmentation, not per-state adaptation.
S1 pass: blame also beat the best constant, i.e. it adapted across states.
S2 pass: blame chose as well as pilot retraining without building either upgrade; fail: pilot retraining chose better.
S3/S4 pass: doubling finding annotation raised out-of-patient record accuracy more than doubling segmentation annotation
   (although segmentation has the larger local error); fail: it did not.
S7: re-use of a test set read in Part 8; it can never rescue P1.
S8/S9 pass: re-listening to the 2 seconds with the highest expected consequence corrected more record labels than
   choosing by clip attention (S8) or by the least-confident unit (S9); in every case the paper also reports the
   abnormal-probability guide, which tied V* on the rehearsal.
No arena enters: P1 is not tested and the paper says so.

## Statistical details
T1 is a mean over cells of per-cell means. m = 0 still excludes cells with blame_diff exactly 0. The S2 margin is in
the arena's currency. Blame vs L1 uses accuracy and 2,000 replicates. L2/L3 use one-to-one matching; the labelling
oracle uses best-IoU (Part 8 gold_labels_on). The triage bootstrap resamples seeds and patients as T1.

## Analysis plan
After the freeze: build_spr_intra.py labels and feats (freeze-gated; sha256 of the three built files printed); then
p10_runA.bat (run_alloc.py cf sprsound, then run_triage.py cf sprsound), p10_runB.bat (cf hflung) and p10_runC.bat
(hftest). Every runner refuses unless this Part reads "# Part 10 (FROZEN YYYY-MM-DD HH:MM +-hhmm" with the code hash,
constants sha256 and artifact fingerprint below, the seeds equal the frozen lists, and no STARTED marker exists; outputs
are written atomically and stamped with the hash. Then score_part10.py decide (prints "Decisions sha256: ...", which is
appended to this Part's log and committed), then score_part10.py score with that value (refused otherwise; every
outcome file is checked before the one-read marker; a second read is refused). Nothing is re-run except a logged crash
fix that runs only missing or unreadable (seed, group) files.
Part-10 hash: e5c36b3b1ea3
Constants sha256: bfdb7c115297dc8436846028e954dea7e531c7775393970bbf12fd6c1dc92140
Artifact fingerprint: 76057d029609

## Log
2026-10-08 (local session): design workflow wf_f324bae3-abb; rehearsal runs; pre-freeze review wf_4afdfba8-0f4 and fixes.
2026-10-08 11:04 -0400 (local session): Part 10 FROZEN; data build and runs launched after this commit.
Decisions sha256: f2a8ada9a20c577bf7c883ab4dc012e2f17971893d2167325d3be4f6e84106eb
2026-10-08 16:50 -0400 (local session): score_part10.py decide run on the copied development files; decisions logged above before any outcome file was opened.
2026-10-08 16:52 -0400 (local session): score_part10.py score run once (single read; marker written after all files checked). P1 PASS (T1 +0.023 [+0.014, +0.034]; A1 +0.040, A2 +0.006 n.s.; g1, g2 hold); S3, S4, S8, S9 PASS; S1, S2, S7 FAIL; P2 not a primary (gate). Paper inputs by make_part10_tables.py and make_fig_part10.py.
2026-10-08 17:51 -0400 (local session): ERRATUM to Disclosure 4 of this Part (frozen text not edited): the rehearsal times were typed from memory. From the GPU-box log timestamps: 4-level grid SPRSound 08:26-08:40, a 4-level HF_Lung run 08:40-09:13 stopped unfinished (not used), 5-level grid SPRSound 08:42-09:26, triage first script 08:46-09:02, final-field rehearsal SPRSound 09:27-10:14 and HF_Lung 09:35-10:40, refactored triage 09:28-09:35, final-code reproduction 10:55-11:01. All before the 11:04 freeze; no constant changes.
2026-10-08 18:37 -0400 (local session): POST HOC (after the single read, from saved outputs; readings, not tests): make_part10_extra.py (unique counts, rule-gain ladder, per-seed signs, annotation-rule direction, all-decision blame shares) and make_part10_posthoc.py (majority floor on outcome sets: SPRSound 0.722, HF_Lung 0.352; full-data pipeline 0.791 / 0.518; accuracy-unit P1 intervals SPRSound +0.008 [-0.007, +0.022], HF_Lung +0.010 [-0.006, +0.028]; never-read guard Brier +0.027 [-0.011, +0.069]; triage policy intervals); figure copy make_fig_part10_final.py adds the floor line and these intervals.

# Part 11 (FROZEN 2026-10-08 23:13 -0400): Ceiling analysis with a learnable segmenter. Does the credit it gives segmentation depend on how the consumer was trained, and does a segmentation learning curve attain it?

Code (all in the frozen hash below; the list is part11_gate.HASHED): run_misled.py (runner: rehearsal and cf modes),
score_part11.py (scorer with one-read marker, manifest and fixed-sequence tests), make_part11_tables.py (paper macros),
make_part11_rehearsal.py (rehearsal -> constants), freeze_part11.py, part11_gate.py (hash, artifact fingerprint, freeze
gate), p11_run.bat; shared helpers from Part 10 (run_alloc.py: load, outer_splits, patient_folds, nested_subsets,
crossfit_models, match_units, save_atomic, start_marker, check_fit_identity; with its imports part10_gate.py,
part10_common.py, hf_common.py; unchanged since the Part 10 freeze, Part-10 hash e5c36b3b1ea3); pv3/__init__.py, data.py,
lseg.py, clf.py, edt.py, repair.py, verifier.py, method.py, outputs.py. The artifact fingerprint covers the original
repository's models/cycle_aggregator.py and models/heads.py, sprsound_labels.jsonl, the two cached E* files, the SPRSound
features and ids, and the Part-10 intra-patient build. Tests (not hashed): tests/test_part11.py. Development-only (not used
by any frozen step): probe_consumer_flip.py, probe_oracle_geometry.py.

## Disclosures
1. Designed after the Part-10 read and after two Part-11 drafts were dropped before any freeze (dropped/hf_timing,
   dropped/circor_outcome; no outcome outside validation was computed for either). The final Part-10 review panel's main
   significance objection was that Part 10 shows a narrow thing: with decoupled frame-level models, segmentation
   annotation has almost no leverage, and ceiling analysis agrees (a small segmentation jump). Ceiling analysis (Ng,
   Machine Learning Yearning ch. 53-56) substitutes a perfect upstream output and credits the step with the change; it says
   nothing about how the downstream model was trained, and Nushi et al. (AAAI 2017) simulate only perfect fixes. Part 11
   uses a segmenter whose annotation can be varied and asks (a) whether the credit depends on how the consumer was
   trained, comparing two consumers of identical architecture, features and annotation that differ in training input,
   in stopping epoch (E* 17 for sq; 26 for lrn and lrn1, Part 4's E* for its detector-trained mixture, on the same
   30-epoch schedule) and in training seed, and (b) whether a segmentation learning curve attains the credit given to the
   status-quo consumer.
2. Closest prior evidence (this project). Part 4 (SPRSound test, read): the oracle-minus-detector gap was +0.152 for the
   status-quo heads and +0.075 for heads trained on the detector's cycles (+0.084 for the search-trained mixture); a
   geometry-only floor on the same test read 0.718 on annotated cycles, 0.657 on detector cycles, constant 0.695 (five
   statistics, fitted on annotated cycles and read unchanged on detector cycles; Part 11's detector comparator is
   refitted). Part 5 (FIT, out of patient, 1,561 recordings): status-quo heads 0.842 on annotated cycles and 0.712 on
   detector cycles (gap 0.130); detector-trained heads 0.836 and 0.784 (gap 0.051); heads trained on jittered annotated
   cycles, which never saw any detector or segmenter output, 0.828 and 0.758 (gap 0.070; +0.045 [+0.034, +0.058] over
   the status-quo heads on detector cycles, about two thirds of the detector-trained heads' gain). So M1 is expected to
   pass and M2's direction is expected, and M2 and M4 cannot attribute an effect to exposure to segmenter outputs
   specifically: a training change without segmenter output recovered most of the gain in Part 5, and Part 11 runs no
   such control. What they leave open: the detector cannot be improved by
   annotation, so they could not ask whether a segmentation learning curve attains the credit; Part 10 could, but only for
   decoupled composers. M2 here compares the consumers at a learned segmenter, M3 asks the attainability question, and
   M4 compares retraining the consumer with improving the segmenter. The informative quantities are the sizes and the
   margins of M2 to M4, not M1. M2 > 0 is the expected consequence of the design: lrn is scored on the segmenter whose
   cross-fitted outputs it was trained on (and, unlike sq, trains half its batches on time-ordered cycles, disclosure
   7), and sees annotated cycles in half of its batches. Because T is linear and all contrasts share the same records,
   the paper reports M2 split exactly into lrn's gain on S_1/16 cycles, acc(lrn | S_1/16) - acc(sq | S_1/16) = M4 + Y,
   and its loss on annotated cycles, acc(sq | annotated) - acc(lrn | annotated) = M2 - M4 - Y (five-seed rehearsal
   without lrn1: +0.047 and +0.012), and the same contrast at S_1 (sq jump at S_1 minus acc(lrn | annotated) -
   acc(lrn | S_1), a segmenter lrn was not trained on); these are point values derived from the frozen contrasts,
   without intervals.
3. Development before this text, all on VALIDATION. (a) Part 6 development (2026-10-07; Part 6 disclosure 3): dev_lseg.py
   executed the status-quo and search-trained heads on a learned segmenter's cycles, and dev_cotrain.py trained heads on
   the learned step's cross-fitted cycles (close to lrn1 here: an all-FIT tagger cross-fitted on FIT, with the
   search-trained variant's E*) and dropped them (diagnosis 0.777 against 0.834 for search-trained heads on the
   detector's cycles). (b) probe_consumer_flip.py (2 seeds): status-quo heads on
   learned-segmenter cycles were flat across segmentation fractions while their annotated-cycle accuracy was about 0.10
   higher; the same probe also executed Part 4's detector-trained heads on those cycles. (c) A first rehearsal (2 seeds,
   stopped to add arms) gave annotated ceilings of +0.099 and +0.127, learning-curve changes (S_1/16 to S_1) of +0.005 and
   -0.033, and lrn at S_1/16 minus sq at S_1 of +0.033 and +0.023. (d) probe_oracle_geometry.py: a geometry-only
   classifier on the annotated units (no audio) read 0.754 against a majority class of 0.716; on the detector's units
   0.716. (e) A second, five-seed rehearsal without lrn1 (M1 +0.112; learning-curve change +0.018, 16% of the jump; lrn
   at S_1/16 minus sq at S_1 +0.029; the M2 contrast +0.059). (f) Two pre-freeze reviews (see the log). (g) The final
   rehearsal whose numbers are below. Chosen after this evidence: the directions of all four tests; S_1/16 as the low segmenter
   and as lrn's training segmenter; M4's comparison (lrn at S_1/16 against sq at S_1); the order of the fixed sequence;
   the arms and readings added after the first rehearsal (sq on the detector's cycles, lrn on annotated cycles, both
   geometry readings, copied from probe_oracle_geometry.py after it showed 0.754 against 0.716) and after the review
   (lrn1, the M2 test, the geometry intervals); and M3's ratio. M3's ratio was 0.25 in the draft; after the five-seed
   rehearsal (learning-curve share 16%, with three of five seeds above 25%; estimated power at 0.25 about 0.1) it was
   raised to 0.5 before this freeze. That change favours a pass and is reported with the result, beside the point value
   of the draft's contrast, Y - 0.25 x (sq jump at S_1), derived from the frozen contrasts and labelled as the draft's
   threshold (no interval). The cross-fit
   confirms on recordings disjoint from validation; disclosure 4 lists what is already known on them.
4. Outcome pool: identical to Part 10 arena A1. Patient-held-out cross-fit over SPRSound 2022 FIT rows plus the
   BioCAS-2022 intra-patient test rows of patients who are not validation patients (outer groups
   g = md5('part10outer_<patient>') mod 5, run_alloc.outer_splits; about 1,880 labelled recordings per seed, about 320 of
   them intra-patient). VALIDATION rows are never trained on or scored. Already computed on these recordings: (a) Part 10
   scored all of them for its decoupled composers and read the unit F1 of the same segmenters S_f on them; (b) the
   status-quo recipe was executed out of patient on the FIT rows twice, with other patient folds and training sets:
   Part 1's cross-fitted outputs (annotated minus detector-cycle accuracy 0.133 on Part 1's training pool, FIT out of
   fold plus VALIDATION, seed 42) and Part 5
   (disclosure 2). So the ceiling arm of M1, the sq-on-detector reading and analogues of M2 and M4 with the detector
   in place of a learned segmenter are already known on most of this pool. (c) The two cached stopping epochs (sq, and
   Part 4's detector-trained variant, used by lrn and lrn1) were chosen by out-of-fold loss on FIT, which includes every
   FIT outcome recording (one scalar per head). Never computed on any of these recordings: heads of this architecture
   (status-quo or retrained) on learned-segmenter cycles, and heads retrained on learned-segmenter cycles; Part 10's
   decoupled composers did consume these segmenters' outputs. The intra-patient rows were read only in
   Part 10; the inter-patient test set read in Parts 1-6 and 9 is not in this pool.
5. Segmenters are retrained with Part 10's calls (run_alloc.crossfit_models, joint=False, the same patient folds, nested
   patient subsets and seed salts). tests/test_part11.py checks that the patient_folds, nested_subsets and crossfit_models
   calls in run_misled.run_one have the same source text as those in run_alloc.train_grid, after removing the module prefix
   and inlining salt = 10000 x g. The models are not loaded from Part 10's files and bitwise identity is not checked. The
   retrained heads use Part 4's mixture (P_GOLD 0.5) and the cached E* of Part 4's detector-trained variant, which was
   selected on that variant's mixture, not on lrn's; nothing is tuned here.
6. Annotation accounting. sq, lrn and lrn1 are trained on the annotated cycles of every FIT_g recording in every state
   (lrn's finding targets on segmenter cycles are also matched to that annotation); the fraction f varies only the
   segmenter's training patients. "S_1/16 to S_1" therefore means giving the segmenter about 15 times more annotated
   patients (nested_subsets keeps ceil(n/16) of the n FIT_g patients at f = 1/16) while the consumer is held fixed; it
   is a learning curve over
   annotation that is already in hand, not a purchase, and M4 compares two uses of the same annotation.
7. Label geometry and inputs. The annotated units were drawn by annotators who heard each recording, so their number and
   placement can carry record-label information that a segmenter trained on audio may not reproduce. The geometry
   readings measure this on the pool; they are readings and cannot say how much of the ceiling jump this information
   explains. The status-quo training (Parts 1-4, unchanged here) feeds annotated cycles in annotation-file order, which
   is not time order in about 45% of training recordings (more often in abnormal ones, which have more events), so the
   heads' positional phase bins are partly scrambled in training; every evaluation (annotated, detector or segmenter
   cycles) sorts cycles by start time. This applies equally to sq's and to lrn's annotated batches, but lrn's and lrn1's
   segmenter batches are pooled in time order with recomputed phase bins, as every evaluation is, while all of sq's
   batches are in annotation-file order; part of any lrn advantage (M2's first part, M4) may come from this rather than
   from the segmenter's outputs. The segmenter decodes
   at most 16 units while the heads accept 24 annotated cycles; 2 of 1,698 FIT recordings have more than 16 annotated
   units.
8. Single dataset (SPRSound), one consumer architecture; generality is not claimed.

## Design (per seed and outer group g; seeds 42, 123, 456, 789, 1234; groups 0-4)
S_f: learned segmenters trained on a nested fraction f in {1/16, 1/8, 1/4, 1/2, 1} of FIT_g's patients (S_1 = all of
  FIT_g); every S_f is also cross-fitted on FIT_g (5 patient folds).
sq: status-quo heads (pv3.clf.train) on FIT_g's annotated cycles (the consumer a ceiling analysis of Parts 1-4 uses).
lrn: the same architecture trained with the Part-4 mixture on FIT_g: each batch FIT_g's annotated cycles with probability
  0.5, else the cross-fitted S_1/16 cycles. lrn1: the same with the cross-fitted S_1 cycles (readings only).
Outcome: record-label accuracy on OUT_g's labelled recordings.

## Hypotheses (fixed sequence at one-sided 0.025: each is tested only if the previous one rejected)
M1 (premise): the ceiling-analysis jump replicates out of patient: acc(sq | annotated cycles) - acc(sq | S_1 cycles) > 0.
M2 (consumer dependence, matched consumers at the same segmenter S_1/16):
   [acc(sq | annotated) - acc(sq | S_1/16)] - [acc(lrn | annotated) - acc(lrn | S_1/16)] > 0.
M3 (attainability for sq): the gain from the segmentation learning curve is less than half of the jump remaining at S_1
   (M1's credit), equivalently less than one third of the jump at S_1/16:
   [acc(sq | S_1) - acc(sq | S_1/16)] - 0.5 x [acc(sq | annotated) - acc(sq | S_1)] < 0.
M4 (retrain the consumer or improve the segmenter): acc(lrn | S_1/16) - acc(sq | S_1) > 0.
Statistic: for each of the 25 (seed, group) files, the mean over its labelled outcome recordings of the per-recording
   paired contrast; T = the equal-weight mean of the 25 file means (outer groups weighted equally, not by size).
   Bootstrap: seeds and patients resampled independently (crossed; one weight per patient shared across seeds and arms),
   10,000 replicates; one-sided p = (1 + replicates on the null side of 0) / 10,001; intervals are the 2.5 and 97.5
   percentiles.
Guard (required for a pass): the intra-patient rows alone give a point estimate in the same direction. Pass = rejected
   and guard. As coded, the sequence continues on rejection whether or not the guard held.
Contrasts with intervals (readings): the sq jump at S_1/16 and at S_1; Y = acc(sq | S_1) - acc(sq | S_1/16); the lrn jump
   at S_1/16; acc(lrn | S_1) - acc(lrn | S_1/16) (how heads trained on S_1/16 outputs respond to S_1 cycles);
   acc(lrn1 | S_1) - acc(lrn | S_1/16) (the matched consumer's learning-curve gain); the lrn1 jump at S_1; the
   geometry-only classifier on annotated units minus the same model class refitted and read on the detector's units, and
   minus the majority class. Point readings: every arm's accuracy, segmenter unit F1 by f, counts.

## Rehearsal results (validation: 211 labelled recordings, 40 patients; seeds [42, 123, 456, 789, 1234]; seeds and patients resampled, crossed; every rehearsal file was produced by the code hashed below)
M1: +0.1118 [+0.0541, +0.1695], one-sided p 0.0002
M2: +0.0588 [+0.0008, +0.1223], one-sided p 0.0250
M3: -0.0379 [-0.0996, +0.0262], one-sided p 0.1300
M4: +0.0294 [-0.0224, +0.0826], one-sided p 0.1332
Contrasts: sq_jump_lo +0.1299 [+0.0777, +0.1825]; sq_jump_hi +0.1118 [+0.0545, +0.1670]; sq_curve +0.0180 [-0.0281, +0.0641]; lrn_jump_lo +0.0711 [+0.0209, +0.1291]; lrn_curve +0.0161 [-0.0218, +0.0615]; lrn1_vs_lrn +0.0114 [-0.0293, +0.0573]; lrn1_jump_hi +0.0635 [+0.0156, +0.1106]; geo_vs_det +0.0379 [-0.0057, +0.1022]; geo_vs_const +0.0379 [-0.0097, +0.1016].
Readings: sq heads on S_f cycles (f = 1/16 ... 1) 0.742 0.755 0.756 0.765 0.760; on annotated cycles 0.872; on detector cycles 0.739; lrn heads on S_1/16 0.790, on S_1 0.806, on annotated cycles 0.861; lrn1 heads on S_1 0.801, on annotated cycles 0.864; geometry-only classifier on annotated units 0.754, on detector units (refitted) 0.716; majority class 0.716; segmenter unit F1 0.54 0.57 0.60 0.63 0.66; per-record discordance of the M3 learning-curve pair 0.18 and of the M4 pair 0.16.
The cross-fit scores the labelled FIT recordings and the labelled intra-patient test recordings of non-validation patients (Part 10 arena A1; about nine times the validation count), so intervals should be narrower; the rehearsal effects are themselves uncertain.

## Honest outcome statements, written in advance
Incomplete run: if any frozen (seed, group) file cannot be produced after a logged crash fix, score_part11.py refuses,
   nothing is scored, and the paper says Part 11 was not completed.
M1 not rejected: the ceiling-analysis jump was not shown out of patient; Part 11 shows nothing further, and M2-M4 are
   reported only as readings marked "not tested".
M1 pass: ceiling analysis credits annotated segmentation with +X record accuracy for the status-quo heads (expected;
   Parts 1, 4, 5).
M2 pass: with the same architecture, features, annotation and segmenter, the credit was smaller by D [lo, hi] for heads
   trained half on segmenter outputs (with that recipe's own stopping epoch) than for heads trained on annotated cycles;
   the credit ceiling analysis gives a step depends on how its consumer was trained. The paper reports the split of D
   (lrn's gain on S_1/16 cycles; its loss on annotated cycles) and the S_1 version as derived point values, says that the
   direction was expected (Parts 4-5) and that a training change without segmenter output recovered most of the analogous
   gain in Part 5, and presents the result as extending Parts 4-5 (fixed detector) to a learned segmenter.
M2 not rejected: no evidence here that the credit depends on the consumer's training beyond Parts 4-5; the paper says so,
   and M3 and M4 are readings marked "not tested".
M3 pass: for the status-quo heads, giving the segmenter about 15 times more annotated patients (unit F1 a to b) changed
   accuracy by Y [lo, hi], less than half of the jump still left at S_1 (M1 pass already says the jump remained at the
   largest segmentation annotation this dataset allows). The paper reports that the ratio was raised from 0.25 to 0.5
   after the rehearsal, with the draft's contrast as a derived point value.
M3 not rejected: it was not shown that the learning-curve gain is less than half of the remaining jump; the paper reports
   Y and the jump with their intervals and says the data do not settle it ("not shown to be small" is written if the 95%
   interval of Y - 0.5 x jump lies wholly above 0, a reading).
M4 pass: retraining the consumer (here on the outputs of the segmenter trained on 1/16 of the patients) beat feeding the
   unchanged consumer a segmenter trained on about 15 times more annotated patients, by Z [lo, hi], with the same
   annotation in hand; a retraining control without segmenter output was not run in Part 11 (Part 5 suggests it would
   recover much of this).
M4 not rejected or not tested: no such evidence; the paper does not recommend consumer retraining on this basis.
Guard failure (a test rejects but the intra-patient point estimate is 0 or has the other sign): the test is reported as
   rejected on the pooled recordings, without its pass wording and with the sentence "not seen on the intra-patient
   recordings alone"; later tests in the sequence carry the same qualifier.
Geometry readings: if the interval of the annotated-geometry classifier minus both comparators (refitted detector-geometry
   classifier; majority class) lies above 0, the paper says the annotated boundaries carry record-label information
   detectable from geometry alone, consistent with part of the jump being information no audio segmenter is guaranteed to
   reproduce, and attributes no share of the jump to it; otherwise it says this classifier found no such information
   beyond the comparators.
Part 11 makes no claim about executed blame; its comparison with a constant rule is Part 10 S1.

## Analysis plan
p11_run.bat runs run_misled.py cf with the frozen seeds. The runner is refused unless this Part reads
"# Part 11 (FROZEN YYYY-MM-DD HH:MM +-hhmm" with a stamp not in the future and with the code hash, constants sha256 and
artifact fingerprint below, PV3_TEST=1, the seeds equal the frozen list, no SCORED marker exists and no STARTED_misled_cf
marker exists; the ids and splits of the cross-fit dataset's FIT and VALIDATION rows are checked row for row, and their
features on 64 evenly spaced rows, against the development dataset (check_fit_identity). Each (seed, group) file is written atomically and stamped with the hash; outcomes are saved,
never printed. A second launch, or an existing file, refuses the run unless PV3_CRASHFIX=1, which re-runs only files that
are missing, unreadable, stamped with another hash or incomplete (logged in the STARTED marker: each launch writes a
line with the Part-10 helper hash, then a part11_hash line). Then score_part11.py once: refused unless
frozen (code hash and constants sha256; the artifact fingerprint is checked by the runner); refuses if any frozen file is
missing, carries another hash, lacks a key, has a wrong shape or holds a validation row, or if the outcome records differ
between seeds; checks every file before writing the one-read marker, which records the sha256 of every outcome file (as
does the summary); it may be re-run only under PV3_CRASHFIX=1 while part11_summary.json does not exist (each read appends
to the marker). Then make_part11_tables.py. Nothing else is re-run.
Part-11 hash: 0287d684f785
Constants sha256: 16dbea22904538e507ced437c944bdb255862a9ef361af532a26550647ea4fd2
Artifact fingerprint: 22e773a8f133

## Log
2026-10-08 (local session; times from the GPU-box logs, -0400): probe_consumer_flip.py before 21:41 (committed efcf47c);
first rehearsal started about 21:44 (seeds 42, 123; stopped about 21:53 to add arms); probe_oracle_geometry.py about
21:52; second rehearsal 21:53-22:12 (five seeds, without lrn1); pre-freeze review workflow wf_a8987fbe-056 (five
reviewers, thirteen verifiers; freeze_ok false from all five; every verified issue is fixed above or disclosed);
final rehearsal started 22:46 with the code hashed below; second review wf_a1241b2a-528 (design: freeze_ok true;
consistency: freeze after text edits; all edits were made to this text only, no hashed file changed); this text.
2026-10-08 23:13 -0400 (local session): Part 11 FROZEN; p11_run.bat launched after this commit.
2026-10-09 01:00 -0400 (local session): p11_run.bat finished: all 25 (seed, group) files written (GPU-box log 23:13:49 to 01:00:56; the runner printed MISLED_DONE CF). The launcher then wrote logs\p11_misled.failed because python.exe returned a non-zero exit code after its last line; no traceback. Checked afterwards (no outcome read): on this machine python.exe exits non-zero after any GPU training run even when the script completes (a 64-recording tagger training printed "ok" and then failed the || test). Outputs were written atomically before exit; the scorer's per-file checks are the completeness test.
2026-10-09 01:02 -0400 (local session): score_part11.py run once on copies of the 25 files (single read; marker with the sha256 manifest written after all files passed the checks; marker copied back to the GPU box). M1 PASS (+0.087 [+0.069, +0.108]; intra +0.132); M2 PASS (+0.085 [+0.062, +0.110]; intra +0.107); M3 FAIL (Y - 0.5 x jump +0.003 [-0.019, +0.025], p 0.59); M4 NOT TESTED (fixed sequence; reading +0.036 [+0.017, +0.059]). Paper inputs by make_part11_tables.py (paper_v10/numbers_part11.tex) and make_scorecard.py (paper_v10). p11_score.sh first wrote the scorecard and macros into paper_v9; restored from git and regenerated into paper_v10 (output location only).
2026-10-10 (local session): POST HOC readings on Part 10's saved outcomes (after the single read; readings, not tests): posthoc_attainable_credit.py (an attainability-weighted ceiling credit does not beat ceiling analysis: SPRSound +0.0079 vs +0.0080 accuracy per doubling, HF_Lung +0.0094 vs +0.0114; under abnormal-record recall a finding doubling buys +0.074 / +0.024 and a segmentation doubling +0.007 / +0.001; under macro recall +0.051 / +0.018 vs +0.005 / 0.000; the hindsight-best step is segmentation in 17-37% of states under every currency) and posthoc_part10_reliability.py (split-half agreement of the per-state best step across seeds: SPRSound 0.850 against 0.806 by chance, HF_Lung 0.642 against 0.590; the two textbook substitution orders disagree in 70% (SPRSound) / 21% (HF_Lung) of decisions; the interaction M11 - M10 - M01 + M00 is +0.073 / +0.116 accuracy, positive in 93% / 99% of decisions; realized accuracy gain per doubling of the chosen step on SPRSound: pipeline-order sequential +0.0133, Shapley +0.0080, reverse order +0.0040, always findings +0.0146, hindsight +0.0176; HF_Lung +0.0117 / +0.0114 / +0.0087 / +0.0117 / +0.0209).

# Part 12 (FROZEN 2026-10-11 00:11 -0400): Porting a pipeline across populations. Which step must be re-annotated, and does ceiling analysis know?

Code (all in the frozen hash below; the list is part12_gate.HASHED): run_crosspop.py (runner: rehearsal and cf modes),
score_part12.py (scorer with one-read marker, manifest and fixed-sequence tests), make_part12_tables.py (paper macros),
make_part12_rehearsal.py (rehearsal -> constants), freeze_part12.py, part12_gate.py (hash, artifact fingerprint, freeze
gate), p12_run.bat; shared helpers from Parts 6 and 10 (run_alloc.py: load, outer_splits, patient_folds, nested_subsets,
crossfit_models, match_units, gold_labels_on, combine, save_atomic, start_marker, check_fit_identity; run_compose.py:
LR_C; hf_common.py; with their imports part10_gate.py, part10_common.py, make_compose_tables.py; all unchanged since
their freezes) and pv3/*. The artifact fingerprint covers the original repository's models/cycle_aggregator.py,
models/heads.py and sprsound_labels.jsonl, the SPRSound and HF_Lung features and ids, the HF_Lung labels and the Part-10
intra-patient build. Tests (not hashed): tests/test_part12.py. Development-only (not used by any frozen step):
probe_crosspop.py, probe_mil.py, posthoc_attainable_credit.py.

## Disclosures
1. Designed after Parts 10 and 11 were read and after the six-reviewer panels on paper_v11 (novelty 4, significance 3.5,
   clarity 7, rigor 8.5), whose named gaps were: a setting with larger stakes than +0.01 to +0.02 accuracy per doubling,
   a setting where the step worth annotating is not fixed, and generality beyond one population. A horizon search
   (docs/HORIZON_PROPOSALS.json, eight proposers; the prior-art checks and critics did not run) listed this design among
   its candidates.
2. Development evidence before this text, all on VALIDATION. (a) probe_crosspop.py, HF_Lung source -> SPRSound target,
   seeds 42 and 123, label model refit on SPRSound record labels in the labeller's own class space (not the common space
   used here), three target fractions: transferred pipeline accuracy 0.749 / 0.754 (majority 0.716), abnormal-record
   recall 0.13 / 0.13; re-annotating boundaries on all target patients changed accuracy by -0.005 / -0.015, re-annotating
   findings by +0.076 / +0.037, both by +0.061 / +0.075; abnormal recall with findings re-annotated 0.42 / 0.38; the
   source segmenter's event F1 on children 0.44 against 0.66 for a child-trained segmenter; credits at the transferred
   state with the label model held fixed: segmentation +0.005 / +0.005, labelling -0.005 / -0.005 (so ceiling analysis
   named segmentation and reported no headroom for labelling). (b) The reverse direction (SPRSound -> HF_Lung) was NOT
   probed before this text; its predictions below are by analogy and are the main risk. (c) probe_mil.py (recording-level
   finding presence as supervision; not used in Part 12). (d) posthoc_attainable_credit.py on Part 10's outcomes (after
   their read): an attainability-weighted credit did not beat ceiling analysis; under abnormal-record recall a doubling of
   finding annotation bought +0.074 (SPRSound) / +0.024 (HF_Lung), segmentation +0.007 / +0.001; and
   posthoc_part10_reliability.py: the per-state best step agrees between random halves of the seeds 0.850 of the time on
   SPRSound against 0.806 by chance (HF_Lung 0.642 against 0.590), so the per-state answer there is mostly seed noise,
   and the two textbook substitution orders disagree in 70% / 21% of decisions with a positive interaction. (e) The
   rehearsal below (both directions, run with the code hashed below). The screening readings (abnormal AUROC and
   specificity at 95% sensitivity from 1 - P(Normal)), the interaction, the bracket reading and the pilot share were added
   to the scorer after the first rehearsal launch and before any rehearsal output was read; the rehearsal was relaunched. Chosen after this evidence: all five hypotheses and their
   directions, the fixed-sequence order, the common presence space, the guard, and the readings. R5, the bracket
   readings and the proposition were added after the first rehearsal launch and before any rehearsal output was read;
   the rehearsal was relaunched each time the hashed code changed (three launches; only the last is used).
3. Outcome pools are Part 10's: the target's recordings, patient-held-out (SPRSound: FIT rows plus the intra-patient test
   rows of patients outside validation, 5 outer groups by md5('part10outer_<patient>'); HF_Lung: train-folder rows,
   5 cluster groups). Parts 10 and 11 computed outcomes on these recordings for other pipelines; Part 9 read
   cross-population transfer on the TEST sets (not these pools). No cross-population model's prediction has been computed
   on any pool recording. VALIDATION rows are never outcomes (SPRSound; the HF_Lung DEV set is its VAL, used only for the
   R3 decision as in Part 10).
4. Models. Source segmenter and labeller: pv3.lseg taggers trained per seed on the source's entire FIT (HF_Lung train
   folder FIT clusters; SPRSound 2022 train FIT rows), never on target data. Target segmenters and labellers at nested
   fractions 1/16 .. 1 of FIT_g's patients (clusters): run_alloc.crossfit_models with Part 10's folds, subsets and seed
   salts (tests/test_part12.py checks the calls' source text); cross-fitted on FIT_g. Label models: one multinomial
   logistic regression per (segmenter, labeller) pair, fitted on FIT_g RECORD labels (the deployment assumption: record
   labels on the new population are cheap and available; event-level annotation is what is being decided), on the
   common presence space [P(CAS-type), P(DAS-type), product] = max over the pair's events of the labeller's summed class
   probability (SPRSound CAS classes rhonchi, wheeze, stridor, wheeze+crackle; DAS coarse crackle, fine crackle,
   wheeze+crackle; HF_Lung CAS wheeze-type, both; DAS crackle, both). This space differs from Parts 10-11's per-class
   presence; the rehearsal reports the fully target-trained state's accuracy next to Part 10's rehearsal at the same
   state so the cost of the common space is known. Nothing is tuned.
5. Oracles. 10: annotated target events with the labeller's labels. 01: annotated findings on the segmenter's events
   (IoU >= 0.5 matching; unmatched events count as no finding), as binary presence fed to the pair's label model held
   FIXED, which is how ceiling analysis holds the downstream fixed (Part 10 disclosure 6c: binary presence is input the
   model never saw). 01r: the same binary presence fed to a label model REFIT on FIT_g's annotated-finding presence
   (the remove-and-retrain alternative); it is an upper bound, since that model is given input it never gets at test
   time. 10r: annotated events with the labeller's labels, label model refit on that presence. 10r_own and 01r_own: the
   two refit label models read on the pair's own presence. 11: annotated presence.
   Proposition (stated here, tested as R5 and read as the bracket readings). For a step, let C_own be its credit with
   the label model fitted on the pair's own presence (what a deployed, cross-fitted pipeline measures: Parts 10 and 12),
   C_perf its credit with the label model fitted on the substituted (annotated) presence and read on both inputs
   (what a benchmark-trained consumer measures: Part 11), and D* the value of perfect annotation with a label model
   matched to each input, D* = acc(refit on substituted, read on substituted) - acc(own, read on own). If each label
   model is optimal for its own training input, then C_own <= D* <= C_perf: the first because the own-trained model
   is at least as good as the refit model on own input; the second because the refit model is at least as good as the
   own-trained model on substituted input. Ceiling analysis as practised therefore brackets, but never measures, the
   value of perfect annotation, and which bound it returns is decided by how the consumer was trained. The bracket
   readings below check both inequalities on held-out data (finite samples and regularisation can violate them
   slightly); D* is itself an upper bound on what finite annotation buys.
6. Readings only (no test): the full 6 x 6 accuracy surface per direction; abnormal-record recall, abnormal AUROC and
   specificity at 95% sensitivity at the four corners (set-level per file; intervals from a bootstrap over files); the
   interaction M11 - M10 - M01 + M00 at the transferred state; the bracket reading refit credit minus realized gain
   (expected positive: the refit credit is an upper bound, the fixed credit a lower bound, the realized gain between);
   the gains of 1/16 re-annotation of each step; whether the source segmenter is non-inferior to the fully re-annotated
   one given re-annotated findings (acc(S_src, L_1) - acc(S_1, L_1)); the 1/16 target segmenter against the full one;
   event F1 of the source segmenter against the target's; the share of files where ceiling analysis named segmentation;
   the share of files where a 1/16 pilot (the step with the larger realized gain at 1/16) named findings; the bracket
   readings per step, D* - C_own and C_perf - D* (both expected non-negative), the refit credit of segmentation, and
   C_perf for each step.
7. One dataset pair (children, adults), two directions, two devices on HF_Lung; the source models are one seed's
   training on all source data, not an ensemble; the transferred state is read with a label model refit on target record
   labels, so Part 9's lower transfer numbers (no refit) are a different, harsher condition.

8. Third arena, readings only (no test, no guard): spr2ext, source SPRSound 2022 FIT, target the BioCAS 2023-2025
   SPRSound releases (3494 recordings, 576 patients; same population and site, later annotation batches), patient-held-out
   in 5 groups (md5('part10outer_<patient>') mod 5) over the release rows, release patients that also appear in the 2022
   FIT or VAL rows excluded (counts printed); DEV_g = the 2022 VAL rows; three seeds. These releases were read as test
   sets in Parts 7 and 9 (findings F1 and record accuracy of other pipelines); no Part-12 quantity has been computed on
   them. No rehearsal of this arena reads a release outcome: its rehearsal trains the target taggers on the release rows
   and reads the 2022 VAL rows (a smoke test of the code path, reported in the rehearsal block as such). Every quantity
   defined for the two population directions is also computed for this arena and reported with intervals, as readings.

## Design (per direction d in {hf2spr, spr2hf, spr2ext}, seed, target outer group g)
Grid index 0 = source model, 1..5 = target fractions 1/16, 1/8, 1/4, 1/2, 1. Outcome: record-label accuracy on OUT_g's
labelled recordings. The tests use the two population directions; the spr2ext arena contributes readings only. The "transferred state" is (0, 0); "re-annotate findings on all target patients" is (0, 5);
"re-annotate boundaries on all" is (5, 0).

## Hypotheses (fixed sequence at one-sided 0.025 in the order R1, R5, R4, R2, R3: each is tested only if the previous
## one rejected)
Statistic: per (direction, seed, group) file, the mean over labelled outcome recordings of the per-recording contrast;
   T = equal-weight mean of the file means within a direction, then the equal-weight mean of the tested directions.
   R1 and R5 pool the two population directions. R2, R3 and R4 are tested in the adults-to-children direction (hf2spr)
   only: in the rehearsal the false ceiling appeared there (fixed-consumer labelling credit below the realized gain) and
   not in the reverse direction, where the transferred labeller's output stays informative and refitting changes little
   (rehearsal R2 per direction: hf2spr +0.081, spr2hf -0.020); for each of R2-R4 the reverse direction and the two-direction
   mean are reported as readings by the same statistic. This scope and the test order were set from the rehearsal before
   the freeze; the order puts the strongest rehearsal effects first (R1, R5, R4 at p 0.0002; R2 at 0.0257; R3 at 0.0727).
   Bootstrap: 10,000 replicates; seeds and patients (clusters) resampled independently within each direction, one
   patient draw shared across seeds and arms; the two directions' replicates averaged; one-sided
   p = (1 + replicates on the null side of 0) / 10,001; intervals are the 2.5 and 97.5 percentiles.
Guard (required for a pass): every tested direction's point estimate has the hypothesised sign (both directions for R1
   and R5; the single direction for R2-R4). Pass = rejected and guard.
R1 (stakes): acc(0, 5) - acc(5, 0) > 0: on a new population, re-annotating findings on all patients buys more than
   re-annotating boundaries on all.
R2 (false ceiling; adults to children): [acc(0, 5) - acc(0, 0)] - [acc(01 at (0, 0)) - acc(0, 0)] > 0: the credit ceiling analysis gives
   labelling at the transferred state, with the label model held fixed, under-predicts what finding re-annotation buys.
R3 (misdirection; adults to children): ceiling analysis decided on DEV_g at (0, 0) (segmentation if its credit exceeds labelling's; ties to
   labelling); the realized gain on OUT_g of fully re-annotating the chosen step minus that of re-annotating findings
   < 0. (If ceiling analysis always names findings, the statistic is exactly 0 and R3 fails, correctly.)
R4 (the fix; adults to children): [acc(01r) - acc(0, 0)] - [acc(01) - acc(0, 0)] at (0, 0) > 0: refitting the label model on
   annotated-finding presence restores a positive credit for labelling.
R5 (the matched rule decides right): [acc(01r) - acc(0, 0)] - [acc(10r) - acc(0, 0)] at (0, 0) > 0: with both label
   models refit on their substituted input, labelling's credit exceeds segmentation's, so matched ceiling analysis names
   the step that real re-annotation rewards.

## Rehearsal results (validation targets: {'hf2spr': 211, 'spr2ext': 211, 'spr2hf': 1010} labelled recordings; seeds {'hf2spr': [42, 123, 456, 789, 1234], 'spr2ext': [42], 'spr2hf': [42, 123, 456]}; seeds and patients resampled, crossed; every rehearsal file was produced by the code hashed below)
R1 (hf2spr,spr2hf): +0.1262 [+0.0489, +0.2002], one-sided p 0.0002 (hf2spr +0.0626, spr2hf +0.1898)
R5 (hf2spr,spr2hf): +0.1412 [+0.1010, +0.1900], one-sided p 0.0002 (hf2spr +0.0768, spr2hf +0.2056)
R4 (hf2spr): +0.1043 [+0.0437, +0.1728], one-sided p 0.0002 (hf2spr +0.1043)
R2 (hf2spr): +0.0806 [+0.0000, +0.1777], one-sided p 0.0257 (hf2spr +0.0806)
R3 (hf2spr): -0.0626 [-0.1508, +0.0169], one-sided p 0.0727 (hf2spr -0.0626)
Readings: r2_both +0.0302 [-0.0464, +0.0979] (hf2spr +0.0806, spr2hf -0.0201); r3_both -0.0313 [-0.0761, +0.0086] (hf2spr -0.0626, spr2hf +0.0000); r4_both +0.0521 [+0.0207, +0.0860] (hf2spr +0.1043, spr2hf +0.0000); acc_src +0.5860 [+0.4495, +0.7320] (hf2spr +0.7479, spr2hf +0.4241); acc_lab +0.7078 [+0.6311, +0.7900] (hf2spr +0.8057, spr2hf +0.6099); acc_seg +0.5816 [+0.4563, +0.7214] (hf2spr +0.7431, spr2hf +0.4201); acc_both +0.7211 [+0.6551, +0.7882] (hf2spr +0.8095, spr2hf +0.6327); credit_seg -0.0065 [-0.0352, +0.0239] (hf2spr -0.0028, spr2hf -0.0102); credit_lab +0.0916 [+0.0512, +0.1396] (hf2spr -0.0227, spr2hf +0.2059); credit_lab_refit +0.1437 [+0.0968, +0.1990] (hf2spr +0.0815, spr2hf +0.2059); gain_lab16 +0.0147 [-0.0408, +0.0735] (hf2spr -0.0076, spr2hf +0.0370); gain_seg16 -0.0021 [-0.0233, +0.0243] (hf2spr -0.0028, spr2hf -0.0013); seg16_vs_seg1_given_lab1 -0.0032 [-0.0286, +0.0172] (hf2spr -0.0047, spr2hf -0.0017); src_vs_seg1_given_lab1 -0.0133 [-0.0364, +0.0148] (hf2spr -0.0038, spr2hf -0.0228); gain_lab_full +0.1218 [+0.0402, +0.2011] (hf2spr +0.0578, spr2hf +0.1858); gain_seg_full -0.0043 [-0.0244, +0.0197] (hf2spr -0.0047, spr2hf -0.0040); interaction +0.1877 [+0.1009, +0.2765] (hf2spr +0.0199, spr2hf +0.3554); refit_minus_realized +0.0219 [-0.0345, +0.0886] (hf2spr +0.0237, spr2hf +0.0201); credit_seg_refit +0.0025 [-0.0165, +0.0234] (hf2spr +0.0047, spr2hf +0.0003); cperf_lab +0.3663 [+0.2799, +0.4533] (hf2spr +0.5213, spr2hf +0.2112); cperf_seg +0.0019 [-0.0154, +0.0244] (hf2spr +0.0038, spr2hf +0.0000); bracket_lo_lab +0.0521 [+0.0214, +0.0857] (hf2spr +0.1043, spr2hf +0.0000); bracket_hi_lab +0.2225 [+0.1149, +0.3279] (hf2spr +0.4398, spr2hf +0.0053); bracket_lo_seg +0.0091 [-0.0089, +0.0276] (hf2spr +0.0076, spr2hf +0.0106); bracket_hi_seg -0.0006 [-0.0083, +0.0094] (hf2spr -0.0009, spr2hf -0.0003); abn_src +0.0988 [+0.0349, +0.2057] (hf2spr +0.1300, spr2hf +0.0677); abn_lab +0.4417 [+0.3713, +0.5123] (hf2spr +0.4400, spr2hf +0.4433); abn_seg +0.1247 [+0.0511, +0.2554] (hf2spr +0.1367, spr2hf +0.1128); abn_both +0.5166 [+0.4396, +0.5743] (hf2spr +0.5267, spr2hf +0.5065); auroc_src +0.6926 [+0.6734, +0.7154] (hf2spr +0.7431, spr2hf +0.6422); spec95_src +0.1587 [+0.1048, +0.2076] (hf2spr +0.1854, spr2hf +0.1321); auroc_lab +0.8284 [+0.8132, +0.8445] (hf2spr +0.8455, spr2hf +0.8113); spec95_lab +0.1898 [+0.1172, +0.2973] (hf2spr +0.1258, spr2hf +0.2538); auroc_seg +0.7426 [+0.7221, +0.7603] (hf2spr +0.7950, spr2hf +0.6901); spec95_seg +0.2182 [+0.1858, +0.2459] (hf2spr +0.2742, spr2hf +0.1623); auroc_both +0.8814 [+0.8768, +0.8855] (hf2spr +0.9371, spr2hf +0.8256); spec95_both +0.4743 [+0.4430, +0.4979] (hf2spr +0.6980, spr2hf +0.2506).
The cross-fit scores the Part-10 outcome pools (about 1880 SPRSound and 6800 HF_Lung recordings per seed) instead of the validation sets, so intervals should be narrower; the rehearsal effects are themselves uncertain.

## Honest outcome statements, written in advance
Incomplete run: if any frozen (direction, seed, group) file cannot be produced after a logged crash fix, score_part12.py
   refuses, nothing is scored, and the paper says Part 12 was not completed.
R1 pass: porting across populations, re-annotating findings on the new population raised record accuracy by X more than
   re-annotating boundaries (per direction a, b); the boundaries step transferred, the findings step did not. The paper
   reports the corners and abnormal recall in both directions.
R1 not rejected (or guard failed): the step to re-annotate was not shown to be the findings in both directions; the paper
   reports both directions' corners and makes no deployment recommendation; R5, R4, R2 and R3 are readings marked
   "not tested".
R2 pass: at the transferred state, ceiling analysis with the label model held fixed credited labelling with C while
   finding re-annotation bought G: a false ceiling, the mirror image of Part 11 (a consumer trained on a failing step
   learns to ignore it, so substituting perfect output changes nothing).
R2 not rejected (or not tested): the credit was not shown to under-predict the realized gain; the paper says ceiling
   analysis was not shown to be misleading here and R3 is a reading marked "not tested".
R3 pass: ceiling analysis named the wrong step in S% of files and its choice realized D less than always re-annotating
   findings. R3 not rejected: ceiling analysis's choices were as good as the constant; the paper says so (if it always
   named findings, the paper says it did and that the credit magnitudes, not the choice, were misleading).
R4 pass: refitting the label model on the oracle input restores a positive labelling credit (C_refit), so the false
   ceiling is a property of holding the consumer fixed; the paper says C_refit is an upper bound, not an attainable value,
   and compares it with G. R4 not rejected (or not tested): the paper reports both credits and draws no conclusion
   about the fix; R2 and R3 are readings marked "not tested".
R5 pass: with the consumer matched to each substitution, ceiling analysis named findings in both directions, the step
   real re-annotation rewarded; the paper recommends computing credits with a consumer refit on the substituted input
   and reading them as the upper end of a bracket. R5 not rejected (or not tested): matched ceiling analysis did not
   name findings reliably; the paper reports both refit credits and recommends pilot re-annotation instead; R4, R2 and
   R3 are readings marked "not tested".
Bracket readings: if both D* - C_own and C_perf - D* have intervals that exclude values below -0.01 for the labelling
   step in both directions, the paper states the proposition as observed; otherwise it reports which inequality failed
   and by how much, and keeps the proposition as a statement under its stated assumption.
Guard failure (a test rejects but one direction's point estimate has the other sign): reported as rejected on the pooled
   statistic without the pass wording, with the direction that disagreed named; later tests carry the same qualifier.
Readings are reported with their intervals in all branches; the segmenter-transfer reading is worded as non-inferior
   only if its interval lies above -0.02, otherwise as "not shown".

## Analysis plan
p12_run.bat runs run_crosspop.py cf for hf2spr, spr2hf and spr2ext with the frozen seeds. The runner is refused unless this
Part reads "# Part 12 (FROZEN YYYY-MM-DD HH:MM +-hhmm" with a stamp not in the future and with the code hash, constants
sha256 and artifact fingerprint below, PV3_TEST=1, the seeds equal the frozen list for that direction, no SCORED marker
exists and no STARTED_crosspop_<direction> marker exists (a second launch needs PV3_CRASHFIX=1, which re-runs only
(seed, group) files that are missing, unreadable, stamped with another hash or incomplete; logged in the STARTED
marker: each launch writes a line with the Part-10 helper hash, then a part12_hash line). SPRSound FIT and VALIDATION
ids and splits are checked row for row (features on 64 rows) against the development dataset. Each (seed, group) file is
written atomically and stamped with the hash; outcomes are saved, never printed. Then score_part12.py once: refused
unless frozen (code hash and constants sha256; the artifact fingerprint is checked by the runner); refuses if any
frozen dev or out file (all three arenas) is missing, carries another hash, lacks a key or has a wrong shape, or if a direction's outcome
records differ between seeds; checks every file before writing the one-read marker, which records the sha256 of every
file; it may be re-run only under PV3_CRASHFIX=1 while part12_summary.json does not exist. Then make_part12_tables.py.
Nothing else is re-run.
Part-12 hash: 2d069ad3ce41
Constants sha256: 3206ab608ab994196d6fe5099a3ed00bccc051d5442c7518f9d9dd4ed88748c4
Artifact fingerprint: ddf9c4267963

## Log
2026-10-10 (local session; times from the GPU-box logs, -0400): posthoc_attainable_credit.py (afternoon); probe_crosspop.py
and probe_mil.py (evening); horizon search wf_d84fc6ee-ccc (proposals only); Part-12 code written and tested; rehearsal
launched for both directions; this text.
2026-10-11 00:11 -0400 (local session): Part 12 FROZEN; p12_run.bat launched after this commit.
2026-10-11 00:13 -0400 (local session): p12_run.bat launched on the GPU box (freeze gate passed there: hash 2d069ad3ce41, constants 3206ab608ab9, artifacts ddf9c4267963). One launch, no crash fix. Finished 05:54 (GPU-box log; CROSSPOP_DONE CF for hf2spr, spr2hf, spr2ext; 65 out files, 65 dev files).
2026-10-11 05:57 -0400 (local session): score_part12.py run once on copies of the 130 files (single read; marker with the sha256 manifest written after all files passed the checks; marker copied back to the GPU box). Fixed sequence R1, R5, R4, R2, R3, all PASS (guards held): R1 +0.074 [+0.055, +0.105] (hf2spr +0.039, spr2hf +0.110); R5 +0.157 [+0.131, +0.187] (+0.096, +0.219); R4 (hf2spr) +0.099 [+0.076, +0.118]; R2 (hf2spr) +0.038 [+0.014, +0.059], p 0.0008; R3 (hf2spr) -0.026 [-0.048, -0.004], p 0.0098. Readings (two directions): gain_lab_full +0.076 [+0.052, +0.116], gain_seg_full +0.002 [-0.013, +0.021], credit_lab fixed +0.098 (hf2spr +0.007, spr2hf +0.190), credit_lab_refit +0.150, credit_seg -0.003, credit_seg_refit -0.007, src_vs_seg1_given_lab1 -0.004 [-0.017, +0.008] (interval above -0.02: non-inferior wording), bracket_lo_lab +0.052 [+0.040, +0.062], bracket_hi_lab +0.229 [+0.192, +0.274] (spr2hf -0.0003), refit_minus_realized +0.074 [+0.050, +0.097], abn_src 0.100 -> abn_lab 0.369, auroc_src 0.615 -> auroc_lab 0.776, choice_seg hf2spr 68% / spr2hf 0%, pilot_lab 28% / 96%, r2_both -0.022 (spr2hf -0.082: the fixed credit exceeded the realized gain there). spr2ext (readings only): R1 +0.019 [-0.017, +0.058], gain_lab_full +0.036 [-0.003, +0.090], credit_lab +0.090, choice_seg 0%. Paper inputs by make_part12_tables.py (paper_v12/numbers_part12.tex) and make_scorecard.py (45 of 62). POST HOC figures drawn from saved output after the read: make_fig_part12.py (layout changed after the read: labels, legend, annotation placement, no new computation) and make_fig_p10p11.py (Part 10's figure script with Part 11's saved summary added as panel d, to fit the page limit).
2026-10-15 (local session): POST HOC readings on Part 12's saved dev/out files (after the single read; readings, not tests): posthoc/posthoc_part12_rules.py. At the transferred state, adults to children: textbook ceiling analysis named findings in 16% of files and named the better held-out corner in 32%; the matched rule 100% and 84%; the annotation-trained rule 100% and 84%; a 1/16 retraining pilot 24% and 40%. Children to adults: every rule named findings in all files and was right in all, except the pilot (96%). At the 16 doubling states of target-trained taggers every rule was within 0.001 accuracy of always annotating findings (adults to children: textbook -0.0010, matched -0.0006, annotation-trained -0.0005; children to adults: 0). These readings motivated Part 13.

# Part 13 (FROZEN 2026-10-15 18:22 -0400): Matched-consumer ceiling analysis on a fresh population. Does the matched rule decide which step to re-annotate, from a small pilot, where the textbook rule and a retraining pilot do not?

Code (all in the frozen hash below; the list is part13_gate.HASHED): run_mca.py (runner: rehearsal and cf modes),
build_icbhi_rec.py (ICBHI record-label build), score_part13.py (scorer with one-read marker, manifest and fixed-sequence
tests), make_part13_tables.py (paper macros), make_part13_rehearsal.py (rehearsal -> constants), freeze_part13.py,
part13_gate.py, p13_run.bat; Part 12's runner run_crosspop.py (imported unchanged for the presence collapse and the
common space) with its imports, all unchanged since their freezes; pv3/*. The artifact fingerprint covers the original
repository's models/cycle_aggregator.py, models/heads.py, sprsound_labels.jsonl and icbhi_labels.jsonl, the SPRSound,
HF_Lung and ICBHI features and ids, the HF_Lung labels and the icbhi_rec build. Tests (not hashed): tests/test_part13.py.
Development-only (not used by any frozen step): posthoc/posthoc_part12_rules.py.

## Disclosures
1. Designed on 2026-10-15, after Parts 10-12 were read, to test on a population that none of Parts 10-12 used as an
   outcome the method that Parts 11-12 suggested: matched-consumer ceiling analysis (credit each step with the label
   model refit on that step's substituted input; D* in Part 12). The author asked for the camera-ready to be reframed
   as a methods paper. A prior-art sweep (workflow wf_5bcce8dc, five searchers and three verifiers) ran before this
   freeze; it did not change the design.
2. Development evidence before this text, all after the Part-12 read (post hoc, posthoc/posthoc_part12_rules.py on
   Part 12's saved dev and out files): at the transferred state, textbook ceiling analysis named findings in 16% of
   adult-to-child files and named the step with the better held-out corner in 32%; the matched rule named findings in
   100% and was right in 84%; a 1/16 retraining pilot named findings in 24% and was right in 40%; children to adults,
   every rule except the pilot (96%) named findings in all files and was right in all. At the 16 doubling states of
   target-trained taggers every rule was within 0.001 accuracy of always annotating findings. Because the matched rule
   named findings in every Part-12 file, whether it can ever name segmentation was untested; the weak-segmenter positive
   control below was added for that reason. The pilot-refit rule and the comparison with the retraining pilot were
   added because the refit consumer is a three-feature logistic regression that a small annotated pilot may suffice to
   fit. (e) A FIRST REHEARSAL (development only, ICBHI VALIDATION rows; code hash 29243fc8424c) was launched at 17:40
   on 2026-10-15 by an automatic job that installed the code when the GPU box came back online, before the second
   consumer family, the saved probabilities and the 10% keep rate below existed (logistic-regression consumer only;
   weak segmenter keeping 25% of units). Its readings, per (direction, seed), at the transferred state, as matched
   credit of findings / of boundaries; textbook credit of findings; annotation-trained credit of findings; realized gain
   of re-annotating findings / boundaries: hf2icbhi seed 42 +0.319 / +0.018; +0.310; +0.354; -0.035 / +0.018; seed 123
   +0.354 / +0.000; +0.319; +0.389; -0.044 / +0.000; seed 456 +0.257 / -0.027; +0.239; +0.283; -0.106 / +0.018;
   spr2icbhi seed 42 +0.283 / +0.071; +0.283; +0.336; +0.053 / -0.080; seed 123 +0.372 / +0.204; +0.133; +0.301;
   +0.080 / +0.009; seed 456 +0.398 / +0.018; +0.142; +0.372; +0.088 / +0.018 (113 validation recordings, 15
   patients; very noisy). Three things were read from it and changed the design before this text:
   (i) from HF_Lung to ICBHI, re-annotating findings LOWERED validation accuracy in all three seeds while every rule
   (textbook, matched, annotation-trained) credited findings with +0.24 to +0.39: a labeller trained from scratch on
   ICBHI's few hundred training recordings did worse than the transferred HF_Lung labeller. The matched credit measures
   the value of PERFECT annotation; what learnable annotation buys can be smaller. The decision tests (M1, M2, M3, M5,
   M4) are kept as pre-registered tests although they are expected to fail in that direction; nothing was changed to
   avoid that.
   (ii) the bracket's upper side failed in ACCURACY in two of three spr2icbhi seeds (D* above C_perf by 0.071 and
   0.026). The lemma's premise is optimality for the TRAINED loss (log-loss for both consumer families), not for
   accuracy, which logistic regression does not maximise. The runner now saves class probabilities at the two decision
   states, and the bracket tests are stated in log-loss (QL, QH; GQL, GQH for the second family); the accuracy versions
   (BL, BH, GL, GH) are readings.
   (iii) at a 25% keep rate the matched rule named findings at the weak state in all six files (abnormal ICBHI
   recordings have many abnormal cycles, so a quarter of the units still carried their findings): the control did not
   create a segmentation bottleneck. The keep rate was lowered to 10% (one value, not searched).
   The second consumer family (gradient-boosted trees, fixed hyperparameters) was added at the same time, to test the
   lemma and the rule beyond logistic regression; it was not in the first rehearsal.
   (f) The second rehearsal below, run with the runner code hashed below; the test order was set from it: the
   lemma's log-loss predictions first (strongest in the rehearsal, both families), then the positive control, then the
   decision tests, which the rehearsal shows failing from HF_Lung to ICBHI (re-annotating findings -0.074 against
   boundaries there while every rule named findings) and passing from SPRSound to ICBHI (+0.091). At the weak state the
   rehearsal's realized gains were close in spr2icbhi (findings ahead by 0.02 to 0.04 in all three seeds), so M6 may
   fail there although the matched rule named boundaries in two of three files.
3. ICBHI 2017 exposure. The ICBHI recordings were used in Parts 1-6 (development, and the official test set: findings
   F1 and eight-class diagnosis of the status-quo heads and PhaseChain, detector substitution), and their cycle-level
   finding counts have been read. No Part 10-13 quantity, no record label in the common four-class space and no
   cross-population model's prediction has been computed on ICBHI before this text. The four-class record label
   (0 Normal, 1 CAS, 2 DAS, 3 CAS & DAS; wheeze = CAS, crackle = DAS, from the annotated cycles inside the 20-s window)
   is built by build_icbhi_rec.py; its counts over all 920 recordings (296 / 133 / 292 / 199) were computed before
   this text. ICBHI events are respiratory cycles, every cycle annotated; HF_Lung's are breath phases and adventitious
   sounds; SPRSound's are respiratory events. Target labellers trained on ICBHI use ICBHI's Part 1-9 finding-class
   weights (pv3.data.DS['icbhi']), as Part 10's SPRSound labellers used SPRSound's.
4. Outcome pool: ICBHI FIT rows plus the official-test rows of patients outside validation (807 recordings, 111
   patients), 5 outer groups by md5('part10outer_<patient>') mod 5 (group sizes 134, 177, 238, 186, 72 recordings);
   DEV_g = ICBHI VALIDATION rows of patients outside g (VALIDATION: 113 recordings, 15 patients, by the repository's
   md5('val_split_42_<patient>') carve; never outcomes). Patients 156 and 218 appear in both official splits; groups are
   by patient, so both of their rows fall in one group. Five seeds per direction.
5. Pilot-refit oracles: the refit label model of a step fitted only on FIT_g recordings of the patients whose annotation
   trains that step's 1/16 tagger (nested_subsets at 1/16, the same patients a 1/16 retraining pilot annotates). If those
   rows hold fewer than two record classes, the refit is replaced by the constant majority class of those rows (counted
   and reported). Matched credits are read on DEV_g, as every rule's credits are; DEV_g's event annotation is a cost that
   every form of ceiling analysis shares and the retraining pilot does not (it reads record labels on DEV_g only).
6. Weak segmenter (positive control, not a clinical claim): the source segmenter's decoded units, each kept only if
   md5('part13weak_<recording id>_<unit index>') mod 100 < 10, fixed and independent of the seed; it shares the source
   segmenter's frame probabilities. From the weak state, re-annotating boundaries moves to the fully target-trained
   segmenter (row 6) and re-annotating findings to the fully target-trained labeller on the weak units.
6b. Second consumer family: every label model is also fitted as gradient-boosted trees (HistGradientBoostingClassifier,
   100 iterations, learning rate 0.1, 8 leaves, 10 samples per leaf, no early stopping, random_state 0; not tuned) on the
   same features and rows; every credit, choice and corner exists for both families (keys g_*). Class probabilities of
   every consumer and oracle at the two decision states are saved (pr_*, g_pr_*), so credits can be read in log-loss
   (ll = -log max(p of the true class, 1e-6)).
7. Readings only (no test): the accuracy bracket for both families (BL, BH, GL, GH), the matched rule's decisions with
   the second family (G2), all log-loss credits of both steps for both families, the corners, abnormal-record recall at the corners, every rule's credits for both steps at
   both states, the bracket readings for segmentation, refit credit minus realized gain, the interaction, the source
   segmenter against the target one given re-annotated findings, the share of files where each rule named findings and
   named the better corner (per direction and state), event F1 of the source, weak and target segmenters, pilot row
   counts and constant pilot refits, and every untested statistic of the sequence.
8. One new target population, two sources, one consumer family (multinomial logistic regression on the common presence
   space), single-seed source models per run seed.

## Design (per direction d in {hf2icbhi, spr2icbhi}, seed, ICBHI outer group g)
Everything as Part 12 (run_crosspop.run_one) except the target (ICBHI) and the two additions above. Segmenter rows:
0 src, 1 srcw (weak), 2..6 target fractions 1/16, 1/8, 1/4, 1/2, 1; labeller columns: 0 src, 1..5 target fractions.
Outcome: record-label accuracy on OUT_g's labelled recordings. The transferred state is (0, 0); re-annotating findings on
all target patients is (0, 5); re-annotating boundaries on all is (6, 0). Decision rules (on DEV_g at state (i, 0), ties
to findings): textbook (fixed label model, C_own), matched (label model refit on the substituted input of all FIT_g
patients, D*), pilot-matched (refit on the 1/16 pilot only), annotation-trained (C_perf), retraining pilot (the step
whose 1/16 retraining gained more on DEV_g).

## Hypotheses (fixed sequence at one-sided 0.025 in the order QL, QH, GQL, GQH, M6, M2, M3, M1, M5, M4: each is tested only if the previous one rejected;
## the order is set from the second rehearsal)
Statistic: per (direction, seed, group) file, the mean over labelled outcome recordings of the per-recording contrast;
   T = equal-weight mean of the file means within a direction, then the equal-weight mean of the two directions.
   Bootstrap: 10,000 replicates; seeds and patients resampled independently within each direction, one patient draw
   shared across seeds and arms; one-sided p = (1 + replicates on the null side) / 10,001 (for the non-inferiority tests
   the null side is T <= -margin: 0.02 nats for QL, QH, GQL, GQH); intervals are the 2.5 and 97.5 percentiles.
Guard (required for a pass): both directions' point estimates on the hypothesised side (above -margin for the
   non-inferiority tests).
QL (bracket, lower side, log-loss): D* - C_own = ll(01) - ll(01r) at (0, 0) > -0.02 nats.
QH (bracket, upper side, log-loss): C_perf - D* = ll(01r_own) - ll(00) at (0, 0) > -0.02 nats.
GQL, GQH: QL and QH with the second consumer family.
M1 (stakes): acc(0, 5) - acc(6, 0) > 0: on ICBHI, re-annotating findings on all patients buys more than boundaries.
M2 (the matched rule decides right): acc(corner of the matched rule's choice) - acc(the other corner) > 0.
M6 (positive control): at the weak-segmenter state, acc(corner of the matched rule's choice) - acc(other corner) > 0:
   when boundaries are the bottleneck the matched rule names them.
M3 (from a pilot): acc(corner of the pilot-matched rule's choice) - acc(the other corner) > 0.
M5 (matched beats textbook): acc(matched choice's corner) - acc(textbook choice's corner) > 0.
M4 (same annotation, better decision): acc(pilot-matched choice's corner) - acc(retraining pilot's choice's corner) > 0.

## Rehearsal results (ICBHI validation rows: {'hf2icbhi': 113, 'spr2icbhi': 113} labelled recordings per direction; seeds {'hf2icbhi': [42, 123, 456], 'spr2icbhi': [42, 123, 456]}; seeds and patients resampled, crossed; decisions and outcomes both on the validation file, so decision statistics are optimistic; every rehearsal file was produced by run_mca.py and its imports exactly as hashed below; the scorer's test order and this text were completed after reading it)
QL: +0.2717 [+0.2114, +0.3553], one-sided p 0.0002 (margin 0.02; hf2icbhi +0.3129, spr2icbhi +0.2305)
QH: +0.1678 [-0.0040, +0.3426], one-sided p 0.0167 (margin 0.02; hf2icbhi +0.2590, spr2icbhi +0.0765)
GQL: +0.6396 [+0.3118, +1.0499], one-sided p 0.0002 (margin 0.02; hf2icbhi +0.8649, spr2icbhi +0.4144)
GQH: +0.5755 [-0.0070, +1.3937], one-sided p 0.0202 (margin 0.02; hf2icbhi +1.0933, spr2icbhi +0.0577)
M6: +0.0457 [-0.1183, +0.1684], one-sided p 0.2777 (margin 0.00; hf2icbhi +0.1032, spr2icbhi -0.0118)
M2: +0.0088 [-0.0990, +0.0854], one-sided p 0.4326 (margin 0.00; hf2icbhi -0.0737, spr2icbhi +0.0914)
M3: +0.0088 [-0.0936, +0.0841], one-sided p 0.4244 (margin 0.00; hf2icbhi -0.0737, spr2icbhi +0.0914)
M1: +0.0088 [-0.0963, +0.0801], one-sided p 0.4344 (margin 0.00; hf2icbhi -0.0737, spr2icbhi +0.0914)
M5: +0.0000 [+0.0000, +0.0000], one-sided p 1.0000 (margin 0.00; hf2icbhi +0.0000, spr2icbhi +0.0000)
M4: -0.0147 [-0.1164, +0.0637], one-sided p 0.6536 (margin 0.00; hf2icbhi -0.0737, spr2icbhi +0.0442)
Readings: acc_src +0.4646 [+0.3910, +0.5470] (hf2icbhi +0.5280, spr2icbhi +0.4012); acc_weak +0.3717 [+0.2562, +0.5090] (hf2icbhi +0.4484, spr2icbhi +0.2950); acc_lab +0.4705 [+0.3851, +0.5205] (hf2icbhi +0.4661, spr2icbhi +0.4749); acc_seg +0.4617 [+0.3850, +0.5304] (hf2icbhi +0.5398, spr2icbhi +0.3835); acc_both +0.4749 [+0.3834, +0.5349] (hf2icbhi +0.4749, spr2icbhi +0.4749); acc_weak_lab +0.4218 [+0.3210, +0.5779] (hf2icbhi +0.4366, spr2icbhi +0.4071); gain_lab_full +0.0059 [-0.1132, +0.0863] (hf2icbhi -0.0619, spr2icbhi +0.0737); gain_seg_full -0.0029 [-0.0917, +0.0347] (hf2icbhi +0.0118, spr2icbhi -0.0177); gain_lab_full_weak +0.0501 [-0.0676, +0.1860] (hf2icbhi -0.0118, spr2icbhi +0.1121); gain_seg_full_weak +0.0900 [-0.0431, +0.1857] (hf2icbhi +0.0914, spr2icbhi +0.0885); credit_seg +0.0265 [+0.0019, +0.0542] (hf2icbhi +0.0147, spr2icbhi +0.0383); credit_lab +0.2375 [+0.1203, +0.3465] (hf2icbhi +0.2891, spr2icbhi +0.1858); credit_seg_refit +0.0472 [+0.0000, +0.1185] (hf2icbhi -0.0029, spr2icbhi +0.0973); credit_lab_refit +0.3304 [+0.2423, +0.4548] (hf2icbhi +0.3097, spr2icbhi +0.3510); credit_seg_pilot -0.1386 [-0.2488, -0.0444] (hf2icbhi -0.1976, spr2icbhi -0.0796); credit_lab_pilot +0.1740 [+0.0114, +0.3671] (hf2icbhi +0.2212, spr2icbhi +0.1268); credit_seg_weak +0.0678 [-0.0857, +0.1755] (hf2icbhi +0.0413, spr2icbhi +0.0944); credit_lab_weak +0.0339 [-0.0059, +0.0809] (hf2icbhi +0.0295, spr2icbhi +0.0383); credit_seg_refit_weak +0.1401 [+0.0018, +0.2711] (hf2icbhi +0.0767, spr2icbhi +0.2035); credit_lab_refit_weak +0.0885 [-0.0461, +0.2653] (hf2icbhi +0.0295, spr2icbhi +0.1475); cperf_lab +0.3392 [+0.2075, +0.4600] (hf2icbhi +0.3422, spr2icbhi +0.3363); cperf_seg +0.0221 [-0.0058, +0.0522] (hf2icbhi +0.0029, spr2icbhi +0.0413); bracket_lo_seg +0.0206 [-0.0220, +0.1061] (hf2icbhi -0.0177, spr2icbhi +0.0590); bracket_hi_seg -0.0251 [-0.1100, +0.0110] (hf2icbhi +0.0059, spr2icbhi -0.0560); refit_minus_realized +0.3245 [+0.2212, +0.4811] (hf2icbhi +0.3717, spr2icbhi +0.2773); interaction +0.0973 [+0.0409, +0.1510] (hf2icbhi +0.1150, spr2icbhi +0.0796); src_vs_seg1_given_lab1 -0.0044 [-0.0362, +0.0338] (hf2icbhi -0.0088, spr2icbhi +0.0000); abn_src +0.4884 [+0.3667, +0.6361] (hf2icbhi +0.4907, spr2icbhi +0.4861); abn_lab +0.5995 [+0.4991, +0.7029] (hf2icbhi +0.5741, spr2icbhi +0.6250); abn_seg +0.5556 [+0.4550, +0.7072] (hf2icbhi +0.5185, spr2icbhi +0.5926); abn_both +0.6481 [+0.5725, +0.7604] (hf2icbhi +0.6481, spr2icbhi +0.6481).
Decisions (share naming findings / share naming the better corner): hf2icbhi|transferred|fixed 1.00 / 0.00; hf2icbhi|transferred|matched 1.00 / 0.00; hf2icbhi|transferred|pilot-matched 1.00 / 0.00; hf2icbhi|transferred|perf 1.00 / 0.00; hf2icbhi|transferred|retrain-pilot 0.00 / 1.00; hf2icbhi|transferred|fixed-g 0.67 / 0.67; hf2icbhi|transferred|matched-g 1.00 / 0.33; hf2icbhi|transferred|pilot-matched-g 0.33 / 0.33; hf2icbhi|transferred|perf-g 1.00 / 0.33; hf2icbhi|transferred|retrain-pilot-g 0.33 / 0.33; hf2icbhi|weak|fixed 0.33 / 0.67; hf2icbhi|weak|matched 0.00 / 1.00; hf2icbhi|weak|pilot-matched 0.33 / 0.67; hf2icbhi|weak|perf 0.00 / 1.00; hf2icbhi|weak|retrain-pilot 0.00 / 1.00; hf2icbhi|weak|fixed-g 1.00 / 1.00; hf2icbhi|weak|matched-g 1.00 / 1.00; hf2icbhi|weak|pilot-matched-g 0.33 / 0.33; hf2icbhi|weak|perf-g 0.67 / 0.67; hf2icbhi|weak|retrain-pilot-g 0.33 / 0.33; spr2icbhi|transferred|fixed 1.00 / 1.00; spr2icbhi|transferred|matched 1.00 / 1.00; spr2icbhi|transferred|pilot-matched 1.00 / 1.00; spr2icbhi|transferred|perf 1.00 / 1.00; spr2icbhi|transferred|retrain-pilot 0.67 / 0.67; spr2icbhi|transferred|fixed-g 1.00 / 1.00; spr2icbhi|transferred|matched-g 1.00 / 1.00; spr2icbhi|transferred|pilot-matched-g 0.33 / 0.33; spr2icbhi|transferred|perf-g 1.00 / 1.00; spr2icbhi|transferred|retrain-pilot-g 0.00 / 0.00; spr2icbhi|weak|fixed 0.00 / 0.00; spr2icbhi|weak|matched 0.33 / 0.33; spr2icbhi|weak|pilot-matched 0.33 / 0.33; spr2icbhi|weak|perf 0.00 / 0.00; spr2icbhi|weak|retrain-pilot 0.33 / 0.33; spr2icbhi|weak|fixed-g 0.67 / 0.67; spr2icbhi|weak|matched-g 0.67 / 0.67; spr2icbhi|weak|pilot-matched-g 0.33 / 0.33; spr2icbhi|weak|perf-g 0.33 / 0.33; spr2icbhi|weak|retrain-pilot-g 0.33 / 0.33.
Pilot rows (boundaries, findings) per direction {'hf2icbhi': [14, 35], 'spr2icbhi': [14, 35]}; constant pilot refits {'hf2icbhi': 0, 'spr2icbhi': 0}.

## Honest outcome statements, written in advance
Incomplete run: if any frozen (direction, seed, group) file cannot be produced after a logged crash fix, score_part13.py
   refuses, nothing is scored, and the paper says Part 13 was not completed.
M1 pass: on ICBHI too, re-annotating findings bought X more accuracy than re-annotating boundaries. M1 not rejected (or
   guard failed): the step to re-annotate was not shown to be the findings on ICBHI; the paper says so and reports the
   rest as readings marked "not tested".
M2 pass: the matched rule named the better corner (accuracy advantage X). M2 not rejected: the matched rule was not shown
   to decide right on a fresh population; the paper does not recommend it as a decision rule.
M6 pass: when the segmenter was weakened, the matched rule named boundaries where they paid more and was right; it is
   not a constant.
   M6 not rejected: the paper says the matched rule was not shown to name segmentation when it should and that its
   decisions in Parts 12-13 may be those of a constant.
M3 pass: refit on a 1/16 pilot only, the matched rule still named the better corner. M3 not rejected: the matched rule
   was not shown to work at pilot cost; the paper says it needs annotated substitutions for the consumer's whole training
   set.
QL and QH pass (GQL, GQH): the bracket C_own <= D* <= C_perf held in the trained loss on a fresh population for the
   labelling step (within 0.02 nats), for the linear (and the tree-ensemble) consumer. Not rejected: the paper reports
   which side failed, by how much and for which family, and keeps the lemma as a statement under its assumption. The
   accuracy readings are reported either way.
Learnability (stated in advance from the first rehearsal): if M1 or M2 fails because re-annotating findings from
   HF_Lung to ICBHI did not pay while every rule credited findings, the paper says that ceiling-type credits, matched or
   not, measure the value of perfect annotation and cannot see whether the target set is large enough to learn the step,
   and reports the retraining pilot's choices next to them.
M5 pass: the matched rule's choices realized more than the textbook rule's. M5 not rejected: the two rules' choices were
   not shown to differ in value on ICBHI (they may have agreed); the paper reports their choice shares.
M4 pass: with the same annotated pilot, the matched rule decided better than retraining the pilot. M4 not rejected: the
   paper reports both rules' choice shares and makes no claim of a better decision at equal annotation.
Guard failure: reported as rejected on the pooled statistic without the pass wording, with the disagreeing direction named.

## Analysis plan
p13_reh.bat (development, no outcome) builds the icbhi_rec label file and feature copies, then runs the rehearsal for both
directions (target taggers on ICBHI FIT rows, read on ICBHI VALIDATION rows). p13_run.bat runs run_mca.py cf for hf2icbhi
and spr2icbhi with the frozen seeds. The runner is refused unless this Part reads "# Part 13 (FROZEN YYYY-MM-DD HH:MM
+-hhmm" with a stamp not in the future and with the code hash, constants sha256 and artifact fingerprint below,
PV3_TEST=1, the seeds equal the frozen list for that direction, no SCORED marker exists and no STARTED_mca_<direction>
marker exists (a second launch needs PV3_CRASHFIX=1, which re-runs only (seed, group) files that are missing,
unreadable, stamped with another hash or incomplete). Each (seed, group) file is written atomically and stamped with
the hash; outcomes are saved, never printed. Then score_part13.py once: refused unless frozen (code hash and constants
sha256; the artifact fingerprint is checked by the runner); refuses if any frozen dev or out file is missing, carries
another hash, lacks a key or has a wrong shape, or if a direction's outcome records differ between seeds; checks every
file before writing the one-read marker, which records the sha256 of every file; it may be re-run only under
PV3_CRASHFIX=1 while part13_summary.json does not exist. Then make_part13_tables.py. Nothing else is re-run.
Part-13 hash: bd3a90c4ac70
Constants sha256: ce31dbcfee93b42d6b30789125c74922cad95c2a24747decafa9ff89da8a80cf
Artifact fingerprint: 3c830a205b11

## Log
2026-10-15 (local session): post hoc Part-12 decision readings (posthoc/posthoc_part12_rules.py); prior-art sweep
wf_5bcce8dc; Part-13 code written and tested locally (tests/test_part13.py, 8 tests); this text.
2026-10-15 18:22 -0400 (local session): Part 13 FROZEN; p13_run.bat launched after this commit.
2026-10-15 18:23 -0400 (local session): p13_run.bat launched on the GPU box (freeze gate passed there: hash bd3a90c4ac70, constants ce31dbcfee93, artifacts 3c830a205b11). One launch, no crash fix. Finished about 19:37 (MCA_DONE CF for both directions; 50 out and 50 dev files).
2026-10-15 19:40 -0400 (local session): score_part13.py run once on copies of the 100 files (single read; marker with the sha256 manifest copied back). Fixed sequence QL, QH, GQL, GQH, M6, M2, M3, M1, M5, M4: QL +0.350 nats [+0.308, +0.401], QH +0.277 [+0.201, +0.352], GQL +0.621 [+0.491, +0.798], GQH +1.048 [+0.818, +1.352], all PASS (guards held); M6 +0.015 [-0.018, +0.050], p 0.181, NOT REJECTED (FAIL); M2, M3, M1, M5, M4 NOT TESTED (readings: M2 +0.076 [+0.029, +0.120], hf2icbhi +0.012, spr2icbhi +0.141; M3 +0.065; M1 +0.076; M5 +0.014 [+0.003, +0.029]; M4 +0.030 [-0.009, +0.065]). Accuracy bracket readings: BL +0.168, BH -0.033 [-0.087, +0.009] (trees GL +0.222, GH -0.038). The rehearsal's pattern of findings re-annotation not paying from HF_Lung to ICBHI did not hold on the outcome pools (gain_lab_full hf2icbhi +0.020, gain_seg_full +0.008). Paper inputs: make_part13_tables.py into paper_v13; scorecard 49 of 72.

# Part 14 (FROZEN 2026-10-15 19:56 -0400): Matched training of neural consumers on two more datasets. Does a consumer trained on what its segmenter produces beat the annotation-trained consumer on the deployed pipeline?

Code (all in the frozen hash below; the list is part14_gate.HASHED): run_heads14.py (runner: rehearsal and cf modes),
score_part14.py (scorer with one-read marker, manifest and fixed-sequence tests), make_part14_tables.py,
make_part14_rehearsal.py, freeze_part14.py, part14_gate.py, p14_run.bat; Part 11's runner run_misled.py (imported
unchanged for the mixture-trained heads and the record-label read-out), Part 13's run_mca.py (ICBHI record label and
pools), their imports, all unchanged since their freezes; pv3/*. The artifact fingerprint covers the original
repository's aggregator, heads and ICBHI labels, the HF_Lung labels and features, the icbhi_rec build and the cached
head epochs used (out/estar_hflung_audioset.json, out/estar_icbhi_audioset.json, out/estar_icbhi_audioset_det.json).
Tests (not hashed): tests/test_part14.py (5 tests).

## Disclosures
1. Designed on 2026-10-15 after Parts 10-13 were read. The paper was reframed around consumer matching; the evidence
   that matched training raises DEPLOYED ACCURACY was readings only: Part 11 (SPRSound; heads trained with the weakest
   segmenter's output against status-quo heads, on that segmenter: +0.083, derived point; on the strongest, Q4 reading
   +0.036 [+0.017, +0.059], not tested because Q3 failed), Part 12 (logistic-regression consumer, both transfer
   directions: +0.229 [+0.192, +0.274]; adults to children +0.459, children to adults -0.000) and Part 13 (ICBHI:
   accuracy -0.033 [-0.087, +0.009], log-loss +0.277 nats [+0.201, +0.352], tested only as non-inferiority). Part 14 is
   the first pre-registered SUPERIORITY test of the training half, with neural consumers, on two datasets Part 11 did
   not use. The Part 13 result (no accuracy gain on ICBHI with the linear consumer) was known when this was designed.
2. Recipe: Part 11's, unchanged (run_misled.train_lrn, diag_on, the 0.5 mixture of annotated and segmenter cycles, the
   seeds), except that only the 1/16 and full segmenters are trained (crossfit_two: Part 10's code restricted to those two
   fractions, so the two segmenters are exactly Part 10's at those levels; checked by tests/test_part14.py) and Part 11's
   detector and geometry readings are dropped. The heads trained with the mixture are the matched consumer (they see
   the deployed segmenter's kind of output in half of their batches); a purely matched variant was not run.
3. Head epochs: the cached status-quo E* of each dataset (HF_Lung 4, from Part 8's status-quo heads; ICBHI 8, from the
   Part 1-6 heads, which predicted ICBHI's eight-class diagnosis, not this four-class label); the mixture-trained heads use
   the detector-trained E* where it exists (ICBHI 9), otherwise the status-quo E* (HF_Lung has none). Nothing is tuned.
4. Outcome pools: HF_Lung's Part-10 pools (train folder, 5 cluster groups; Part 10 and 12 outcomes were computed on these
   recordings for other pipelines) and ICBHI's Part-13 pools (Part 13 outcomes were computed on these recordings for the
   logistic-regression pipeline; no neural head was ever scored on the four-class ICBHI label). Seeds: ICBHI 5,
   HF_Lung 3 (the larger dataset; Part 10 also used 3 HF_Lung seeds).
5. Development evidence before this text: the rehearsal below (VALIDATION rows only).

## Design (per dataset in {hflung, icbhi_rec}, seed, outer group g)
FIT_g trains every model; OUT_g is scored. sq heads: status-quo heads on FIT_g's annotated cycles. lrn heads: mixture with
the cross-fitted S_1/16 cycles. lrn1 heads: mixture with the cross-fitted S_1 cycles. Outcomes on OUT_g: sq on S_1/16 and
S_1 cycles and on annotated cycles; lrn on S_1/16, S_1 and annotated cycles; lrn1 on S_1 and annotated cycles.

## Hypotheses (fixed sequence at one-sided 0.025 in the order H1, H2, H3: each is tested only if the previous one rejected)
Statistic: per (dataset, seed, group) file, the mean over labelled outcome recordings of the per-recording contrast;
   T = equal-weight mean of file means within a dataset, then the equal-weight mean of the two datasets. Bootstrap:
   10,000 replicates; seeds and patients (HF_Lung clusters) resampled independently within each dataset; one-sided
   p = (1 + replicates on the null side) / 10,001; intervals are the 2.5 and 97.5 percentiles.
Guard (required for a pass): both datasets' point estimates on the hypothesised side (above -0.01 for H3).
H1 (matched training, weakest segmenter): acc(lrn on S_1/16 cycles) - acc(sq on S_1/16 cycles) > 0. This is the lemma's
   part (a), A(f_0, X) - A(f_j, X) = C_perf - D*, as a superiority test in accuracy.
H2 (matched training, strongest segmenter): acc(lrn1 on S_1 cycles) - acc(sq on S_1 cycles) > 0.
H3 (bracket, lower side): D* - C_own = acc(sq on annotated) - acc(lrn on annotated) > -0.01 (non-inferiority).

## Rehearsal results (VALIDATION rows: {'hflung': 1010, 'icbhi_rec': 113} labelled recordings per dataset; seeds {'hflung': [42, 123], 'icbhi_rec': [42, 123, 456]}; seeds and patients resampled, crossed; every rehearsal file was produced by run_heads14.py and its imports exactly as hashed below; the scorer's test order and this text were completed after reading it)
H1: +0.0402 [-0.0438, +0.1192], one-sided p 0.1885 (margin 0.00; hflung +0.0302, icbhi_rec +0.0501)
H2: -0.0327 [-0.1228, +0.0529], one-sided p 0.7413 (margin 0.00; hflung -0.0594, icbhi_rec -0.0059)
H3: -0.0265 [-0.1106, +0.0463], one-sided p 0.6081 (margin 0.01; hflung -0.0470, icbhi_rec -0.0059)
Readings: acc_sq_lo +0.5035 [+0.3959, +0.6092] (hflung +0.5262, icbhi_rec +0.4808); acc_sq_hi +0.5442 [+0.4280, +0.6566] (hflung +0.5545, icbhi_rec +0.5339); acc_sq_orc +0.5405 [+0.4203, +0.6636] (hflung +0.5500, icbhi_rec +0.5310); acc_lrn_lo +0.5437 [+0.4723, +0.6071] (hflung +0.5564, icbhi_rec +0.5310); acc_lrn_hi +0.5805 [+0.5023, +0.6572] (hflung +0.6005, icbhi_rec +0.5605); acc_lrn_orc +0.5670 [+0.4761, +0.6490] (hflung +0.5970, icbhi_rec +0.5369); acc_lrn1_hi +0.5115 [+0.4253, +0.6227] (hflung +0.4950, icbhi_rec +0.5280); acc_lrn1_orc +0.5145 [+0.4203, +0.6358] (hflung +0.5010, icbhi_rec +0.5280); c_own +0.0232 [-0.0073, +0.0568] (hflung +0.0406, icbhi_rec +0.0059); c_perf +0.0370 [-0.0082, +0.0838] (hflung +0.0238, icbhi_rec +0.0501); d_star -0.0032 [-0.0877, +0.0841] (hflung -0.0064, icbhi_rec +0.0000); real_matched -0.0322 [-0.1079, +0.0646] (hflung -0.0614, icbhi_rec -0.0029); real_sq +0.0407 [+0.0088, +0.0804] (hflung +0.0282, icbhi_rec +0.0531); lrn_hi_minus_lrn1_hi +0.0689 [-0.0192, +0.1361] (hflung +0.1054, icbhi_rec +0.0324); abn_sq_lo +0.4148 [+0.2744, +0.5505] (hflung +0.3528, icbhi_rec +0.4769); abn_lrn_lo +0.4868 [+0.3576, +0.5764] (hflung +0.4459, icbhi_rec +0.5278).

## Honest outcome statements, written in advance
Incomplete run: if any frozen file cannot be produced after a logged crash fix, nothing is scored and the paper says so.
H1 pass: on two more datasets, heads trained on the weak segmenter's output beat heads trained on annotated events on that
   segmenter's output by X. H1 not rejected (or guard failed): matched training was not shown to raise deployed accuracy
   with neural consumers; with Part 13 this leaves the accuracy gain shown only where the upstream output departs far from
   annotation, and the paper says so; H2 and H3 are readings marked "not tested".
H2 pass: the gain held with the strongest segmenter. Not rejected: the paper says the gain was not shown once the
   segmenter is strong.
H3 pass: the lower side of the bracket held for neural consumers in accuracy (within 0.01). Not rejected: reported with
   its size.
Guard failure: reported as rejected on the pooled statistic without the pass wording, with the disagreeing dataset named.

## Analysis plan
p14_run.bat runs run_heads14.py cf for icbhi_rec (seeds 42, 123, 456, 789, 1234) and hflung (42, 123, 456). The runner
is refused unless this Part reads "# Part 14 (FROZEN YYYY-MM-DD HH:MM +-hhmm" with a stamp not in the future and with
the code hash, constants sha256 and artifact fingerprint below, PV3_TEST=1, the seeds equal the frozen list, no SCORED
marker exists and no STARTED_heads14_<dataset> marker exists (a second launch needs PV3_CRASHFIX=1, which re-runs only
missing, unreadable or wrongly stamped files). Each file is written atomically and stamped with the hash; outcomes are
saved, never printed. Then score_part14.py once (refused unless frozen; checks every file before writing the one-read
marker with the sha256 manifest; may be re-run only under PV3_CRASHFIX=1 while part14_summary.json does not exist), then
make_part14_tables.py. Nothing else is re-run.
Part-14 hash: 1ab0463c0f89
Constants sha256: 2b32fd106e3fcb64275ca83992fa8fdd66c9a05485517f1c4f2a1cbf9398181d
Artifact fingerprint: 80ca8d5d51ae

## Log
2026-10-15 (local session): Part 13 scored; paper reframed around consumer matching; Part-14 code written and tested
locally (tests/test_part14.py, 5 tests); rehearsal launched (ICBHI 3 seeds, HF_Lung 2 seeds); this text.
2026-10-15 19:56 -0400 (local session): Part 14 FROZEN; p14_run.bat launched after this commit.
2026-10-15 ~21:20 -0400 (local session): p14_run.bat finished (40 files; one launch, no crash fix). score_part14.py run once (single read; marker with sha256 manifest copied back). H1 -0.006 [-0.035, +0.022], p 0.688, FAIL (HF_Lung +0.014, ICBHI -0.026); H2 and H3 NOT TESTED (readings: H2 -0.009 [-0.041, +0.028]; H3 +0.008 [-0.020, +0.037]). Readings: C_own +0.015, C_perf +0.016, D* +0.022 (the annotation-trained heads barely degraded on segmenter output here; weakest segmenter event F1 0.59 on both datasets). Paper inputs: make_part14_tables.py into paper_v13; scorecard 49 of 75 (Part 16 not yet added).
2026-10-15 ~21:30 -0400 (local session): POST HOC reading on Parts 12-13 saved dev/out files (after their reads): the over-credit gap measured on the DEV rows, acc(v00) - acc(v01r_own) at the transferred state, predicted the matched-training gain on OUT across 100 (direction, seed, group) files (Pearson r 0.894; direction means dev/out: hf2spr +0.444/+0.459, spr2hf +0.007/-0.000, hf2icbhi -0.012/-0.012, spr2icbhi -0.044/-0.054); a rule "use the matched consumer if the dev gap exceeds 0.02" fired in 38 files with mean out gain +0.298 and not in 62 with -0.024. Added to Part 15 (not yet frozen) as a pre-declared reading.

# Part 16 (FROZEN 2026-10-15 21:02 -0400): Is the pipeline worth having? An end-to-end model on the target's record labels against the ported pipeline.

Code (all in the frozen hash below; the list is part16_gate.HASHED): run_e2e16.py, score_part16.py, make_part16_tables.py,
make_part16_rehearsal.py, freeze_part16.py, part16_gate.py, p16_run.bat; Part 9's run_transfer.py (the clip classifier,
imported unchanged) and Parts 10-13's helpers (splits, loaders), unchanged since their freezes; pv3/*. Tests (not hashed):
tests/test_part16.py.

## Disclosures
1. Designed on 2026-10-15 after Parts 10-13 were read and Part 14 was frozen, because a reviewer would ask whether a
   pipeline is worth having against a model trained end to end on record labels. The pipeline arms are Parts 12-13's saved
   outcome predictions (read before: Part 12 on 2026-10-11, Part 13 on 2026-10-15); only the end-to-end predictions are new.
   The comparison is therefore paired against known pipeline accuracies; the end-to-end accuracy on these outcome rows has
   never been computed.
2. End-to-end model: Part 9's clip classifier (attention pooling over the frozen AST frames, trained on record labels),
   unchanged; epochs from Part 9's cache for SPRSound (10) and HF_Lung (4); ICBHI's by Part 9's procedure (5-fold CV inside
   ICBHI FIT, seed 42) in the rehearsal: 9, cached in e2e16/clip_epochs_icbhi_rec.json (Part 9's cache file is not touched).
   Part 9 found this classifier below the majority label on SPRSound 2022 in-domain; it is untuned.
3. Development evidence: the rehearsal below, which paired end-to-end validation predictions with the Parts 12-13 rehearsal
   files on the same validation rows. It showed the end-to-end model ABOVE the transferred pipeline (W1 -0.052) and close
   to the re-annotated pipeline (W2 +0.012, W3 +0.021); the hypotheses were therefore set as non-inferiority of the
   annotated pipeline (margin 0.02), and W1 is a reading.
4. Same splits, seeds and outcome rows as Parts 12-13 (checked row for row by the scorer); for ICBHI one end-to-end file
   per (seed, group) serves both directions.

## Hypotheses (fixed sequence at one-sided 0.025 in the order W3, W2: each tested only if the previous one rejected)
Statistic: per (direction, seed, group), the mean over labelled outcome recordings of the per-recording contrast; equal
   weight over files within a direction, then over the four directions (hf2spr, spr2hf, hf2icbhi, spr2icbhi). Bootstrap:
   10,000 replicates, seeds and patients (clusters) resampled within each direction, crossed; p = (1 + replicates with
   T <= -0.02) / 10,001.
Guard: every direction's point estimate above -0.02.
W3: fully re-annotated pipeline minus end-to-end > -0.02.
W2: pipeline with findings re-annotated on all target patients (source segmenter kept) minus end-to-end > -0.02.
Reading: W1, transferred pipeline (target record labels only, as the end-to-end model) minus end-to-end.

## Rehearsal results (VALIDATION rows: {'hf2spr': 211, 'spr2hf': 1010, 'hf2icbhi': 113, 'spr2icbhi': 113} labelled recordings per dataset; seeds ['hf2icbhi_123', 'hf2icbhi_42', 'hf2icbhi_456', 'hf2spr_123', 'hf2spr_1234', 'hf2spr_42', 'hf2spr_456', 'hf2spr_789', 'spr2hf_123', 'spr2hf_42', 'spr2hf_456', 'spr2icbhi_123', 'spr2icbhi_42', 'spr2icbhi_456']; seeds and patients resampled, crossed; every rehearsal file was produced by run_e2e16.py and its imports exactly as hashed below; the scorer's test order and this text were completed after reading it)
W3: +0.0210 [-0.0638, +0.0865], one-sided p 0.1880 (margin 0.02; hf2spr +0.0199, spr2hf +0.0937, hf2icbhi -0.0147, spr2icbhi -0.0147)
W2: +0.0122 [-0.0617, +0.0671], one-sided p 0.2227 (margin 0.02; hf2spr +0.0161, spr2hf +0.0710, hf2icbhi -0.0236, spr2icbhi -0.0147)
Readings: acc_e2e +0.5770 [+0.5057, +0.6490] (hf2spr +0.7896, spr2hf +0.5389, hf2icbhi +0.4897, spr2icbhi +0.4897); acc_pipe_src +0.5253 [+0.4477, +0.6110] (hf2spr +0.7479, spr2hf +0.4241, hf2icbhi +0.5280, spr2icbhi +0.4012); acc_pipe_lab +0.5891 [+0.5326, +0.6378] (hf2spr +0.8057, spr2hf +0.6099, hf2icbhi +0.4661, spr2icbhi +0.4749); acc_pipe_full +0.5980 [+0.5394, +0.6426] (hf2spr +0.8095, spr2hf +0.6327, hf2icbhi +0.4749, spr2icbhi +0.4749); W1 -0.0517 [-0.1079, -0.0007] (hf2spr -0.0417, spr2hf -0.1149, hf2icbhi +0.0383, spr2icbhi -0.0885).

## Honest outcome statements, written in advance
W3 pass: with event annotation the pipeline was not worse than an end-to-end model on record labels, and it also names the
   findings. Not rejected: the paper says the pipeline was not shown to match an end-to-end model even with full annotation.
W2 pass: re-annotating findings alone (keeping the transferred segmenter) matched the end-to-end model. Not rejected: said.
W1 (reading): if negative, the paper says that with record labels only, an end-to-end model beat the transferred pipeline,
   so the pipeline's case on a new population rests on annotating its findings, which is where consumer matching applies.
Incomplete run: nothing is scored and the paper says so.

## Analysis plan
p16_run.bat runs run_e2e16.py cf for sprsound, hflung and icbhi_rec with seeds 42, 123, 456, 789, 1234; refused unless
frozen (code hash, constants sha256, artifact fingerprint), PV3_TEST=1, the frozen seeds, no SCORED marker and no STARTED
marker (crash fix only under PV3_CRASHFIX=1, missing files only). Then score_part16.py once (marker with sha256 manifest of
the Part-16 files; refuses if any file is missing, wrongly stamped or has outcome rows that differ from the Part-12/13
file), then make_part16_tables.py.
Part-16 hash: 6532cb4906c4
Constants sha256: a0b71021bd84f89f8779fb9005bb7e94c07ecf38f5e6deafddae1f3c14c2b689
Artifact fingerprint: 112777d1fe88

## Log
2026-10-15 (local session): Part-16 code written; rehearsal run (ICBHI epochs computed); this text.
2026-10-15 21:02 -0400 (local session): Part 16 FROZEN; p16_run.bat launched after this commit.
2026-10-15 21:03 -0400 (local session): p16_run.bat launched on the GPU box (gate passed there: hash 6532cb4906c4, constants a0b71021bd84, artifacts 112777d1fe88); finished within minutes (75 files).
2026-10-15 21:06 -0400 (local session): score_part16.py run once (single read; marker with the sha256 manifest of the 75 Part-16 files copied back). W3 +0.015 [-0.004, +0.036], p 0.0004, REJECTED BUT GUARD FAILED (spr2hf -0.021 below -0.02): not a pass; W2 +0.009 [-0.011, +0.028], p 0.0020, PASS (every direction above -0.02). Reading W1 -0.071 [-0.101, -0.043] (with record labels only, the end-to-end model beat the transferred pipeline). End-to-end accuracy 0.542; pipeline transferred 0.472, findings re-annotated 0.551, fully re-annotated 0.558.
2026-10-15 (local session): Part 14 frozen 19:56 (hash 1ab0463c0f89; artifacts 80ca8d5d51ae) and launched; the local gate-check helper had a typo (it called part13_hash) and the launch command ran anyway; the runner's own freeze gate passed on the GPU box before any file was written (log line "Part-14 freeze gate passed ... hash 1ab0463c0f89").

# Part 15 (FROZEN 2026-10-15 21:52 -0400): Consumer matching in a second clinical domain. ECG: beat detection, beat classification, and the window label.

Code (all in the frozen hash below; the list is part15_gate.HASHED): ecg/prep.py (data build), ecg/models.py (detector,
classifier, end-to-end baseline, presence), run_ecg15.py (runner), score_part15.py, make_part15_tables.py,
make_part15_rehearsal.py, freeze_part15.py, part15_gate.py, p15_run.bat. Tests (not hashed): tests/test_part15.py. The
artifact fingerprint covers the two built data files (ecg/ecg_mitdb.npz, ecg/ecg_svdb.npz).

## Disclosures
1. Designed on 2026-10-15 after Parts 10-13 were read and Parts 14 and 16 were frozen, to test consumer matching outside
   respiratory sound, as a reviewer would ask. Data: PhysioNet's MIT-BIH Arrhythmia Database (mitdb; 48 records, 47
   subjects, 360 Hz, Boston, 1975-79) and MIT-BIH Supraventricular Arrhythmia Database (svdb; 78 records, 128 Hz, chosen
   for supraventricular ectopy), downloaded on 2026-10-15 with the author's approval; no model of this project had seen
   them. The author has general knowledge of MIT-BIH as a benchmark.
2. Build (ecg/prep.py): channel 0, resampled to 128 Hz, non-overlapping 30-s windows with at least 5 annotated beats,
   z-scored per window; beat classes by the AAMI EC57 grouping (normal-type N, L, R, e, j and fusion F; supraventricular
   A, a, J, S; ventricular V, E; unclassifiable and paced symbols counted as normal-type); MIT-BIH's paced records 102, 104,
   107 and 217 excluded (AAMI EC57); records 201 and 202 one patient. Window label: none / supraventricular / ventricular /
   both present, the same four-class structure as the lung labels. Counts are printed by the build and reported.
3. Models (ecg/models.py; small 1-D CNNs, fixed epochs, not tuned): detector trained with BCE on frames within one frame
   (31 ms) of an annotated R peak, decoded by local maxima above 0.5 at least 0.25 s apart, matched within 150 ms;
   classifier on a 1-s segment plus five RR features from the beat list it is given; consumer: multinomial logistic
   regression (C = 1) on [max P(S), max P(V), product]; end-to-end baseline: a 1-D CNN from the window to its label,
   trained on window labels only. All were written before any rehearsal output was read and were smoke-tested on
   synthetic signals only.
4. Design as Parts 12-13: per direction (mit2sv, sv2mit), seed and target outer group g, source models trained on all
   source windows; target models at 1/16 and all of FIT_g's patients, cross-fitted on FIT_g (5 patient folds; if a fold's
   training subset is empty the whole subset is used, counted and reported); target VALIDATION = patients with
   md5('part15val_<patient>') mod 100 < 20 (decisions; never outcomes); other patients in 5 groups by
   md5('part15outer_<patient>') mod 5. Five seeds per direction.
5. Development evidence before this text: the rehearsal below (VALIDATION patients only), and a post-hoc reading on
   Parts 12-13 (2026-10-15): the over-credit gap measured on DEV predicted the matched-training gain on OUT across 100
   files (r 0.894; a rule 'use the matched consumer if the DEV gap exceeds 0.02' gained +0.298 where it fired). Part 15
   repeats it as a PRE-DECLARED READING (Spearman correlation over files with a 10,000-permutation p, and the rule against
   always using the matched consumer); it cannot be rehearsed, since the rehearsal has no separate DEV.

## Hypotheses (fixed sequence at one-sided 0.025 in the order QL, QH, E1, E2, E4, E3: each tested only if the previous one rejected)
Statistic: per (direction, seed, group), the mean over outcome windows of the per-window contrast; equal weight over files
   within a direction, then over the two directions. Bootstrap: 10,000 replicates, seeds and patients resampled within
   each direction, crossed. Guard: every tested direction's point estimate on the hypothesised side (above -margin for QL, QH). The order and E3's
   restriction to one direction were set from the rehearsal, before the freeze.
QL: D* - C_own for the findings step in log-loss, ll(01) - ll(01r) at (src, src) > -0.02 nats.
QH: C_perf - D* for the findings step in log-loss, ll(01r_own) - ll(00) at (src, src) > -0.02 nats.
E1: matched training in accuracy: acc(00) - acc(01r_own) at (src, src) > 0 (the matched consumer against the consumer fitted
   on annotated-finding presence, both on the deployed pipeline).
E2: the matched rule decides right: acc(corner of its choice) - acc(other corner) > 0 (choice on DEV at (src, src)).
E3: matched minus textbook choice > 0, tested from SVDB to MIT-BIH only: in the rehearsal the two rules always agreed from
   MIT-BIH to SVDB (E3 exactly 0 there), while from SVDB to MIT-BIH the textbook rule named boundaries in one of three
   files (its credit for labelling was -0.238 there: a false ceiling); the other direction and the mean of both are readings.
E4: the pipeline with findings re-annotated on all target patients minus the end-to-end model on the target's window labels
   > 0.

## Rehearsal results (VALIDATION rows: {'mit2sv': 1080, 'sv2mit': 600} labelled recordings per dataset; seeds {'mit2sv': [42, 123, 456], 'sv2mit': [42, 123, 456]}; seeds and patients resampled, crossed; every rehearsal file was produced by run_ecg15.py and its imports exactly as hashed below; the scorer's test order and this text were completed after reading it)
QL: +0.4276 [+0.3057, +0.5578], one-sided p 0.0002 (margin 0.02; mit2sv +0.4544, sv2mit +0.4008)
QH: +0.5140 [+0.1741, +0.9347], one-sided p 0.0010 (margin 0.02; mit2sv +0.5990, sv2mit +0.4290)
E1: +0.0768 [+0.0203, +0.1381], one-sided p 0.0022 (margin 0.00; mit2sv +0.0309, sv2mit +0.1228)
E2: +0.1082 [+0.0394, +0.1920], one-sided p 0.0007 (margin 0.00; mit2sv +0.0941, sv2mit +0.1222)
E4: +0.1316 [+0.0397, +0.2438], one-sided p 0.0017 (margin 0.00; mit2sv +0.1216, sv2mit +0.1417)
E3: +0.0389 [+0.0000, +0.1389], one-sided p 0.2972 (margin 0.00; sv2mit +0.0389)
Readings: acc_src +0.7465 [+0.6540, +0.8329] (mit2sv +0.6691, sv2mit +0.8239); acc_lab +0.8144 [+0.7311, +0.8839] (mit2sv +0.7704, sv2mit +0.8583); acc_seg +0.7062 [+0.6039, +0.8003] (mit2sv +0.6762, sv2mit +0.7361); acc_both +0.8119 [+0.7267, +0.8848] (mit2sv +0.7799, sv2mit +0.8439); acc_e2e +0.6827 [+0.5622, +0.7885] (mit2sv +0.6488, sv2mit +0.7167); gain_lab_full +0.0678 [+0.0165, +0.1275] (mit2sv +0.1012, sv2mit +0.0344); gain_seg_full -0.0403 [-0.1182, +0.0190] (mit2sv +0.0071, sv2mit -0.0878); credit_lab +0.1556 [+0.0278, +0.2719] (mit2sv +0.3306, sv2mit -0.0194); credit_seg +0.0181 [-0.0162, +0.0550] (mit2sv +0.0269, sv2mit +0.0094); credit_lab_refit +0.2531 [+0.1669, +0.3463] (mit2sv +0.3306, sv2mit +0.1756); credit_seg_refit +0.0210 [+0.0042, +0.0430] (mit2sv +0.0265, sv2mit +0.0156); cperf_lab +0.3299 [+0.2230, +0.4441] (mit2sv +0.3614, sv2mit +0.2983); BL +0.0975 [+0.0150, +0.2214] (mit2sv +0.0000, sv2mit +0.1950); BH +0.0768 [+0.0184, +0.1326] (mit2sv +0.0309, sv2mit +0.1228); realized_minus_fixed_lab -0.0877 [-0.1770, +0.0336] (mit2sv -0.2293, sv2mit +0.0539); both_minus_e2e +0.1292 [+0.0369, +0.2422] (mit2sv +0.1312, sv2mit +0.1272); src_minus_e2e +0.0638 [-0.0442, +0.1856] (mit2sv +0.0204, sv2mit +0.1072); abn_src +0.6466 [+0.5143, +0.7643] (mit2sv +0.5725, sv2mit +0.7207); abn_lab +0.7199 [+0.5847, +0.8405] (mit2sv +0.7088, sv2mit +0.7310); abn_e2e +0.6133 [+0.4752, +0.7437] (mit2sv +0.5419, sv2mit +0.6847).

## Honest outcome statements, written in advance
QL, QH pass: the lemma's bracket held in a second clinical domain in the trained loss. Not rejected: reported with size.
E1 pass: matched training raised deployed accuracy on ECG. Not rejected: the paper says it was not shown in ECG.
E2, E3 pass: the matched rule chose the step real re-annotation rewarded, and better than the textbook rule. Not rejected
   (or not tested): reported as readings.
E4 pass: with findings re-annotated the ECG pipeline beat an end-to-end model on window labels. Not rejected: said.
Incomplete run: nothing is scored and the paper says so.

## Analysis plan
p15_run.bat runs run_ecg15.py cf for mit2sv and sv2mit with seeds 42, 123, 456, 789, 1234; refused unless frozen (code
hash, constants sha256, artifact fingerprint), PV3_TEST=1, the frozen seeds, no SCORED marker and no STARTED marker (crash
fix only under PV3_CRASHFIX=1). Then score_part15.py once (one-read marker with sha256 manifest; refuses if any file is
missing, wrongly stamped or has wrong keys), then make_part15_tables.py.
Part-15 hash: caa0b080ef0b
Constants sha256: bd3b212e42e4f804d4b9f5c0712190fe0ac7b54aece24bdbf1c9e8d82a254307
Artifact fingerprint: 704672533b36

## Log
2026-10-15 (local session): ECG data downloaded (approved), code written and smoke-tested on synthetic signals; this text.
2026-10-15 21:52 -0400 (local session): Part 15 FROZEN; p15_run.bat launched after this commit.
2026-10-15 21:52 -0400 (local session): p15_run.bat launched on the GPU box (gate passed there: hash caa0b080ef0b, constants bd3b212e42e4, artifacts 704672533b36). One launch, no crash fix. Finished 22:42 (ECG15_DONE CF for mit2sv and sv2mit; 50 out and 50 dev files).
2026-10-15 ~22:45 -0400 (local session): score_part15.py run ONCE (p15_score.sh; gate passed; SCORED.marker with sha256 manifest of the 100 files written and copied to the GPU box). Results in test order: QL +0.443 [+0.370, +0.518] pass; QH +1.097 [+0.811, +1.391] pass; E1 +0.115 [+0.062, +0.189] pass (mit2sv +0.035, sv2mit +0.196); E2 +0.058 [+0.008, +0.105], p 0.012, rejected but the GUARD FAILED (sv2mit -0.019: re-annotating findings on every target patient bought -0.020 there), so E2 is a miss; E4 +0.014 [-0.035, +0.059], p 0.29, not rejected (miss); E3 not tested (reading +0.008, sv2mit). Pre-declared gap reading: Spearman 0.467 (permutation p 0.0006, 50 files); the 0.02 rule fired in 39 files and cost -0.026 against always using the matched consumer. Effects were smaller than in the rehearsal (E4 rehearsal +0.132, read +0.014). Part 15 scorecard 3/6; all parts 53/83.

# Part 17 (FROZEN 2026-10-16 08:22 -0400): A dose-response positive control for the matched credit in ECG. When the detection step, not findings, is the bottleneck, does the matched credit name it, does choosing by it beat always re-annotating (or correcting) findings, does the bracket hold for the detection step, and is the safe training rule never worse than the status quo?

## Why this part
In every setting of Parts 12, 13 and 15 the step worth re-annotating was findings, so the matched credit was never shown to
beat the simple rule "always re-annotate findings" (Part 12 post hoc: both right in 84% of adult-to-child files), and the
one positive control (Part 13, M6: a lung segmenter weakened by keeping 10% of its units) failed. Part 17 builds a state
in which detection is the bottleneck by construction and asks whether the matched credit, computed on development
patients, names it, and whether its choice then beats always re-annotating findings on held-out patients. It also tests
the lemma's bracket for the DETECTION step in log-loss (Parts 13 and 15 tested it for the findings step only).

## Design (run_ecg17.py; Part 15's pipeline, data, splits, source and target models)
Directions mit2sv and sv2mit; seeds 42, 123, 456, 789, 1234; five target outer groups (Part 15's hash salts: the same
FIT, DEV and OUT patients as Part 15, scored here for a new quantity). Source detector and classifier trained on all
source windows (Part 15's seeds); target detector and classifier trained on all FIT_g patients (Part 15's cross-fitted
models, all-patients fraction). Weak state: the source detector's detected beats are kept only if
md5('part17weak_<target row>_<sample>') mod 100 < KEEP (fixed, independent of the seed; no beat is added or moved).
Options S in {src, weak, 1}, L in {src, 1}; consumers and substitutions as Part 15 (f0 fitted on each pair's own
cross-fitted presence; 10 = annotated beats with L's probabilities; 01 = annotated classes on S's detected beats; 01r and
10r refit on the substituted presence; 01r_own and 10r_own those refits read on the pair's own presence). Class
probabilities saved at every (S, src) pair.
At the weak state (S weak, L src): the detection corner is (S 1, L src) (the weak detector replaced by the target-trained
detector); the findings corner is (S weak, L 1) (the source classifier replaced by the target-trained classifier).
Matched rule (on DEV): detection if acc(v10r) > acc(v01r) at the weak state, ties to findings. Textbook rule: v10 vs v01.

## Keep rates and the primary state (DISCLOSED CHANGE after the rehearsal)
All four keep rates (50, 30, 20, 10) are run and every contrast is reported at each (dose-response readings). The tests
use one primary rate. The rule written BEFORE the rehearsal was read was: the largest keep rate at which re-annotating
detection realized more than re-annotating findings in every (direction, seed) on validation patients. It selects 50.
The rehearsal then showed that at 50 (and 30) detection's matched D* was BELOW findings' in every (direction, seed) of
MIT-BIH to SVDB: the matched credit, which prices PERFECT annotation, named findings although re-annotating detection
paid more (a learnability gap: perfect beat labels on half the beats are informative, but a retrained classifier cannot
supply them because the missing beats corrupt its RR features; Part 15 showed the same gap from SVDB to MIT-BIH). A
positive control for the matched credit needs a state where detection is the better step both for use-time correction
(D*) and for annotation (realized gain), so the primary rate is the LARGEST keep rate meeting both in every (direction,
seed) on validation. This rule was set after reading the rehearsal and is disclosed as such; at 50 and 30 the matched
credit's annotation choice is reported as a pre-declared reading and the paper states the learnability limit.
Primary: KEEP = 20 (the largest rehearsed keep rate at which detection was the better step both in matched D* and in realized annotation gain in every (direction, seed); the rule written before the rehearsal selected 50).

## Hypotheses (fixed sequence at one-sided 0.025 in the order KL, KH, K1, S1, U1: each is tested only if the previous one rejected)
Statistic (Part 15's): per (direction, seed, group) file, the mean over outcome windows of the per-window contrast; T =
equal-weight mean of file means within a direction, then over the two directions. 95% intervals and one-sided p from
10,000 crossed bootstrap replicates (seeds and patients resampled independently within each direction). Guard: every
direction's point estimate on the hypothesised side (above -margin for non-inferiority); a test passes only if it is
rejected AND its guard holds.
KL (lemma (b), detection step, log-loss): nll(v10) - nll(v10r) > -0.02 nats at the primary weak state (D* - C_own).
KH (lemma (a), detection step, log-loss): nll(v10r_own) - nll(v00) > -0.02 nats at the primary weak state (C_perf - D*).
K1 (annotation, positive control): acc(corner of the matched choice) - acc(findings corner) > 0 at the primary weak
   state: re-annotating the step the matched credit names (by real retraining) against always re-annotating findings.
S1 (safe training): on DEV keep the matched consumer if its accuracy is at least the status-quo consumer's (fitted on
   annotated beats, read on the pipeline's own output), else the status quo; that choice minus the status quo, per window,
   averaged over the four weak states: > -0.02 (non-inferiority).
U1 (use-time correction): correcting the step the matched credit names on DEV (read with the matched consumer, v10r or
   v01r) minus always correcting findings (v01r): > 0 at the primary weak state.
Readings (no threshold): at every keep rate, K1, U1 and K2 (matched minus textbook choice; in the rehearsal the two rules
agreed at the primary rate, so K2 is not tested) and accuracy at the source and weak states; realized gains of re-annotating detection and findings at
the weak state; textbook, matched and annotation-trained credits of both steps; matched choice minus the other corner;
textbook choice minus findings; matched-training gain (acc(v00) - acc(v10r_own)); abnormal-window recall at the weak state
and both corners; each rule's decision shares; detection F1 and beats per window per detector.

## Rehearsal results at KEEP = 20 (VALIDATION rows: {'mit2sv': 1080, 'sv2mit': 600} windows per direction; seeds {'mit2sv': [42, 123, 456], 'sv2mit': [42, 123, 456]}; seeds and patients resampled, crossed; decisions and outcomes both on the validation rows, so decision statistics are optimistic; every rehearsal file was produced by run_ecg17.py and its imports exactly as hashed below except for the scoring and freeze scripts, which were completed after reading it)
KL: +0.3003 [+0.1477, +0.4509], one-sided p 0.0005 (margin 0.02; mit2sv +0.2366, sv2mit +0.3639)
KH: +1.1478 [+0.7985, +1.5681], one-sided p 0.0002 (margin 0.02; mit2sv +0.5078, sv2mit +1.7877)
K1: +0.1411 [+0.0739, +0.2151], one-sided p 0.0002 (margin 0.00; mit2sv +0.2022, sv2mit +0.0800)
S1: +0.3137 [+0.1904, +0.4405], one-sided p 0.0002 (margin 0.02; mit2sv +0.1211, sv2mit +0.5063)
U1: +0.0630 [-0.0116, +0.1311], one-sided p 0.0462 (margin 0.00; mit2sv +0.0454, sv2mit +0.0806)
Keep 50 readings: acc_weak +0.6461 [+0.5542, +0.7296] (mit2sv +0.5034, sv2mit +0.7889); gain_seg +0.0600 [-0.0171, +0.1253] (mit2sv +0.1728, sv2mit -0.0528); gain_lab -0.0478 [-0.1417, +0.0302] (mit2sv -0.0012, sv2mit -0.0944); credit_seg -0.0623 [-0.1731, +0.0248] (mit2sv +0.0343, sv2mit -0.1589); credit_lab -0.0521 [-0.1548, +0.0405] (mit2sv +0.1164, sv2mit -0.2206); dstar_seg +0.1214 [+0.0715, +0.1715] (mit2sv +0.1923, sv2mit +0.0506); dstar_lab +0.2095 [+0.1616, +0.2650] (mit2sv +0.3284, sv2mit +0.0906); cperf_seg +0.4598 [+0.3225, +0.5980] (mit2sv +0.3346, sv2mit +0.5850); U1 +0.0000 [+0.0000, +0.0000] (mit2sv +0.0000, sv2mit +0.0000); K1 +0.0000 [+0.0000, +0.0000] (mit2sv +0.0000, sv2mit +0.0000); K2 -0.0208 [-0.0933, +0.0561] (mit2sv +0.0000, sv2mit -0.0417); textbook_minus_findings +0.0208 [-0.0631, +0.0945] (mit2sv +0.0000, sv2mit +0.0417); matched_train_gain +0.3384 [+0.1831, +0.4875] (mit2sv +0.1423, sv2mit +0.5344); safe_minus_sq +0.3384 [+0.1950, +0.4746] (mit2sv +0.1423, sv2mit +0.5344); safe_minus_matched +0.0000 [+0.0000, +0.0000] (mit2sv +0.0000, sv2mit +0.0000); KL +0.2626 [+0.1183, +0.4343] (mit2sv +0.0856, sv2mit +0.4395); KH +0.5259 [+0.3420, +0.7112] (mit2sv +0.2646, sv2mit +0.7873).
Keep 50 decisions: mit2sv|matched detection 0.00 right (annotation) 0.00 right (correction) 1.00; mit2sv|textbook detection 0.00 right (annotation) 0.00 right (correction) 1.00; sv2mit|matched detection 0.00 right (annotation) 0.00 right (correction) 1.00; sv2mit|textbook detection 1.00 right (annotation) 1.00 right (correction) 0.00.
Keep 30 readings: acc_weak +0.6063 [+0.5104, +0.6923] (mit2sv +0.4725, sv2mit +0.7400); gain_seg +0.0999 [+0.0368, +0.1608] (mit2sv +0.2037, sv2mit -0.0039); gain_lab -0.0223 [-0.0910, +0.0424] (mit2sv +0.0364, sv2mit -0.0811); credit_seg -0.0185 [-0.1103, +0.0666] (mit2sv +0.0790, sv2mit -0.1161); credit_lab -0.0434 [-0.1214, +0.0214] (mit2sv +0.0849, sv2mit -0.1717); dstar_seg +0.1613 [+0.0901, +0.2252] (mit2sv +0.2231, sv2mit +0.0994); dstar_lab +0.1543 [+0.1129, +0.1932] (mit2sv +0.2469, sv2mit +0.0617); cperf_seg +0.5130 [+0.3872, +0.6349] (mit2sv +0.3704, sv2mit +0.6556); U1 +0.0189 [-0.0028, +0.0542] (mit2sv +0.0000, sv2mit +0.0378); K1 +0.0214 [-0.0250, +0.0806] (mit2sv +0.0000, sv2mit +0.0428); K2 -0.0470 [-0.1242, +0.0000] (mit2sv -0.0596, sv2mit -0.0344); textbook_minus_findings +0.0684 [-0.0046, +0.1494] (mit2sv +0.0596, sv2mit +0.0772); matched_train_gain +0.3517 [+0.2135, +0.4931] (mit2sv +0.1472, sv2mit +0.5561); safe_minus_sq +0.3517 [+0.2097, +0.4907] (mit2sv +0.1472, sv2mit +0.5561); safe_minus_matched +0.0000 [+0.0000, +0.0000] (mit2sv +0.0000, sv2mit +0.0000); KL +0.3563 [+0.1606, +0.6000] (mit2sv +0.1362, sv2mit +0.5765); KH +0.8476 [+0.6434, +1.0927] (mit2sv +0.3770, sv2mit +1.3182).
Keep 30 decisions: mit2sv|matched detection 0.00 right (annotation) 0.00 right (correction) 1.00; mit2sv|textbook detection 0.33 right (annotation) 0.33 right (correction) 0.67; sv2mit|matched detection 0.67 right (annotation) 0.67 right (correction) 1.00; sv2mit|textbook detection 1.00 right (annotation) 1.00 right (correction) 0.67.
Keep 20 readings: acc_weak +0.5681 [+0.4640, +0.6683] (mit2sv +0.4556, sv2mit +0.6806); gain_seg +0.1381 [+0.0770, +0.2040] (mit2sv +0.2207, sv2mit +0.0556); gain_lab -0.0030 [-0.0590, +0.0514] (mit2sv +0.0185, sv2mit -0.0244); credit_seg +0.0194 [-0.0611, +0.0996] (mit2sv +0.1015, sv2mit -0.0628); credit_lab -0.0246 [-0.0882, +0.0332] (mit2sv +0.0630, sv2mit -0.1122); dstar_seg +0.1995 [+0.1231, +0.2722] (mit2sv +0.2401, sv2mit +0.1589); dstar_lab +0.1365 [+0.0934, +0.1774] (mit2sv +0.1948, sv2mit +0.0783); cperf_seg +0.5405 [+0.4349, +0.6431] (mit2sv +0.3877, sv2mit +0.6933); U1 +0.0630 [-0.0075, +0.1277] (mit2sv +0.0454, sv2mit +0.0806); K1 +0.1411 [+0.0712, +0.2160] (mit2sv +0.2022, sv2mit +0.0800); K2 +0.0000 [+0.0000, +0.0000] (mit2sv +0.0000, sv2mit +0.0000); textbook_minus_findings +0.1411 [+0.0694, +0.2172] (mit2sv +0.2022, sv2mit +0.0800); matched_train_gain +0.3410 [+0.2016, +0.4745] (mit2sv +0.1475, sv2mit +0.5344); safe_minus_sq +0.3410 [+0.2008, +0.4704] (mit2sv +0.1475, sv2mit +0.5344); safe_minus_matched +0.0000 [+0.0000, +0.0000] (mit2sv +0.0000, sv2mit +0.0000); KL +0.3003 [+0.1433, +0.4402] (mit2sv +0.2366, sv2mit +0.3639); KH +1.1478 [+0.8265, +1.5635] (mit2sv +0.5078, sv2mit +1.7877).
Keep 20 decisions: mit2sv|matched detection 1.00 right (annotation) 1.00 right (correction) 1.00; mit2sv|textbook detection 1.00 right (annotation) 1.00 right (correction) 1.00; sv2mit|matched detection 1.00 right (annotation) 1.00 right (correction) 1.00; sv2mit|textbook detection 1.00 right (annotation) 1.00 right (correction) 1.00.
Keep 10 readings: acc_weak +0.5039 [+0.3868, +0.6147] (mit2sv +0.3827, sv2mit +0.6250); gain_seg +0.2023 [+0.1144, +0.2945] (mit2sv +0.2935, sv2mit +0.1111); gain_lab +0.0226 [-0.0355, +0.0827] (mit2sv +0.0525, sv2mit -0.0072); credit_seg +0.1687 [+0.0483, +0.2812] (mit2sv +0.1796, sv2mit +0.1578); credit_lab +0.0610 [+0.0094, +0.1188] (mit2sv +0.0620, sv2mit +0.0600); dstar_seg +0.2637 [+0.1667, +0.3742] (mit2sv +0.3130, sv2mit +0.2144); dstar_lab +0.1041 [+0.0506, +0.1661] (mit2sv +0.1426, sv2mit +0.0656); cperf_seg +0.4873 [+0.3989, +0.5662] (mit2sv +0.3602, sv2mit +0.6144); U1 +0.1596 [+0.0668, +0.2483] (mit2sv +0.1704, sv2mit +0.1489); K1 +0.1797 [+0.1024, +0.2662] (mit2sv +0.2410, sv2mit +0.1183); K2 +0.0000 [+0.0000, +0.0000] (mit2sv +0.0000, sv2mit +0.0000); textbook_minus_findings +0.1797 [+0.1018, +0.2645] (mit2sv +0.2410, sv2mit +0.1183); matched_train_gain +0.2236 [+0.1262, +0.3231] (mit2sv +0.0472, sv2mit +0.4000); safe_minus_sq +0.2238 [+0.1218, +0.3236] (mit2sv +0.0475, sv2mit +0.4000); safe_minus_matched +0.0002 [-0.0068, +0.0077] (mit2sv +0.0003, sv2mit +0.0000); KL +0.2532 [+0.0979, +0.3854] (mit2sv +0.2406, sv2mit +0.2658); KH +1.5902 [+1.0133, +2.2869] (mit2sv +0.9824, sv2mit +2.1980).
Keep 10 decisions: mit2sv|matched detection 1.00 right (annotation) 1.00 right (correction) 1.00; mit2sv|textbook detection 1.00 right (annotation) 1.00 right (correction) 1.00; sv2mit|matched detection 1.00 right (annotation) 1.00 right (correction) 1.00; sv2mit|textbook detection 1.00 right (annotation) 1.00 right (correction) 1.00.
Keep rates [50, 30, 20, 10]; detection better for annotation at [50, 30, 20, 10]; for both annotation and correction at [20, 10]; the rule written before the rehearsal selects 50; primary 20.

## Honest outcome statements, written in advance
KL, KH pass: the lemma's bracket held for the detection step in the training loss. Not rejected (or not tested): reported
   with size; the paper's "every bound test passed" sentence is changed accordingly.
K1 pass: when detection was the bottleneck (in both senses), the matched credit named it and choosing by it beat always
   re-annotating findings; the rule is not a constant. Not rejected: the paper says that even with a constructed detection
   bottleneck the matched credit was not shown to beat always re-annotating findings. In either case the paper reports that
   at milder degradation (50, 30) the matched credit named findings although detection paid more for annotation.
S1 pass: keeping the better consumer on development patients was not worse than the status quo. Not rejected: said.
U1 pass: for use-time correction, the step the matched credit named beat always correcting findings. Not rejected: the
   paper says the matched credit was not shown to choose the step to correct better than always correcting findings.
Guard failure: reported as rejected on the pooled statistic without the pass wording, with the disagreeing direction named.
Incomplete run: nothing is scored and the paper says so.

## Disclosures
1. Part 17 was designed on 2026-10-16 after every earlier part had been read, specifically because the matched credit had
   never been tested in a state where findings was not the step worth annotating; the weakening is constructed, so a pass
   shows the rule can name the bottleneck, not that such bottlenecks are common.
4. The primary keep rate was changed after the rehearsal (see above); the use-time correction test (U1) and the safe
   training test (S1) were added after the rehearsal, and the comparison with the textbook rule (K2) became a reading
   because the two rules agreed at the primary rate in the rehearsal. S1 was motivated by a post-hoc reading on the saved
   runs of Parts 12, 13 and 15 (keeping the better consumer on development patients was, per direction, never worse than
   the status quo by more than 0.004 on average).
2. The outcome patients are Part 15's; Part 15 read them for the transferred state, not the weak state.
3. The keep rates tried and the rule above were written before the rehearsal output was read; the test order was set from it.

## Analysis plan
p17_run.bat runs run_ecg17.py cf for mit2sv and sv2mit with seeds 42, 123, 456, 789, 1234; refused unless frozen (code
hash, constants sha256, artifact fingerprint), PV3_TEST=1, the frozen seeds, no SCORED marker and no STARTED marker (crash
fix only under PV3_CRASHFIX=1). Then score_part17.py once (one-read marker with sha256 manifest; refuses if any file is
missing, wrongly stamped, run with another keep rate or has wrong keys), then make_part17_tables.py.
Part-17 hash: 9a85ef6415ca
Constants sha256: 8bdd7c23a87470908a4e2efaf1aad52e3eed4a9563d5ea0000ff84617c97dd87
Artifact fingerprint: 704672533b36

## Log
2026-10-16 (local session): code written; rehearsal launched 08:10 on validation patients (keep rates 50, 30, 20, 10);
   read about 08:20; design completed as above (primary rate, U1, S1, K2 as a reading) before the freeze.
2026-10-16 08:22 -0400 (local session): Part 17 FROZEN; p17_run.bat launched after this commit.
2026-10-16 08:22 -0400 (local session): p17_run.bat launched on the GPU box (gate passed there: hash 9a85ef6415ca, constants 8bdd7c23a874, artifacts 704672533b36). One launch, no crash fix. Finished 09:12 (ECG17_DONE CF for mit2sv and sv2mit; 50 out and 50 dev files).
2026-10-16 ~09:15 -0400 (local session): score_part17.py run ONCE (p17_score.sh; gate passed; SCORED.marker with sha256 manifest written and copied to the GPU box). Results in test order at the primary rate (20%): KL +0.237 [+0.105, +0.334] pass; KH +0.826 [+0.535, +1.160] pass; K1 +0.151 [+0.090, +0.220] pass (mit2sv +0.231, sv2mit +0.072); S1 +0.145 [+0.068, +0.221] pass (mit2sv -0.001, sv2mit +0.292; non-inferiority margin 0.02); U1 -0.062 [-0.130, +0.008], p 0.96, not rejected (miss): on the outcome patients perfect correction of findings was worth more than of detection at 20% (D* +0.247 against +0.187) although the development patients ranked them the other way. Pre-declared readings: the textbook rule's choice minus findings was +0.074, +0.115, +0.166, +0.200 at 50, 30, 20, 10% against the matched rule's +0.000, +0.054, +0.151, +0.190 (K2 = matched minus textbook = -0.015 at 20%): for annotation the textbook rule followed the moved bottleneck at least as well as the matched credit. At 50% the matched credit named findings in every run while re-annotating detection realized +0.115 and findings +0.003 (learnability gap). Part 17 scorecard 4/5; all parts 57/88.
2026-10-16 ~23:45 -0400 (local session): DEVELOPMENT EXPLORATION, not a part, no test, validation rows only (explore_agreement_ecg.py, explore_agreement_lung.py): could split-half agreement between two copies of the findings step, trained on disjoint halves of the source patients, estimate the step's reliability on the new population and so correct the textbook credit without annotation (Spearman's correction)? It did not. ECG: from SVDB to MIT-BIH the copies agreed on supraventricular presence (split-half r 0.47-0.72) far more than either matched the annotation (0.26-0.38): a shared source blind spot. Lungs: agreement did not separate adults-to-children (false ceiling; CAS r 0.67-0.69, DAS 0.06-0.37) from children-to-adults (no false ceiling; CAS 0.41-0.50, DAS 0.28-0.32), and neither did the presence features' correlation with the annotation. A device split of HF_Lung failed to run (the loaded patient ids carry no device prefix; that arm trained on no patients and is discarded). Nothing was designed from this exploration.
2026-10-17 (local session): POST HOC readings from saved outcome files (posthoc/posthoc_geomean_curve.py; no new model). (a) The proposition's geometric-mean prediction D* = sqrt(C_own * C_perf), in log-loss for the findings step at the transferred state (detection step for Part 17): D*/sqrt ratio 0.93 and 0.93 in Part 15 (mit2sv, sv2mit); 1.23, 1.05, 1.33, 1.80 in Part 13 (hf2icbhi LR, trees; spr2icbhi LR, trees); 0.96, 0.92, 0.99, 0.88 in Part 17 mit2sv at keep 50, 30, 20, 10; undefined at Part 17 sv2mit keep 50 and 30 (textbook credit negative in log-loss, -0.070 and -0.094: substituting annotated beats into the matched consumer raised its log-loss), 1.45 and 1.09 at keep 20 and 10. The two ratio estimates of reliability (C_own/D* and D*/C_perf) agree within 0.07 in the ECG settings and diverge on ICBHI. (b) Part 12 annotation learning curve of the findings step (realized gain at target fractions 1/16, 1/8, 1/4, 1/2, 1): hf2spr +0.002, +0.000, +0.017, +0.041, +0.045 against D* +0.106; spr2hf +0.059, +0.076, +0.081, +0.102, +0.107 against D* +0.195: realized gains plateau at roughly half of D* (learnability gap). Neither reading is a test; both go to the supplement at most.

# Part 18 (FROZEN 2026-10-17 15:44 -0400): Matching one link up. When the matched credit of a step is large but re-annotating the step buys nothing, is the shortfall a training mismatch at the next link, removed by training that link on what its upstream actually produces?

## Why this part
Part 17 weakened the ECG beat detector and found, at every keep rate, a large matched credit for the findings step (perfect
beat labels on the detected beats: +0.378, +0.306, +0.247, +0.182 at 50, 30, 20, 10% of beats kept) while re-annotating
the step by real retraining realized +0.003, -0.005, -0.020, -0.014. The paper explains this as a learnability gap: the
retrained classifier (L_1, trained on annotated beats) reads RR-interval features from the weak detector's sparse beats,
which it never saw in training. That explanation is the paper's own thesis one link up: the classifier is a consumer of
the detector, and it was trained on annotated input. Part 18 tests it. If a classifier trained on the beats the weak
detector actually finds (L_m) realizes a substantial part of the matched credit that L_1 could not, the learnability gap
was a mismatch, and consumer matching applies to every link. If it does not, the gap is a real limit of annotation and the
paper's sentence stands. Both outcomes are reported.

## Design (run_ecg18.py; Part 15's data, splits, seeds and folds; Part 17's weak detectors)
Directions mit2sv and sv2mit; seeds 42, 123, 456, 789, 1234; five target outer groups (Part 15's patients). Source
detector and classifier trained on all source windows (Part 15's seeds). Weak detector: the source detector's beats kept
iff md5('part17weak_<row>_<sample>') mod 100 < KEEP, KEEP in {20, 50} (Part 17's primary state, and the state at which
the matched credit named findings). Classifier arms at each weak state, each cross-fitted on FIT_g by Part 15's folds and
finalised on all of FIT_g:
  src  the source classifier;
  1    trained on the annotated beats of FIT_g (seeds identical to Part 15's fraction-1 classifier: Part 17's L_1);
  m    trained on the weak detector's kept beats on FIT_g, each beat given the AAMI class of the annotated beat within
       150 ms, else normal (the same matching rule as the findings substitution); RR features from the kept beats;
  1nr  as 1 with the five RR features replaced by zeros in training and reading (control: does matching the link do more
       than removing the corrupted features?).
Every (weak state, arm) pair gets its own consumer f0 (logistic regression on the pair's cross-fitted presence on FIT_g;
Part 17's protocol). The matched credit of findings at each weak state as Part 17 (consumer refit on annotated classes of
the kept beats, read on the kept beats). Saved per DEV and OUT row: window prediction and class probabilities per (weak
state, arm); the refit's prediction and probabilities; beat-level accuracy of each arm on the kept beats.

## Hypotheses (fixed sequence at one-sided 0.025 in the order M3, M2, M1, M4: each is tested only if the previous one rejected)
Statistic (Part 15's): per (direction, seed, group) file, the mean over outcome windows of the per-window contrast; T =
equal-weight mean of file means within a direction, then over the two directions. 95% intervals and one-sided p from
10,000 crossed bootstrap replicates (seeds and patients resampled independently within each direction). A margin m means
the contrast is (difference - m): superiority by m. Guard: every direction's point estimate above 0; a test passes only if
it is rejected AND its guard holds. Margins 0.02 (accuracy) and 0.02 nats (log-loss) were set from the
rehearsal before the freeze.
M1 (keep 20, accuracy): acc(m) - acc(1) - 0.02 > 0.
M2 (keep 20, log-loss): nll(1) - nll(m) - 0.02 > 0 nats.
M4 (keep 20, accuracy): acc(m) - acc(1nr) > 0.
M3 (keep 50, accuracy): acc(m) - acc(1) - 0.02 > 0.
Readings (no threshold), at both keep rates: accuracy and log-loss of every arm; the matched credit of findings D*;
the realized gain of each arm over src and its share of D*; beat-level accuracy of each arm on the kept beats; 1nr minus 1.

## Rehearsal results (VALIDATION rows: {'mit2sv': 1080, 'sv2mit': 600} windows per direction; seeds {'mit2sv': [42, 123, 456], 'sv2mit': [42, 123, 456]}; seeds and patients resampled, crossed; every rehearsal file was produced by run_ecg18.py and its imports exactly as hashed below; the scorer's margins, test order and this text were completed after reading it)
M3 (keep 50, margin 0.02): +0.0992 [+0.0161, +0.1906], one-sided p 0.0105 (mit2sv +0.1001, sv2mit +0.0983)
M2 (keep 20, margin 0.02): +0.1297 [+0.0585, +0.1984], one-sided p 0.0002 (mit2sv +0.1860, sv2mit +0.0735)
M1 (keep 20, margin 0.02): +0.0541 [-0.0157, +0.1070], one-sided p 0.0512 (mit2sv +0.0627, sv2mit +0.0456)
M4 (keep 20, margin 0.00): -0.0135 [-0.0737, +0.0242], one-sided p 0.6746 (mit2sv -0.0114, sv2mit -0.0156)
Keep 20 readings: acc_src +0.5681 [+0.4628, +0.6661] (mit2sv +0.4556, sv2mit +0.6806); acc_1 +0.5651 [+0.4619, +0.6619] (mit2sv +0.4741, sv2mit +0.6561); acc_m +0.6392 [+0.5442, +0.7337] (mit2sv +0.5568, sv2mit +0.7217); acc_1nr +0.6527 [+0.5614, +0.7424] (mit2sv +0.5682, sv2mit +0.7372); ll_src +1.1429 [+0.9858, +1.3434] (mit2sv +1.3173, sv2mit +0.9685); ll_1 +1.1746 [+1.0104, +1.3657] (mit2sv +1.3166, sv2mit +1.0327); ll_m +1.0249 [+0.8469, +1.2296] (mit2sv +1.1106, sv2mit +0.9392); ll_1nr +1.0312 [+0.8355, +1.2411] (mit2sv +1.1117, sv2mit +0.9506); dstar +0.1365 [+0.0936, +0.1800] (mit2sv +0.1948, sv2mit +0.0783); gain_1 -0.0030 [-0.0588, +0.0525] (mit2sv +0.0185, sv2mit -0.0244); gain_m +0.0712 [+0.0038, +0.1249] (mit2sv +0.1012, sv2mit +0.0411); gain_1nr +0.0847 [+0.0465, +0.1241] (mit2sv +0.1127, sv2mit +0.0567); m_minus_1 +0.0741 [+0.0080, +0.1290] (mit2sv +0.0827, sv2mit +0.0656); m_minus_1nr -0.0135 [-0.0806, +0.0243] (mit2sv -0.0114, sv2mit -0.0156); ll_1_minus_m +0.1497 [+0.0802, +0.2212] (mit2sv +0.2060, sv2mit +0.0935); nr_minus_1 +0.0876 [+0.0420, +0.1421] (mit2sv +0.0941, sv2mit +0.0811).
Keep 50 readings: acc_src +0.6461 [+0.5555, +0.7261] (mit2sv +0.5034, sv2mit +0.7889); acc_1 +0.5983 [+0.4905, +0.6980] (mit2sv +0.5022, sv2mit +0.6944); acc_m +0.7175 [+0.6293, +0.7961] (mit2sv +0.6222, sv2mit +0.8128); acc_1nr +0.7187 [+0.6317, +0.7993] (mit2sv +0.6380, sv2mit +0.7994); ll_src +1.0188 [+0.8710, +1.1874] (mit2sv +1.2552, sv2mit +0.7824); ll_1 +1.0395 [+0.9012, +1.1946] (mit2sv +1.1677, sv2mit +0.9113); ll_m +0.8847 [+0.7081, +1.0774] (mit2sv +0.9562, sv2mit +0.8132); ll_1nr +0.8806 [+0.7055, +1.0745] (mit2sv +0.9563, sv2mit +0.8049); dstar +0.2095 [+0.1600, +0.2659] (mit2sv +0.3284, sv2mit +0.0906); gain_1 -0.0478 [-0.1377, +0.0290] (mit2sv -0.0012, sv2mit -0.0944); gain_m +0.0714 [+0.0169, +0.1199] (mit2sv +0.1188, sv2mit +0.0239); gain_1nr +0.0726 [+0.0313, +0.1166] (mit2sv +0.1346, sv2mit +0.0106); m_minus_1 +0.1192 [+0.0376, +0.2201] (mit2sv +0.1201, sv2mit +0.1183); m_minus_1nr -0.0012 [-0.0441, +0.0393] (mit2sv -0.0157, sv2mit +0.0133); ll_1_minus_m +0.1548 [+0.0517, +0.2610] (mit2sv +0.2115, sv2mit +0.0981); nr_minus_1 +0.1204 [+0.0432, +0.2092] (mit2sv +0.1358, sv2mit +0.1050).

## Honest outcome statements, written in advance
M1 pass: a classifier trained on the beats the weak detector finds realized what one trained on annotated beats could
   not; the learnability gap of Part 17 was a mismatch one link up. Not rejected: the paper says the classifier could not
   learn around the missing beats and the learnability gap is a real limit; the Part 17 sentence stands.
M2 pass: the same in the training loss. Not rejected (or not tested): reported with size.
M4 pass: matching the link did more than dropping the corrupted features. Not rejected (or not tested): the paper says
   the gain is explained by removing the RR features, and words it as feature robustness, not as matching.
M3 pass: at the state where the matched credit named findings (50%), matching the link realized the credit that Part 17
   could not; the matched credit's choice there was right once the link was matched. Not rejected (or not tested): said.
Guard failure: reported as rejected on the pooled statistic without the pass wording, with the disagreeing direction named.
Incomplete run: nothing is scored and the paper says so.

## Disclosures
1. Part 18 was designed on 2026-10-17 after every earlier part had been read, specifically to test the paper's stated
   explanation of Part 17's anomaly; the weakening is constructed (Part 17's), so a pass shows that matching the link
   removes a constructed mismatch, not how common such mismatches are.
2. The outcome patients are Part 15's and Part 17's; they were read before for other quantities, never for these arms.
3. The margins and the test order were set from the rehearsal (validation patients) before the freeze: the order puts the
   strongest rehearsal effects first (M3, M2, M1, M4), as in Parts 12 to 17. In the rehearsal the control arm (1nr) did
   about as well as the matched arm (m), so M4 is expected to fail; it is kept as a pre-registered test and reported.
4. The idea came out of a structured search on 2026-10-17 (docs/IDEA_BRIEF_2026-10-17.md): eight other candidates were
   refuted before any run; none was run.

## Analysis plan
p18_run.bat runs run_ecg18.py cf for mit2sv and sv2mit with seeds 42, 123, 456, 789, 1234; refused unless frozen (code
hash, constants sha256, artifact fingerprint), PV3_TEST=1, the frozen seeds and keep rates, no SCORED marker and no STARTED
marker (crash fix only under PV3_CRASHFIX=1). Then score_part18.py once (one-read marker with sha256 manifest; refuses if
any file is missing, wrongly stamped, run with other keep rates or arms, or has wrong keys), then make_part18_tables.py.
Part-18 hash: f616687b68a1
Constants sha256: 8efc23b11790468a5125813c4c695c704cb34865176288c65b4f416161aa51e6
Artifact fingerprint: 704672533b36

## Log
2026-10-17 (local session): runner, gate and scorer written; rehearsal launched 15:28 on validation patients (seeds 42, 123, 456);
   read 15:43; order and margins set; frozen below.
2026-10-17 15:44 -0400 (local session): Part 18 FROZEN; p18_run.bat launched after this commit.
2026-10-17 15:44 -0400 (local session): p18_run.bat launched on the GPU box (gate passed there: hash f616687b68a1, constants 8efc23b11790, artifacts 704672533b36). One launch, no crash fix. Finished 17:12 (ECG18_DONE CF for mit2sv and sv2mit; 50 out and 50 dev files).
2026-10-17 ~17:15 -0400 (local session): score_part18.py run ONCE (p18_score.sh; gate passed; SCORED.marker with sha256 manifest written and copied to the GPU box). Results in the frozen order: M3 (keep 50, acc, margin 0.02) +0.091 [+0.042, +0.143], p 0.0001, rejected but the GUARD FAILED (mit2sv +0.201, sv2mit -0.019); M2 (keep 20, log-loss, margin 0.02) +0.028 [-0.032, +0.081], p 0.17, not rejected, sequence stopped; M1 not tested (reading +0.082 [+0.035, +0.130], mit2sv +0.159, sv2mit +0.006, guard holds); M4 not tested (reading +0.012 [-0.015, +0.039]). Readings: from MIT-BIH to SVDB the matched classifier realized 0.164 of D* 0.328 at keep 20 and 0.236 of 0.507 at keep 50 where the annotated-beat classifier realized -0.015 and +0.014, and the RR-zeroed control 0.151 and 0.207; from SVDB to MIT-BIH every retrained arm was within 0.01 of the source classifier (gains 0.001, -0.007 for m). Part 18 scorecard 0/4; all parts 57/92. Honest statement applied: the paper keeps Part 17's sentence; the main text carries one pointer sentence (the explanation was tested and its sequence did not pass); the supplement carries the full account.

# Part 19 (FROZEN 2026-10-17 23:51 -0400): The proposition at known reliability. When a step's output is its annotation plus noise of known reliability lambda, do the credits the paper's machinery computes land where regression dilution says: textbook credit = lambda D*, annotation-trained credit = D* / lambda, geometric mean of the two = D*?

## Why this part
The paper's dilution result (supplement S1) explains the direction and the scaling of both biases of ceiling analysis
with one number, the reliability of the step's output, and is exact for least-squares consumers. The paper's consumers
are logistic regressions scored in log-loss, and the paper says the result "explains the direction and the scaling of
both biases, not their exact size". Part 19 measures the exact size. Reliability cannot be set in a real step, so the step
output is built: the real annotated presence features of five populations (the paper's X^(findings)) plus Gaussian noise
whose covariance is the signal's own, scaled so that every direction of feature space has reliability lambda; everything
else (labels, patients, sample sizes, the consumer class, the three credits, the crossed bootstrap) is the paper's. If
the ratios C_own / D* and D* / C_perf track lambda and their geometric mean recovers D*, the paper can say the dilution
result describes its consumers quantitatively and a practitioner can read a step's reliability off two credits; if they
do not, the paper reports where the real consumer departs from the linear picture and by how much. Both outcomes are
reported. The least-squares pair is run alongside as a positive control for the apparatus: for least-squares consumers
the identities hold in population for any signal distribution (second moments only; the proof in S1 uses nothing else),
so a miss there would indict the machinery, not the proposition.

## Design (run_p19.py; data by extract_part19_data.py through the frozen loaders; CPU, this machine)
Populations: ICBHI (Part 13's icbhi_rec rows and four-class record label; 920 rows, 126 patients), HF_Lung (train
folder, as Parts 12 and 16; 7,809 rows, 130 patients), SPRSound (2022 rows; 2,119 rows with a defined record label,
284 patients; 185 rows without one dropped), MIT-BIH Arrhythmia (Part 15's windows; 2,638 rows, 43 patients) and MIT-BIH
Supraventricular (4,680 rows, 78 patients). Z = the annotated presence features the paper's consumers read for the
findings step ([CAS, DAS, both] or [S, V, both]); y = the record label (four classes). In every population the record
label is, by its definition, a function of the annotated findings: it equals the presence rule in 100% of rows in
ICBHI, SPRSound, MIT-BIH and SVDB and in 94.5% in HF_Lung (events the loader drops at the window edge or the cycle cap).
The clean consumer is therefore near-perfect and the credits measure what noise alone costs; this is stated in the paper.
Splits per population: VALIDATION patients = md5('part19val_<patient>') mod 100 < 20 (rehearsal only); the rest in five
outer groups by md5('part19outer_<patient>') mod 5; FIT_g = non-VALIDATION patients outside group g; outcome rows OUT_g;
DEV = the VALIDATION rows (saved with every outcome file, used by no test).
Levels lambda in {0.15, 0.30, 0.50, 0.70, 0.85}. Step output X = Z + e, e ~ N(0, ((1 - lambda) / lambda) Cov(Z)), Cov(Z)
over all rows of the population, one draw per (population, seed, level) fixed per row, so a window's output does not
depend on the group. The realized reliability on FIT_g (mean over features of Var(Z) / Var(X)) is saved as a reading.
Consumers on FIT_g: f_j on Z and f_0 on X, the paper's multinomial logistic regression (C = 1, as every part since
Part 6); and the least-squares consumers on one-hot labels with an intercept (the proposition's exact case). Scores per
outcome row: log-likelihood (clipped at 1e-6, as the paper's scorers), correctness, and the negative squared error summed
over the four classes, for the four (consumer, input) pairs. Seeds 42, 123, 456, 789, 1234 (the noise draws); the
consumers are deterministic. Nothing is trained on a GPU; the run takes minutes.

## Hypotheses (fixed sequence at one-sided 0.025 in the order V0, V1, V4, V2, V3: each is tested only if the previous one rejected)
Statistic: per (population, seed, group) file the mean score of each pair over outcome rows; equal-weight mean over the
25 files of a population; credits C_own = A(f0, Z) - A(f0, X), C_perf = A(fj, Z) - A(fj, X), D* = A(fj, Z) - A(f0, X);
ratios r_own = C_own / D* and r_perf = D* / C_perf; geometric-mean ratio sqrt(C_own C_perf) / D*. Calibration errors are
means over the five levels weighted by D* at each level (weights D*_k / sum D*; a negative D* gets weight 0): under the
proposition every error is 0 whatever the weights, and the weights keep a level whose credits are near zero (a ratio of
two small numbers) from dominating. Every contrast is a function of these per-population quantities, averaged with equal
weight over the five populations. 95% intervals and one-sided p from 10,000 crossed bootstrap replicates (seeds and
patients resampled independently within each population; every functional recomputed per replicate). Guard: every
population's point estimate above 0; a test passes only if it is rejected AND its guard holds. The tolerances and the
order were set from the rehearsal (validation patients) before the freeze and are disclosed below.
V0 (least-squares positive control): 0.10 - weighted mean of (|r_own - lambda| + |r_perf - lambda|) / 2 > 0,
   least-squares consumers and score.
V1 (dose response, the paper's consumer, log-loss): the least-squares slope of r_own on lambda across the five levels
   minus 0.5 > 0, that is, at least half the proposition's slope of 1.
V2 (lower bound calibrated): 0.10 - weighted mean of |r_own - lambda| > 0 (log-loss).
V3 (upper bound calibrated): 0.10 - weighted mean of |r_perf - lambda| > 0 (log-loss).
V4 (geometric mean recovers D*): log(1 + 0.25) - weighted mean of |log(sqrt(C_own C_perf) / D*)| > 0 (log-loss): the
   geometric mean of the two textbook-style credits is within a factor (1 + 0.25) of the value of perfect annotation.
Readings (no threshold): r_own, r_perf, the geometric-mean ratio and the three credits at every level in log-loss,
least-squares score and accuracy; D* at each level relative to its value at lambda = 0.15 (the proposition: proportional
to 1 - lambda); slopes and intercepts of r_own and r_perf on lambda; the realized reliability; the coefficient-norm ratio
of f_0 to f_j (the proposition: lambda); the share of (population, level) cells with a ratio above 1 (an ordering
violation, possible only by estimation error).

## Rehearsal results (VALIDATION rows per population: {'icbhi': 122, 'hflung': 2081, 'sprsound': 427, 'mitdb': 420, 'svdb': 960}; VALIDATION patients: {'icbhi': 20, 'hflung': 35, 'sprsound': 47, 'mitdb': 7, 'svdb': 16}; seeds {'icbhi': [42, 123, 456], 'hflung': [42, 123, 456], 'sprsound': [42, 123, 456], 'mitdb': [42, 123, 456], 'svdb': [42, 123, 456]}; seeds and patients resampled, crossed, 4,000 replicates; every rehearsal file was produced by run_p19.py exactly as hashed below; the tolerances, the test order and this text were completed after reading it)
V0 (tolerance 0.10): +0.0670 [+0.0490, +0.0787], one-sided p 0.0002 (icbhi +0.0795, hflung +0.0763, sprsound +0.0257, mitdb +0.0700, svdb +0.0837)
V1 (tolerance 0.50): +0.8496 [+0.7876, +0.9882], one-sided p 0.0002 (icbhi +0.9007, hflung +0.5720, sprsound +0.9621, mitdb +0.7904, svdb +1.0227)
V4 (tolerance 0.25): +0.1108 [+0.0594, +0.1233], one-sided p 0.0002 (icbhi +0.1060, hflung +0.0910, sprsound +0.1121, mitdb +0.1619, svdb +0.0830)
V2 (tolerance 0.10): -0.0635 [-0.0804, -0.0464], one-sided p 1.0000 (icbhi -0.0675, hflung -0.0409, sprsound -0.0923, mitdb -0.0629, svdb -0.0538)
V3 (tolerance 0.10): -0.0445 [-0.0722, -0.0221], one-sided p 1.0000 (icbhi -0.0749, hflung +0.0127, sprsound -0.1048, mitdb -0.0026, svdb -0.0530)
Log-loss (the paper consumer), r_own by level: lambda 0.15: +0.228 [+0.207, +0.250] (icbhi +0.2263, hflung +0.2113, sprsound +0.2620, mitdb +0.2528, svdb +0.1867); lambda 0.30: +0.474 [+0.439, +0.503] (icbhi +0.4701, hflung +0.4373, sprsound +0.5317, mitdb +0.4597, svdb +0.4722); lambda 0.50: +0.820 [+0.797, +0.838] (icbhi +0.8356, hflung +0.8024, sprsound +0.8486, mitdb +0.7542, svdb +0.8579); lambda 0.70: +1.021 [+0.996, +1.045] (icbhi +1.0263, hflung +0.9580, sprsound +1.0956, mitdb +0.9933, svdb +1.0307); lambda 0.85: +1.169 [+1.124, +1.278] (icbhi +1.2091, hflung +0.9092, sprsound +1.2974, mitdb +1.1461, svdb +1.2814).
Log-loss (the paper consumer), r_perf by level: lambda 0.15: +0.291 [+0.269, +0.315] (icbhi +0.3219, hflung +0.2469, sprsound +0.3583, mitdb +0.2378, svdb +0.2916); lambda 0.30: +0.450 [+0.411, +0.497] (icbhi +0.4930, hflung +0.3710, sprsound +0.5314, mitdb +0.3961, svdb +0.4598); lambda 0.50: +0.625 [+0.586, +0.674] (icbhi +0.6742, hflung +0.4785, sprsound +0.6516, mitdb +0.6520, svdb +0.6679); lambda 0.70: +0.653 [+0.610, +0.706] (icbhi +0.7717, hflung +0.5112, sprsound +0.6131, mitdb +0.7762, svdb +0.5915); lambda 0.85: +0.559 [+0.504, +0.593] (icbhi +0.5833, hflung +0.5516, sprsound +0.5909, mitdb +0.6804, svdb +0.3871).
Log-loss (the paper consumer), gm by level: lambda 0.15: +0.890 [+0.830, +0.959] (icbhi +0.8383, hflung +0.9252, sprsound +0.8551, mitdb +1.0310, svdb +0.8001); lambda 0.30: +1.031 [+0.960, +1.100] (icbhi +0.9765, hflung +1.0857, sprsound +1.0002, mitdb +1.0773, svdb +1.0133); lambda 0.50: +1.152 [+1.099, +1.203] (icbhi +1.1133, hflung +1.2949, sprsound +1.1412, mitdb +1.0755, svdb +1.1334); lambda 0.70: +1.262 [+1.204, +1.320] (icbhi +1.1532, hflung +1.3690, sprsound +1.3368, mitdb +1.1313, svdb +1.3200); lambda 0.85: +1.465 [+1.397, +1.627] (icbhi +1.4397, hflung +1.2839, sprsound +1.4818, mitdb +1.2978, svdb +1.8195).
Log-loss (the paper consumer), dstar by level: lambda 0.15: +0.964 [+0.902, +1.025] (icbhi +1.1662, hflung +0.9683, sprsound +0.7818, mitdb +0.7578, svdb +1.1456); lambda 0.30: +0.680 [+0.635, +0.726] (icbhi +0.8232, hflung +0.6921, sprsound +0.4762, mitdb +0.5377, svdb +0.8730); lambda 0.50: +0.366 [+0.337, +0.395] (icbhi +0.4498, hflung +0.4062, sprsound +0.1929, mitdb +0.3179, svdb +0.4608); lambda 0.70: +0.114 [+0.100, +0.127] (icbhi +0.1386, hflung +0.1598, sprsound +0.0504, mitdb +0.1099, svdb +0.1105); lambda 0.85: +0.031 [+0.023, +0.038] (icbhi +0.0348, hflung +0.0590, sprsound +0.0146, mitdb +0.0289, svdb +0.0164).
Log-loss (the paper consumer), slopes, intercepts, errors: slope_own +1.3496 [+1.2876, +1.4882] (icbhi +1.4007, hflung +1.0720, sprsound +1.4621, mitdb +1.2904, svdb +1.5227); icpt_own +0.0674 [+0.0151, +0.0960] (icbhi +0.0531, hflung +0.1276, sprsound +0.0760, mitdb +0.0760, svdb +0.0044); slope_perf +0.4125 [+0.3337, +0.4645] (icbhi +0.4530, hflung +0.4145, sprsound +0.3007, mitdb +0.7106, svdb +0.1839); icpt_perf +0.3093 [+0.2734, +0.3573] (icbhi +0.3423, hflung +0.2246, sprsound +0.3987, mitdb +0.1932, svdb +0.3876); err_own +0.1635 [+0.1464, +0.1804] (icbhi +0.1675, hflung +0.1409, sprsound +0.1923, mitdb +0.1629, svdb +0.1538); err_perf +0.1445 [+0.1221, +0.1722] (icbhi +0.1749, hflung +0.0873, sprsound +0.2048, mitdb +0.1026, svdb +0.1530); err_gm +0.1123 [+0.0999, +0.1638] (icbhi +0.1171, hflung +0.1322, sprsound +0.1110, mitdb +0.0613, svdb +0.1401); viol +0.2800 [+0.2800, +0.4000] (icbhi +0.4000, hflung +0.0000, sprsound +0.4000, mitdb +0.2000, svdb +0.4000).
Least squares, r_own by level: lambda 0.15: +0.149 [+0.134, +0.167] (icbhi +0.1730, hflung +0.1483, sprsound +0.1136, mitdb +0.1817, svdb +0.1290); lambda 0.30: +0.272 [+0.245, +0.298] (icbhi +0.2883, hflung +0.2604, sprsound +0.2136, mitdb +0.3238, svdb +0.2723); lambda 0.50: +0.465 [+0.438, +0.495] (icbhi +0.4628, hflung +0.4623, sprsound +0.3840, mitdb +0.5401, svdb +0.4762); lambda 0.70: +0.673 [+0.647, +0.700] (icbhi +0.7029, hflung +0.6538, sprsound +0.5892, mitdb +0.7301, svdb +0.6868); lambda 0.85: +0.824 [+0.802, +0.846] (icbhi +0.8250, hflung +0.8066, sprsound +0.7644, mitdb +0.8848, svdb +0.8385).
Least squares, r_perf by level: lambda 0.15: +0.160 [+0.146, +0.173] (icbhi +0.1582, hflung +0.1598, sprsound +0.1972, mitdb +0.1285, svdb +0.1564); lambda 0.30: +0.314 [+0.289, +0.337] (icbhi +0.3169, hflung +0.3132, sprsound +0.3684, mitdb +0.2610, svdb +0.3103); lambda 0.50: +0.537 [+0.504, +0.569] (icbhi +0.5527, hflung +0.5312, sprsound +0.6115, mitdb +0.4645, svdb +0.5239); lambda 0.70: +0.719 [+0.686, +0.751] (icbhi +0.7064, hflung +0.7360, sprsound +0.7806, mitdb +0.6729, svdb +0.6977); lambda 0.85: +0.869 [+0.839, +0.902] (icbhi +0.8124, hflung +0.8956, sprsound +0.9326, mitdb +0.8443, svdb +0.8592).
Least squares, gm by level: lambda 0.15: +0.973 [+0.904, +1.059] (icbhi +1.0456, hflung +0.9634, sprsound +0.7591, mitdb +1.1892, svdb +0.9080); lambda 0.30: +0.936 [+0.872, +1.008] (icbhi +0.9538, hflung +0.9118, sprsound +0.7615, mitdb +1.1138, svdb +0.9369); lambda 0.50: +0.934 [+0.892, +0.987] (icbhi +0.9150, hflung +0.9329, sprsound +0.7924, mitdb +1.0782, svdb +0.9534); lambda 0.70: +0.968 [+0.935, +1.008] (icbhi +0.9975, hflung +0.9425, sprsound +0.8688, mitdb +1.0416, svdb +0.9921); lambda 0.85: +0.975 [+0.947, +1.002] (icbhi +1.0077, hflung +0.9490, sprsound +0.9053, mitdb +1.0237, svdb +0.9879).
Least squares, dstar by level: lambda 0.15: +0.565 [+0.528, +0.601] (icbhi +0.6688, hflung +0.5667, sprsound +0.4745, mitdb +0.4683, svdb +0.6466); lambda 0.30: +0.454 [+0.426, +0.480] (icbhi +0.5319, hflung +0.4516, sprsound +0.3783, mitdb +0.3759, svdb +0.5331); lambda 0.50: +0.326 [+0.309, +0.342] (icbhi +0.3649, hflung +0.3282, sprsound +0.2660, mitdb +0.2883, svdb +0.3805); lambda 0.70: +0.195 [+0.187, +0.204] (icbhi +0.2297, hflung +0.1933, sprsound +0.1469, mitdb +0.1779, svdb +0.2291); lambda 0.85: +0.098 [+0.094, +0.103] (icbhi +0.1157, hflung +0.0993, sprsound +0.0702, mitdb +0.0945, svdb +0.1122).
Least squares, slopes, intercepts, errors: slope_own +0.9733 [+0.9443, +1.0018] (icbhi +0.9573, hflung +0.9509, sprsound +0.9319, mitdb +1.0072, svdb +1.0192); icpt_own -0.0102 [-0.0286, +0.0099] (icbhi +0.0117, hflung -0.0092, sprsound -0.0530, mitdb +0.0284, svdb -0.0290); slope_perf +1.0124 [+0.9831, +1.0436] (icbhi +0.9442, hflung +1.0526, sprsound +1.0457, mitdb +1.0245, svdb +0.9952); icpt_perf +0.0134 [-0.0059, +0.0311] (icbhi +0.0372, hflung +0.0009, sprsound +0.0552, mitdb -0.0380, svdb +0.0119); err_own +0.0356 [+0.0237, +0.0528] (icbhi +0.0203, hflung +0.0271, sprsound +0.0772, mitdb +0.0313, svdb +0.0219); err_perf +0.0304 [+0.0178, +0.0514] (icbhi +0.0207, hflung +0.0203, sprsound +0.0715, mitdb +0.0287, svdb +0.0107); err_gm +0.1044 [+0.0600, +0.1612] (icbhi +0.0465, hflung +0.0624, sprsound +0.2421, mitdb +0.1088, svdb +0.0623); viol +0.0000 [+0.0000, +0.0400] (icbhi +0.0000, hflung +0.0000, sprsound +0.0000, mitdb +0.0000, svdb +0.0000).
Accuracy, r_own by level: lambda 0.15: +0.446 [+0.373, +0.524] (icbhi +0.5419, hflung -0.0467, sprsound -0.1567, mitdb +0.8921, svdb +1.0000); lambda 0.30: +0.941 [+0.825, +1.000] (icbhi +1.0000, hflung +1.0000, sprsound +0.7031, mitdb +1.0000, svdb +1.0000); lambda 0.50: +1.000 [+1.000, +1.000] (icbhi +1.0000, hflung +1.0000, sprsound +1.0000, mitdb +1.0000, svdb +1.0000); lambda 0.70: +1.000 [+1.000, +1.000] (icbhi +1.0000, hflung +1.0000, sprsound +1.0000, mitdb +1.0000, svdb +1.0000); lambda 0.85: +1.000 [+0.600, +1.000] (icbhi +1.0000, hflung +1.0000, sprsound +1.0000, mitdb +1.0000, svdb +1.0000).
Accuracy, r_perf by level: lambda 0.15: +0.891 [+0.824, +0.955] (icbhi +0.9854, hflung +0.9266, sprsound +0.8154, mitdb +0.7329, svdb +0.9960); lambda 0.30: +0.840 [+0.768, +0.912] (icbhi +0.8662, hflung +0.8075, sprsound +0.7926, mitdb +0.7853, svdb +0.9469); lambda 0.50: +0.776 [+0.701, +0.856] (icbhi +0.8571, hflung +0.6587, sprsound +0.7388, mitdb +0.7962, svdb +0.8270); lambda 0.70: +0.624 [+0.495, +1.113] (icbhi +0.5556, hflung +0.3910, sprsound +0.8846, mitdb +0.7460, svdb +0.5440); lambda 0.85: +0.483 [+0.192, +0.673] (icbhi +0.3333, hflung +0.1606, sprsound +1.0000, mitdb +0.6429, svdb +0.2800).
Accuracy, gm by level: lambda 0.15: +0.569 [+0.521, +0.680] (icbhi +0.7415, hflung +0.0000, sprsound +0.0000, mitdb +1.1033, svdb +1.0020); lambda 0.30: +1.057 [+0.940, +1.134] (icbhi +1.0745, hflung +1.1128, sprsound +0.9419, mitdb +1.1284, svdb +1.0276); lambda 0.50: +1.139 [+1.091, +1.206] (icbhi +1.0801, hflung +1.2321, sprsound +1.1634, mitdb +1.1207, svdb +1.0996); lambda 0.70: +1.304 [+1.167, +1.490] (icbhi +1.3416, hflung +1.5992, sprsound +1.0632, mitdb +1.1578, svdb +1.3558); lambda 0.85: +1.673 [+0.985, +2.014] (icbhi +1.7321, hflung +2.4950, sprsound +1.0000, mitdb +1.2472, svdb +1.8898).
Accuracy, dstar by level: lambda 0.15: +0.437 [+0.402, +0.472] (icbhi +0.5546, hflung +0.4728, sprsound +0.3138, mitdb +0.3310, svdb +0.5149); lambda 0.30: +0.286 [+0.260, +0.311] (icbhi +0.3361, hflung +0.3058, sprsound +0.1998, mitdb +0.2294, svdb +0.3594); lambda 0.50: +0.151 [+0.135, +0.166] (icbhi +0.1967, hflung +0.1732, sprsound +0.0773, mitdb +0.1333, svdb +0.1743); lambda 0.70: +0.036 [+0.029, +0.043] (icbhi +0.0410, hflung +0.0489, sprsound +0.0180, mitdb +0.0373, svdb +0.0365); lambda 0.85: +0.004 [+0.002, +0.007] (icbhi +0.0027, hflung +0.0064, sprsound +0.0031, mitdb +0.0071, svdb +0.0024).
Accuracy, slopes, intercepts, errors: slope_own +0.6330 [+0.1596, +0.7065] (icbhi +0.4934, hflung +1.1273, sprsound +1.4284, mitdb +0.1162, svdb +0.0000); icpt_own +0.5608 [+0.5057, +0.7306] (icbhi +0.6617, hflung +0.2270, sprsound -0.0049, mitdb +0.9203, svdb +1.0000); slope_perf -0.5718 [-0.8637, -0.2484] (icbhi -0.8934, hflung -1.0811, sprsound +0.2554, mitdb -0.1211, svdb -1.0190); icpt_perf +1.0088 [+0.8973, +1.1259] (icbhi +1.1662, hflung +1.1295, sprsound +0.7186, mitdb +0.8012, svdb +1.2283); err_own +0.5296 [+0.4857, +0.5679] (icbhi +0.4983, hflung +0.4064, sprsound +0.3616, mitdb +0.6572, svdb +0.7243); err_perf +0.5787 [+0.5227, +0.6437] (icbhi +0.6465, hflung +0.5654, sprsound +0.5384, mitdb +0.4700, svdb +0.6733); err_gm +2.8100 [+1.5127, +2.9329] (icbhi +0.1933, hflung +6.5839, sprsound +7.1244, mitdb +0.1117, svdb +0.0368); viol +0.0000 [+0.0000, +0.1600] (icbhi +0.0000, hflung +0.0000, sprsound +0.0000, mitdb +0.0000, svdb +0.0000).
icbhi: realized reliability by level 0.154 0.314 0.510 0.727 0.836; coefficient-norm ratio f0/fj (logistic) 0.21 0.49 0.86 1.11 1.09, (least squares) 0.15 0.29 0.49 0.70 0.84.
hflung: realized reliability by level 0.149 0.301 0.506 0.698 0.851; coefficient-norm ratio f0/fj (logistic) 0.16 0.34 0.64 0.92 1.04, (least squares) 0.15 0.30 0.50 0.70 0.85.
sprsound: realized reliability by level 0.141 0.278 0.475 0.685 0.835; coefficient-norm ratio f0/fj (logistic) 0.43 0.78 1.06 1.15 1.08, (least squares) 0.15 0.29 0.47 0.68 0.83.
mitdb: realized reliability by level 0.157 0.314 0.521 0.714 0.863; coefficient-norm ratio f0/fj (logistic) 0.33 0.66 0.96 1.14 1.13, (least squares) 0.15 0.31 0.51 0.71 0.86.
svdb: realized reliability by level 0.149 0.296 0.503 0.700 0.852; coefficient-norm ratio f0/fj (logistic) 0.15 0.36 0.78 1.24 1.20, (least squares) 0.15 0.29 0.50 0.70 0.85.

## Honest outcome statements, written in advance
V0 pass: the apparatus reproduces the proposition where it is exact. Not rejected: the machinery (finite samples, the
   crossed bootstrap, the covariance-matched noise) does not reproduce a known identity; nothing further in Part 19 is
   interpreted and the paper says so.
V1 pass: the textbook credit's share of the true value rises with reliability, as the dilution result says. Not rejected:
   the paper's dilution sentence loses its empirical support in the paper's own consumer and is stated for the
   least-squares case only.
V2 / V3 pass: the paper says the lower (upper) bound's bias is the step's unreliability to within the stated tolerance for
   its consumers. Not rejected (or not tested): the paper reports the measured curve and says the bias has the predicted
   direction but not the predicted size, naming the direction of the departure.
V4 pass: the geometric mean of the two textbook-style credits recovers the value of perfect annotation to within the
   stated factor; the paper offers it as an estimate of D* when a matched consumer cannot be trained. Not rejected (or
   not tested): the paper reports the measured ratio and does not offer the estimate.
Guard failure: reported as rejected on the pooled statistic without the pass wording, with the disagreeing population named.
Incomplete run: nothing is scored and the paper says so.

## Disclosures
1. Part 19 was designed on 2026-10-17 after Parts 1 to 18 were read, specifically to measure the size of the effect the
   dilution result predicts. The step output is constructed, so a pass shows that the result holds for the paper's
   consumer class on real annotation and label distributions, not that real step errors are additive Gaussian noise.
2. Reliability is set by construction; the paper's real steps have unknown reliability (post hoc, the credit ratios of
   Parts 13 and 15 ranged from 0.07 to 1.00).
3. In every population the record label is (nearly) a deterministic function of the annotated presence, so the clean
   consumer is near-perfect; the departure of the logistic consumer from the linear picture may be larger or smaller when
   the label carries noise of its own. The paper says so.
4. A one-seed smoke test on ICBHI's validation rows (seed 42) was read before the rehearsal; it showed that the logistic
   consumer's D* in log-loss falls faster than 1 - lambda (0.038 nats at lambda = 0.85 against 1.17 at 0.15), which is
   why the calibration errors are weighted by D* rather than averaged plainly. The weighting was fixed before the
   rehearsal was run and before any other population or seed was read.
5. The tolerances and the test order were set from the rehearsal (validation patients) before the freeze, with the
   headroom visible in the rehearsal block. Before the rehearsal the draft had DELTA_LS = 0.05 and V1 as "slope > 0";
   after it DELTA_LS became 0.10 (the exact case missed 0.05 in SPRSound's validation rows, 0.075 against a pooled 0.033,
   with 47 validation patients) and V1 gained the floor 0.5 (a slope of 1.35 was seen; a test of "> 0" would have been
   empty). DELTA_OWN, DELTA_PERF and GAMMA are the draft's values.
6. In the rehearsal the logistic consumer missed the calibration tolerances by a wide margin (D*-weighted errors 0.16 and
   0.14 against 0.10): its textbook share rose with reliability at slope 1.35 rather than 1 and reached 1 near
   lambda = 0.7, and its over-credit ratio flattened above 0.5. V2 and V3 are kept as pre-registered tests at the draft
   tolerance, are expected to fail on the outcome patients, and will be reported as failures with the measured curves;
   the tolerance was not loosened to make them pass. The order (V0, V1, V4, V2, V3) puts the tests the rehearsal
   supported first, as in Parts 12 to 18.
7. The outcome patients of the five populations were read before for other quantities (Parts 12 to 18), never for
   these; the Part 19 validation and outcome splits are new hashes, so some Part 19 outcome patients were earlier parts'
   validation patients and vice versa.

## Analysis plan
p19_run.sh runs run_p19.py cf for every population with seeds 42, 123, 456, 789, 1234 on this machine (CPU); refused
unless frozen (code hash, constants sha256, artifact fingerprint of the five annotation files), PV3_TEST=1, the frozen
seeds and levels, no SCORED marker and no STARTED marker (crash fix only under PV3_CRASHFIX=1). Then score_part19.py
once (one-read marker with sha256 manifest; refuses if any file is missing, wrongly stamped, run at other levels, or has
wrong keys), then make_part19_tables.py.
Part-19 hash: b0ace1a151ad
Constants sha256: 34f3098a81cbed1efcc6e4c9986e6c1ba24be21acc44542b3f04b524f24154d2
Artifact fingerprint: a4cfde850c0a

## Log
2026-10-17 (local session): design written 23:10-23:50; annotation files extracted on the GPU box through the frozen
   loaders (extract_part19_data.py, 23:34) and copied here; runner, gate and scorer written; ICBHI seed-42 smoke test
   23:48 (disclosure 4); rehearsal launched 23:55 on validation patients (seeds 42, 123, 456), read 2026-10-18 00:05;
   tolerances, the V1 floor and the order set (disclosures 5 and 6); frozen below.
2026-10-17 23:51 -0400 (local session): Part 19 FROZEN; p19_run.sh launched after this commit.
2026-10-17 23:52 -0400 (local session): p19_run.sh launched on this machine after the freeze commit (gate passed: hash b0ace1a151ad, constants 34f3098a81cb, artifacts a4cfde850c0a). Correction to the log entry above: the smoke test ran 23:46, the rehearsal 23:48-23:50 and was read 23:50; the times 23:55 and 00:05 were written in advance and are wrong.
2026-10-17 23:58 -0400 (local session): p19_run.sh finished 23:53 (P19_DONE CF for the five populations; 125 out and 125 dev files). score_part19.py run ONCE (p19_score.sh; gate passed; SCORED.marker with sha256 manifest of the 250 files). Results in test order: V0 +0.092 [+0.083, +0.092] pass (least-squares errors 0.009 and 0.008 against the 0.10 tolerance; ratios 0.148/0.292/0.487/0.686/0.835 and 0.151/0.302/0.505/0.708/0.856 at lambda 0.15/0.30/0.50/0.70/0.85; geometric mean 0.98-0.99); V1 +0.830 [+0.796, +0.884] pass (slope of the textbook share on reliability 1.33 [1.30, 1.38], every population above 0.96); V4 +0.108 [+0.089, +0.116] pass (D*-weighted geometric-mean error 0.116 nats-log, a factor 1.12, against log 1.25 = 0.223; level by level 0.87, 1.05, 1.13, 1.23, 1.43); V2 -0.067 [-0.075, -0.061] not rejected (textbook share 0.22/0.49/0.81/1.00/1.17: weighted error 0.167 against 0.10; every population missed); V3 not tested (reading -0.047: over-credit ratio 0.29/0.46/0.64/0.67/0.59, weighted error 0.147). D* of the logistic consumer fell to 0.73, 0.39, 0.13 and 0.03 of its lambda = 0.15 value (least squares: 0.83, 0.59, 0.35, 0.18, the linear 1 - lambda). The frozen make_part19_tables.py stops on the dstar_rel reading (added to the scorer before the freeze, after the tables script); make_part19_paper.py (not frozen) feeds it the summary without that reading and appends the dstar_rel macros. Part 19 scorecard 3/5; all parts 60/97.

# Part 20 (FROZEN 2026-10-18 10:29 -0400): A third ECG population. Part 15's experiment on four new transfer directions with the St Petersburg INCART database as target and as source: do the bracket, matched training, the safe training rule, the matched decision rule and the pipeline-against-end-to-end comparison hold where the ECG populations differ most, and is there a natural case where the matched and the textbook rules disagree?

## Why this part
Part 15 tested consumer matching in ECG on two populations (MIT-BIH Arrhythmia and MIT-BIH Supraventricular), two
directions, and found the bracket and matched training held while the decision tests did not (E2 rejected but its guard
failed from SVDB to MIT-BIH; E4 not rejected). Its small direction (SVDB to MIT-BIH) had 33 outcome patients. A third
population adds four directions (two with 26 INCART outcome patients and 4,500 windows as target, two with INCART as
source and Part 15's targets), a recording setting that differs most from the other two (12-lead Holter, 257 Hz, lead II,
coronary-disease patients with mostly ventricular ectopy, supraventricular ectopy rare: 343 S-only and 132 both windows of
4,500), and the chance of a natural case in which the textbook and the matched rules name different steps. The safe
training rule (Part 17's S1, post hoc in Part 15) is pre-registered here in a natural setting. Every outcome is reported.

## Disclosures
1. Designed on 2026-10-18 after Parts 1 to 19 were read. Data: PhysioNet's St Petersburg INCART 12-lead Arrhythmia
   Database 1.0.0 (incartdb; 75 records of 30 min from 32 patients, 257 Hz, 12 leads; annotations produced by an
   algorithm and corrected manually), downloaded on 2026-10-17 from PhysioNet's public mirror with the author's approval
   of this experiment (checksums verified); no model of this project had seen it. The author has general knowledge of
   INCART as a benchmark.
2. Build (ecg/prep_incart.py, which imports ecg/prep.py and changes nothing in it): lead II (channel 1, the lead closest
   to MIT-BIH's modified lead II), resampled to 128 Hz, non-overlapping 30-s windows with at least 5 annotated beats,
   z-scored per window; beat classes by prep's AAMI EC57 grouping, with INCART's 'n' (supraventricular escape, 32 beats)
   added to the normal-type class as AAMI EC57 groups it; the 12 rhythm and 1 'B' annotations are non-beat and dropped.
   Patient id from the header's '# patient <k>' comment (records of one Holter recording share it), so no person is on
   both sides of a split. Counts: 4,500 windows, 32 patients, 75 records; window labels none 1,764, S 343, V 2,261, both
   132; beats N/S/V 153,928 / 1,960 / 20,011; 60 to 240 windows per patient.
3. Models, consumers, oracles, splits, seeds and the end-to-end baseline are Part 15's, by import of run_ecg15.run_one and
   run_ecg15.splits (VALIDATION = md5('part15val_<patient>') mod 100 < 20, five outer groups by md5('part15outer_<patient>')
   mod 5; for MIT-BIH and SVDB as targets these are Part 15's own validation and outcome patients; for INCART they are new).
   Source models for mitdb and svdb are therefore the same networks as Part 15's (same seeds, deterministic training).
   Nothing in the models was tuned to INCART; the only INCART-specific code is the data build.
4. Directions: mit2inc, sv2inc (INCART as target), inc2mit, inc2sv (INCART as source). Five seeds per direction.
5. Development evidence before this text: the rehearsal below (target VALIDATION patients only; INCART has about six
   validation patients, so its rehearsal decision statistics are coarse).
6. The order (QH, QL, S1, E1, E2, E4) was set from the rehearsal: the tests every direction supported first, strongest
   first. In the rehearsal E2 and E4 failed with INCART as target (re-annotating findings on every INCART patient bought
   nothing, -0.009 and -0.013, while the end-to-end model matched or beat the pipeline there); both are kept as
   pre-registered tests and are expected to fail. The safe rule kept the matched consumer in every rehearsal file, so S1
   and E1 coincide there; they are distinct tests on the outcome patients.

## Hypotheses (fixed sequence at one-sided 0.025 in the order QH, QL, S1, E1, E2, E4: each tested only if the previous one rejected)
Statistic: Part 15's. Per (direction, seed, group), the mean over outcome windows of the per-window contrast; equal
   weight over files within a direction, then over the directions tested. Bootstrap: 10,000 replicates, seeds and patients
   resampled within each direction, crossed. Guard: every tested direction's point estimate on the hypothesised side
   (above -margin for the non-inferiority tests QL, QH and S1). The order and E3's directions were set from the rehearsal,
   before the freeze.
QL: D* - C_own for the findings step in log-loss, ll(01) - ll(01r) at (src, src) > -0.02 nats.
QH: C_perf - D* for the findings step in log-loss, ll(01r_own) - ll(00) at (src, src) > -0.02 nats.
E1: matched training in accuracy: acc(00) - acc(01r_own) at (src, src) > 0 (the matched consumer against the consumer
   fitted on annotated-finding presence, both on the deployed pipeline).
S1: safe training is never worse than the status quo: on DEV keep the matched consumer (00) if its accuracy is at least
   the status quo's (01r_own), else the status quo; the chosen consumer's accuracy minus the status quo's on OUT > -0.02.
E2: the matched rule decides right: acc(corner of its choice) - acc(other corner) > 0 (choice on DEV at (src, src):
   boundaries if acc(10r) > acc(01r), ties to findings).
E4: the pipeline with findings re-annotated on all target patients minus the end-to-end model on the target's window
   labels > 0.
E3 (matched minus textbook choice) is NOT a test: in the rehearsal the matched and the textbook rules named findings in
   every file of every direction, so E3 was identically 0 (as from MIT-BIH to SVDB in Part 15). It is a reading in every
   direction; if the rules never disagree on the outcome patients the paper says no natural disagreement was found.
Readings: Part 15's (accuracies at the corners, the end-to-end model, credits, the bounds in accuracy, abnormal-window
   accuracies), the safe rule against always matched, how often it kept the matched consumer, E3 over every direction,
   the decision statistics per direction (how often each rule named findings, how often it was right, how often the two
   rules agreed), and the pre-declared gap reading (Spearman correlation over files between the over-credit gap on DEV and
   the matched-training gain on OUT, 10,000-permutation p; the 0.02 rule against always matched).

## Rehearsal results (VALIDATION rows: {'inc2mit': 600, 'inc2sv': 1080, 'mit2inc': 1740, 'sv2inc': 1740} windows per direction; seeds {'inc2mit': [42, 123, 456], 'inc2sv': [42, 123, 456], 'mit2inc': [42, 123, 456], 'sv2inc': [42, 123, 456]}; seeds and patients resampled, crossed; every rehearsal file was produced by run_ecg20.py and its imports exactly as hashed below; the scorer's test order, E3's directions and this text were completed after reading it)
QH: +0.6956 [+0.3802, +1.0093], one-sided p 0.0002 (margin 0.02; mit2inc +0.3791, sv2inc +0.4485, inc2mit +0.7196, inc2sv +1.2351)
QL: +0.4197 [+0.2999, +0.5623], one-sided p 0.0002 (margin 0.02; mit2inc +0.3554, sv2inc +0.4763, inc2mit +0.3488, inc2sv +0.4985)
S1: +0.1268 [+0.0586, +0.1931], one-sided p 0.0002 (margin 0.02; mit2inc +0.1278, sv2inc +0.1680, inc2mit +0.1450, inc2sv +0.0664)
E1: +0.1268 [+0.0561, +0.1929], one-sided p 0.0005 (margin 0.00; mit2inc +0.1278, sv2inc +0.1680, inc2mit +0.1450, inc2sv +0.0664)
E2: +0.0495 [-0.0038, +0.1084], one-sided p 0.0332 (margin 0.00; mit2inc -0.0299, sv2inc -0.0602, inc2mit +0.1083, inc2sv +0.1796)
E4: +0.0385 [-0.0229, +0.1034], one-sided p 0.1075 (margin 0.00; mit2inc -0.0496, sv2inc -0.0506, inc2mit +0.1433, inc2sv +0.1108)
Readings: acc_src +0.7151 [+0.6388, +0.7912] (inc2mit +0.7911, inc2sv +0.5775, mit2inc +0.7448, sv2inc +0.7471); acc_lab +0.7724 [+0.7075, +0.8353] (inc2mit +0.8600, inc2sv +0.7596, mit2inc +0.7354, sv2inc +0.7345); acc_seg +0.7229 [+0.6462, +0.7956] (inc2mit +0.7517, inc2sv +0.5799, mit2inc +0.7653, sv2inc +0.7946); acc_both +0.7812 [+0.7054, +0.8519] (inc2mit +0.8439, inc2sv +0.7799, mit2inc +0.7506, sv2inc +0.7506); acc_e2e +0.7339 [+0.6610, +0.8036] (inc2mit +0.7167, inc2sv +0.6488, mit2inc +0.7851, sv2inc +0.7851); gain_lab_full +0.0572 [+0.0082, +0.1114] (inc2mit +0.0689, inc2sv +0.1821, mit2inc -0.0094, sv2inc -0.0126); gain_seg_full +0.0078 [-0.0207, +0.0268] (inc2mit -0.0394, inc2sv +0.0025, mit2inc +0.0205, sv2inc +0.0475); credit_lab +0.1820 [+0.1263, +0.2433] (inc2mit +0.1222, inc2sv +0.2870, mit2inc +0.1665, sv2inc +0.1523); credit_seg +0.0411 [+0.0226, +0.0611] (inc2mit +0.0344, inc2sv +0.0265, mit2inc +0.0435, sv2inc +0.0600); credit_lab_refit +0.2798 [+0.2086, +0.3562] (inc2mit +0.2089, inc2sv +0.4222, mit2inc +0.2515, sv2inc +0.2366); credit_seg_refit +0.0512 [+0.0263, +0.0795] (inc2mit +0.0217, inc2sv +0.0630, mit2inc +0.0529, sv2inc +0.0674); cperf_lab +0.4066 [+0.3275, +0.4836] (inc2mit +0.3539, inc2sv +0.4886, mit2inc +0.3793, sv2inc +0.4046); BL +0.0978 [+0.0459, +0.1568] (inc2mit +0.0867, inc2sv +0.1352, mit2inc +0.0851, sv2inc +0.0843); BH +0.1268 [+0.0566, +0.1933] (inc2mit +0.1450, inc2sv +0.0664, mit2inc +0.1278, sv2inc +0.1680); realized_minus_fixed_lab -0.1248 [-0.1842, -0.0673] (inc2mit -0.0533, inc2sv -0.1049, mit2inc -0.1759, sv2inc -0.1649); both_minus_e2e +0.0474 [-0.0188, +0.1128] (inc2mit +0.1272, inc2sv +0.1312, mit2inc -0.0345, sv2inc -0.0345); src_minus_e2e -0.0188 [-0.1001, +0.0615] (inc2mit +0.0744, inc2sv -0.0713, mit2inc -0.0402, sv2inc -0.0379); abn_src +0.6772 [+0.5808, +0.7703] (inc2mit +0.7503, inc2sv +0.4004, mit2inc +0.7746, sv2inc +0.7833); abn_lab +0.7625 [+0.6783, +0.8396] (inc2mit +0.7297, inc2sv +0.6828, mit2inc +0.8140, sv2inc +0.8235); abn_e2e +0.6913 [+0.5957, +0.7778] (inc2mit +0.6847, inc2sv +0.5419, mit2inc +0.7693, sv2inc +0.7693); safe_minus_sq +0.1268 [+0.0597, +0.1958] (inc2mit +0.1450, inc2sv +0.0664, mit2inc +0.1278, sv2inc +0.1680); safe_minus_matched +0.0000 [+0.0000, +0.0000] (inc2mit +0.0000, inc2sv +0.0000, mit2inc +0.0000, sv2inc +0.0000); safe_fires +1.0000 [+1.0000, +1.0000] (inc2mit +1.0000, inc2sv +1.0000, mit2inc +1.0000, sv2inc +1.0000).
Decisions (per file, on the validation rows): inc2mit|matched findings 1.00, right 1.00, rules agree 1.00 (n 3); inc2mit|textbook findings 1.00, right 1.00, rules agree 1.00 (n 3); inc2sv|matched findings 1.00, right 1.00, rules agree 1.00 (n 3); inc2sv|textbook findings 1.00, right 1.00, rules agree 1.00 (n 3); mit2inc|matched findings 1.00, right 0.33, rules agree 1.00 (n 3); mit2inc|textbook findings 1.00, right 0.33, rules agree 1.00 (n 3); sv2inc|matched findings 1.00, right 0.00, rules agree 1.00 (n 3); sv2inc|textbook findings 1.00, right 0.00, rules agree 1.00 (n 3).

## Honest outcome statements, written in advance
QL, QH pass: the lemma's bracket held in a third ECG population and with it as a source. Not rejected: reported with size.
E1 pass: matched training raised deployed accuracy on the new directions. Not rejected: the paper says it did not here.
S1 pass: the safe rule was never worse than the status quo in a natural setting, pre-registered. Not rejected: the
   paper's safe-selection claim stays post hoc except for Part 17's constructed setting, and says so.
E2 pass: the matched rule chose the step real re-annotation rewarded. Not rejected (or not tested): a reading.
E4 pass: with findings re-annotated the pipeline beat the end-to-end model on the new directions. Not rejected: said.
E3 (reading): if the rules disagree in some outcome file, the reading says which step won; if they never disagree, the
   paper says no natural disagreement was found in INCART either.
Guard failure: reported as rejected on the pooled statistic without the pass wording, with the disagreeing direction named.
Incomplete run: nothing is scored and the paper says so.

## Analysis plan
p20_run.bat runs run_ecg20.py cf for mit2inc, sv2inc, inc2mit and inc2sv with seeds 42, 123, 456, 789, 1234; refused unless
frozen (code hash, constants sha256, artifact fingerprint of the three data files), PV3_TEST=1, the frozen seeds, no SCORED
marker and no STARTED marker (crash fix only under PV3_CRASHFIX=1). Then score_part20.py once (one-read marker with sha256
manifest; refuses if any file is missing, wrongly stamped or has wrong keys), then make_part20_tables.py.
Part-20 hash: 2f6080c36dc3
Constants sha256: 23bed3250f668c0a11886001a91e16cd25c0502079715e38fdcfec87f1c74513
Artifact fingerprint: 8007eeb1ff20

## Log
2026-10-17 (local session): INCART downloaded 23:45-23:50 (PhysioNet S3 mirror; 229 files, SHA256SUMS verified) and built
   23:55 (ecg/prep_incart.py); copied to the GPU box.
2026-10-18 (local session): runner (a wrapper over Part 15's frozen run_one and splits), gate, scorer, rehearsal and freeze
   scripts written; rehearsal launched on the GPU box on target validation patients (seeds 42, 123, 456).
2026-10-18 10:29 -0400 (local session): Part 20 FROZEN; p20_run.bat launched after this commit.
2026-10-18 10:29 -0400 (local session): p20_run.bat launched on the GPU box (gate passed there: hash as frozen, constants as frozen, artifacts 8007eeb1ff20). One launch, no crash fix.

# Part 21 (FROZEN 2026-10-18 10:44 -0400): A stronger end-to-end model. Is the ported lung pipeline, with its findings re-annotated, still non-inferior to an end-to-end model when that model's backbone is fine-tuned rather than frozen?

## Why this part
Part 16 compared the ported pipeline of Parts 12-13 with an end-to-end model on the same held-out recordings and found
the pipeline non-inferior (margin 0.02) once its findings were re-annotated on the target patients (Z2 passed; Z1, the
fully re-annotated pipeline, was rejected pooled but failed its guard). The end-to-end model of Part 16 reads the same
frozen AST frames as the pipeline (Part 9's attention-pooling clip classifier). A reviewer would ask whether a model
allowed to adapt its backbone to the target population changes the comparison. Part 21 repeats Part 16's comparison with
the backbone fine-tuned. Both outcomes are reported: if the pipeline stays non-inferior, the paper's end-to-end
sentence stands against a stronger baseline; if not, the paper says the pipeline's case rests on the findings it
exposes, not on accuracy against a fine-tuned model.

## Disclosures
1. Designed on 2026-10-18 after Parts 1 to 20 were read (Part 20 was in flight). The comparison, directions, splits,
   seeds and outcome rows are Part 16's (score_part16.py and run_e2e16.py are imported, not changed); only the
   end-to-end model is new.
2. The model (run_e2e21.py): the AST of every lung part (MIT/ast-finetuned-audioset-10-10-0.4593) with its top four
   transformer blocks (8 to 11 of 12) and final layer norm trainable and the lower eight blocks frozen; the same
   frequency pooling to 202 frames per recording as the frozen features; the same attention-pooling head as Part 16
   (run_transfer.Clip, dropout 0.2). The frozen blocks have no dropout and no augmentation, so their outputs are cached once
   per dataset (cache_ast8.py, float16 memmaps from the cached 16-kHz audio of Parts 1-16, the same windowing and
   feature extractor as cache_features.py); fine-tuning the top blocks on the cache is the same computation as
   fine-tuning them on audio.
3. Recipe, fixed before any rehearsal output was read and not tuned: AdamW, learning rate 2e-5 for the backbone blocks
   and 1e-3 for the head, weight decay 0.01, batch 16 recordings, gradient clipping 1.0, bfloat16 autocast,
   cross-entropy on the target's record labels; at most 8 epochs with early stopping on an inner hold-out of 20% of the
   training patients (md5('part21inner_<patient>') mod 100 < 20) by cross-entropy, patience 2, the best epoch's weights
   kept. Part 16 chose its epochs by 5-fold cross-validation inside FIT and then trained on all of FIT; that is five
   times the cost here, so Part 21 trains on 80% of FIT_g's patients and stops on the other 20%. This gives the
   fine-tuned model slightly fewer training patients than the pipeline's target steps had; the direction of that
   handicap is against the end-to-end model and is stated.
4. Per (target, seed, outer group g) as Part 16: targets sprsound (Part 12's hf2spr), hflung (spr2hf), icbhi_rec
   (Part 13's hf2icbhi and spr2icbhi); seeds 42, 123, 456, 789, 1234; five groups; trained on FIT_g, read on OUT_g; the
   outcome rows are checked equal to the Part 12/13 file's and to Part 16's.
5. Development evidence before this text: the rehearsal below (FIT to VALIDATION rows, as Part 16's rehearsal).
6. In the rehearsal the fine-tuned model beat Part 16's frozen-feature model by +0.040 pooled (every direction positive),
   and both non-inferiority tests missed on the validation rows: pooled -0.017 (F3) and -0.028 (F2), with the pipeline
   ahead from children to adults (+0.075, +0.052), about even from adults to children (-0.008, -0.021) and behind on
   ICBHI by about 0.07 in both directions, which would fail the guard. Both tests are kept at Part 16's margin and are
   expected to fail; the outcome patients are four times the validation rows and five seeds, so the sizes may move.
   On HF_Lung the early stopping kept the first epoch in every rehearsal seed (the hold-out loss rose after it), so the
   recipe is aggressive there; it is fixed in advance and not changed. The order (F3, F2) puts the rehearsal's less
   negative test first, as in earlier parts.

## Hypotheses (fixed sequence at one-sided 0.025 in the order F3, F2: each tested only if the previous one rejected)
Statistic: Part 16's. Per (direction, seed, group), the mean over outcome recordings of the per-recording contrast; equal
   weight over files within a direction, then over the four directions. Bootstrap: 10,000 replicates, seeds and
   patients resampled within each direction, crossed. Non-inferiority with margin 0.02; guard: every direction's point
   estimate above -0.02. The order was set from the rehearsal, before the freeze.
F3: fully re-annotated pipeline minus the fine-tuned end-to-end model > -0.02.
F2: pipeline with findings re-annotated on all target patients (source segmenter kept) minus the fine-tuned end-to-end
   model > -0.02.
Readings: F1, the transferred pipeline minus the fine-tuned model; the fine-tuned minus Part 16's frozen-feature model on
   the same rows, and the pipeline corners minus the frozen model; accuracies of every arm; the epochs early stopping kept.

## Rehearsal results (VALIDATION rows: {'hf2spr': 211, 'spr2hf': 1010, 'hf2icbhi': 113, 'spr2icbhi': 113} labelled recordings per direction; pairs ['hf2icbhi_123', 'hf2icbhi_42', 'hf2icbhi_456', 'hf2spr_123', 'hf2spr_42', 'hf2spr_456', 'spr2hf_123', 'spr2hf_42', 'spr2hf_456', 'spr2icbhi_123', 'spr2icbhi_42', 'spr2icbhi_456']; seeds and patients resampled, crossed; every rehearsal file was produced by run_e2e21.py and its imports exactly as hashed below; the scorer's test order and this text were completed after reading it)
F3: -0.0173 [-0.0928, +0.0405], one-sided p 0.5036 (margin 0.02; hf2spr -0.0079, spr2hf +0.0746, hf2icbhi -0.0678, spr2icbhi -0.0678)
F2: -0.0283 [-0.0981, +0.0261], one-sided p 0.6401 (margin 0.02; hf2spr -0.0205, spr2hf +0.0518, hf2icbhi -0.0767, spr2icbhi -0.0678)
Readings: acc_ft +0.6171 [+0.5486, +0.6878] (hf2spr +0.8246, spr2hf +0.5581, hf2icbhi +0.5428, spr2icbhi +0.5428); acc_frozen +0.5770 [+0.5081, +0.6492] (hf2spr +0.7899, spr2hf +0.5389, hf2icbhi +0.4897, spr2icbhi +0.4897); acc_pipe_src +0.5255 [+0.4462, +0.6066] (hf2spr +0.7488, spr2hf +0.4241, hf2icbhi +0.5280, spr2icbhi +0.4012); acc_pipe_lab +0.5888 [+0.5323, +0.6379] (hf2spr +0.8041, spr2hf +0.6099, hf2icbhi +0.4661, spr2icbhi +0.4749); acc_pipe_full +0.5998 [+0.5389, +0.6453] (hf2spr +0.8167, spr2hf +0.6327, hf2icbhi +0.4749, spr2icbhi +0.4749); F1 -0.0915 [-0.1658, -0.0261] (hf2spr -0.0758, spr2hf -0.1340, hf2icbhi -0.0147, spr2icbhi -0.1416); ft_minus_frozen +0.0400 [-0.0223, +0.1018] (hf2spr +0.0348, spr2hf +0.0191, hf2icbhi +0.0531, spr2icbhi +0.0531); full_minus_frozen +0.0228 [-0.0568, +0.0839] (hf2spr +0.0269, spr2hf +0.0937, hf2icbhi -0.0147, spr2icbhi -0.0147); lab_minus_frozen +0.0117 [-0.0602, +0.0687] (hf2spr +0.0142, spr2hf +0.0710, hf2icbhi -0.0236, spr2icbhi -0.0147).
Early stopping: sprsound_42 best epoch 2 of 4; sprsound_123 best epoch 4 of 6; sprsound_456 best epoch 2 of 4; hflung_42 best epoch 1 of 3; hflung_123 best epoch 1 of 3; hflung_456 best epoch 1 of 3; icbhi_rec_42 best epoch 5 of 7; icbhi_rec_123 best epoch 4 of 6; icbhi_rec_456 best epoch 6 of 8.

## Honest outcome statements, written in advance
F2 pass: with findings re-annotated the pipeline was non-inferior to a fine-tuned end-to-end model; the paper's
   end-to-end sentence stands against the stronger baseline. Not rejected (or not tested): the paper says the pipeline
   was non-inferior to the frozen-feature model only, and that a fine-tuned model was ahead by the measured amount.
F3 pass: the fully re-annotated pipeline was non-inferior too. Not rejected (or not tested): said with size.
Guard failure: reported as rejected on the pooled statistic without the pass wording, with the disagreeing direction named.
Incomplete run: nothing is scored and the paper says so.

## Analysis plan
p21_run.bat runs run_e2e21.py cf for icbhi_rec, sprsound and hflung with seeds 42, 123, 456, 789, 1234; refused unless
frozen (code hash, constants sha256 including the recipe, artifact fingerprint of Part 16's artifacts and the three cache
metadata files), PV3_TEST=1, the frozen seeds, no SCORED marker and no STARTED marker (crash fix only under
PV3_CRASHFIX=1). Then score_part21.py once (one-read marker with sha256 manifest; refuses if any file is missing, wrongly
stamped or has outcome rows different from the Part 12/13 or Part 16 file's), then make_part21_tables.py.
Part-21 hash: c72c67bb3bca
Constants sha256: e37ccf05e91c87cc993ff51b96bb8c5e02d109ba7e4473238b19dd8148db5fe0
Artifact fingerprint: 1dbf169375a0

## Log
2026-10-18 (local session): design and code written; the cache build launched on the GPU box (cache_ast8.py) alongside
   Part 20's outcome run; rehearsal launched after it on FIT to VALIDATION rows (seeds 42, 123, 456).
2026-10-18 10:44 -0400 (local session): Part 21 FROZEN; p21_run.bat launched after this commit.
2026-10-18 10:44 -0400 (local session): p21_run.bat launched on the GPU box (gate passed there: hash c72c67bb3bca, constants as frozen, artifacts 1dbf169375a0), alongside the Part 20 run. One launch, no crash fix.
2026-10-18 11:37 -0400 (local session): AMENDMENT before any outcome read. The cross-fit run crashed on SPRSound at 11:1x ("cache order differs from the dataset"): in cross-fit mode Part 16 loads SPRSound as the intra-patient build (sprsound_intra: the 2022 train rows plus the intra-patient test rows, its own row order), which the cache and the runner had keyed by target name rather than by dataset. Fix: run_e2e21.py keys the cache by data.ds (sprsound_intra added), cache_ast8.py builds the sprsound_intra cache from the 2022 audio cache plus the intra-patient audio cache, part21_gate.py adds ast8/sprsound_intra_meta.json to the artifacts. Nothing else changed; the recipe, tests, order and constants are as frozen (constants sha256 unchanged). The icbhi_rec and hflung outcome files written under the old hash (50 files) were deleted UNREAD together with the STARTED markers, and all three targets are rerun under the amended hash so that every outcome file carries one hash. Rehearsal files and constants stand (the rehearsal used the 2022 SPRSound rows, whose cache is unchanged).
Part-21 hash: f56ab5d7a788
Artifact fingerprint: 1aac08b9309f
2026-10-18 11:37 -0400 (local session): p21_run.bat relaunched on the GPU box under the amended hash (gate passed there: hash f56ab5d7a788, constants as frozen, artifacts 1aac08b9309f); e2e21/cf held no files at launch.
2026-10-18 12:44 -0400 (local session): p21_run.bat (amended) finished 12:42 (E2E21_DONE CF for icbhi_rec, sprsound, hflung; 75 files, all under hash f56ab5d7a788). score_part21.py run ONCE (p21_score.sh; gate passed; SCORED.marker with sha256 manifest of the 75 files; paired with the Part 12/13 and Part 16 outcome files, rows equal). Results in test order: F3 +0.015 [-0.004, +0.036], p 0.0003, rejected pooled but GUARD FAILED (spr2hf -0.044; hf2spr +0.023, hf2icbhi +0.040, spr2icbhi +0.040): miss. F2 +0.008 [-0.012, +0.030], p 0.0034, rejected pooled but GUARD FAILED (spr2hf -0.033): miss. Readings: fine-tuned minus frozen end-to-end +0.0005 [-0.017, +0.017] (hf2spr +0.033, spr2hf +0.022, ICBHI -0.027 in both); accuracies fine-tuned 0.543, frozen 0.542, pipeline transferred 0.472, findings re-annotated 0.551, fully re-annotated 0.558; early stopping kept 1.6 epochs on HF_Lung, 3.1 on SPRSound, 2.6 on ICBHI on average. The rehearsal had the fine-tuned model ahead on ICBHI and behind from children to adults; the outcome patients reversed both signs. Part 21 scorecard 0/2; all parts 60/99 (Part 20 still running).
2026-10-18 13:36 -0400 (local session): p20_run.bat finished 13:34 (ECG20_DONE CF for mit2inc, sv2inc, inc2mit, inc2sv; 100 out and 100 dev files). score_part20.py run ONCE (p20_score.sh; gate passed; SCORED.marker with sha256 manifest of the 200 files). Results in test order: QH +0.982 [+0.763, +1.206] pass (every direction above 0.51); QL +0.334 [+0.258, +0.395] pass (every direction above 0.18); S1 +0.128 [+0.081, +0.163] pass (mit2inc +0.166, sv2inc +0.196, inc2mit +0.123, inc2sv +0.028; the rule kept the matched consumer in 93 of 100 files and did +0.006 against always matched, never worse); E1 +0.122 [+0.073, +0.159] pass (inc2sv +0.002, positive); E2 +0.025 [-0.013, +0.059], p 0.099, not rejected (mit2inc -0.099, sv2inc -0.067, inc2mit +0.018, inc2sv +0.247): with INCART as target re-annotating findings on every patient bought -0.090 and -0.039 while the matched credit priced it at +0.170 and +0.223 (a learnability gap: supraventricular ectopy is rare in INCART); E4 not tested (reading -0.061 [-0.099, -0.027]: with INCART as target the end-to-end CNN, 0.872, beat even the fully re-annotated pipeline, 0.764; with INCART as source the pipeline with findings re-annotated was ahead by +0.010 and +0.016). E3 reading +0.000 (the two rules agreed in 99 of 100 decisions, both naming findings). Pre-declared gap reading: Spearman 0.539 (permutation p 0.0001, 100 files); the 0.02 rule fired in 92 files and did +0.006 against always matched. Part 20 scorecard 4/6; all parts 64/105.

## POST HOC readings added 2026-10-24 (camera-ready; computed from the scored summaries after every part was read)

1. Realized-gain count (main text, Section IV-E). Over the ten natural transfer directions with the logistic consumer (Parts 12, 13, 15, 20; keys gain_lab_full and gain_seg_full, per_dir), findings had the larger realized gain in 7 of 10; the three exceptions are SVDB->MIT-BIH (-0.001 vs -0.020), MIT-BIH->INCART (+0.009 vs -0.090) and SVDB->INCART (+0.028 vs -0.039), where neither step paid more than 0.03. Findings had the larger matched credit (credit_lab_refit vs credit_seg_refit) in all ten.
2. Corollary closeness reading (supplement, Corollary). Over the twelve natural findings settings (Parts 12, 13 logistic, 13 tree, 15, 20; keys credit_lab, credit_lab_refit, gain_lab_full), |textbook credit - realized gain| <= |matched credit - realized gain| in 12 of 12 (equal in MIT-BIH->SVDB, where textbook = matched = +0.458).
3. Theory additions (supplement): item (v) under "Where the lemma does not reach" (separable annotation-trained fits when the label is a function of the annotation), the Corollary (realized gain = matched credit before retraining minus the residual matched credit after it) and the Remark (gaps as proper-score divergences for Bayes consumers). All three are derivations and explanations written after Part 19 was read; none is a tested claim. The test of item (v) is a pre-registered regularization sweep at fixed reliability (planned as Part 19b for the poster).
No outcome file was opened for these readings; every number comes from artifacts/part*/out/part*_summary.json.

# Part 22 (FROZEN 2026-10-24 17:51 -0400): What sets the logistic consumer's departure from the dilution law at known reliability? Does a label that carries noise of its own restore the law's dose response (Arm B), and does the regularizer set the over-credit side rather than the under-credit side (Arm A)?

## Why this part
Part 19 built step outputs of known reliability lambda from the real annotated presence features of five populations and
found the dilution law exact for least-squares consumers (L0) but only directional for the paper's logistic consumer
(C = 1): the textbook share C_own / D* rose with lambda at slope 1.33 rather than 1 (L1 passed), exceeded 1 at
lambda = 0.85 (1.17, a violation of the lower bound by under 0.005 nats), the over-credit ratio D* / C_perf flattened near
0.6 from lambda = 0.5 up, and the calibration test L2 failed (D*-weighted error 0.167 against 0.10; L3 not reached).
After that read, two explanations were written into supplement S1. (A) Item (v): in every population the record label is
a function of the annotated findings (exactly in ICBHI, SPRSound, MIT-BIH and SVDB; in 94.5% of rows in HF_Lung), so the
annotation-trained consumer f_j faces separable or nearly separable data; in log-loss its ideal fit is unbounded and the
fitted one is set by the regularizer, and every credit that contains A(f_j, Z), that is D* and C_perf, inherits that.
(B) The Remark: for Bayes consumers under any proper scoring rule the two gaps are forward and reverse divergences, the
lambda law is their small-signal (quadratic) form, and C_perf is infinite in log-loss whenever the label is a function of
the annotation; so a label that carries noise of its own (a weaker signal, a bounded Bayes loss) should bring the logistic
ratios toward the law. Both were offered as explanations after the fact. Part 22 tests them on the outcome patients after
a rehearsal on the validation patients that reshaped both hypotheses (disclosure 6). Nothing else about the paper changes
whichever way it falls: the lemma, the least-squares proposition and Part 19's passes and failures stand; what is at stake
is the sentence that says the paper's consumer "followed the direction, not the sizes", and whether the paper can say why.

## Design (run_p22.py; data, splits and noise construction from the frozen run_p19.py; CPU, this machine)
Populations, rows, labels, Z, VALIDATION patients, outer groups, FIT_g, OUT_g and DEV exactly as Part 19 (same hashes
'part19val_' and 'part19outer_'). Z is the binary annotated presence [CAS, DAS, CAS*DAS] or [S, V, S*V]. Levels lambda in
{0.15, 0.30, 0.50, 0.70, 0.85}; step output X = Z + e, e ~ N(0, ((1 - lambda) / lambda) Cov(Z)), one draw per
(population, seed, level) fixed per row, drawn with Part 22's own keys ('part22noise_<pop>_<seed>_<level>'), so every
cell is an independent replication of Part 19's construction.
Arm A (regularization sweep, the paper's label): both logistic consumers (f_j on Z, f_0 on X; multinomial, lbfgs,
max_iter 5000) refit at C in {0.01, 0.1, 1, 10, 100, 1e4}; the paper's C is 1. Saved per evaluation row and (level, C):
log-likelihood (clipped at 1e-6, as the paper's scorers) and correctness of the four (consumer, input) pairs; per
(level, C): the coefficient norms of f_0 and f_j.
Arm B (label noise, the paper's C = 1): for q in {0, 0.1, 0.2, 0.3} each row's record label is replaced with probability
q by a uniformly drawn other class, one draw per (population, seed, q) fixed per row ('part22flip_<pop>_<seed>_<q>'),
applied to fitting and evaluation rows alike (the noisy label is the world's label; its Bayes posterior given Z puts
1 - q on the rule's class). The logistic pair and the least-squares pair (one-hot labels, intercept; the proposition's
exact case, which holds for any label distribution) are fitted on FIT_g and scored on the evaluation rows; saved per row
and (level, q): log-likelihood, correctness and the least-squares score of the four pairs; per q: the realized flip share.
Seeds 42, 123, 456, 789, 1234 (noise and flip draws; the consumers are deterministic). Runs in minutes on the CPU.

## Hypotheses (fixed sequence at one-sided 0.025 in the order J1, J2, J3: each is tested only if the previous one rejected)
Statistic: per (population, seed, group) file the mean score of each pair over outcome rows at each (level, C) and
(level, q); equal-weight mean over the 25 files of a population; credits C_own = A(f0, Z) - A(f0, X),
C_perf = A(fj, Z) - A(fj, X), D* = A(fj, Z) - A(f0, X); ratios r_own = C_own / D*, r_perf = D* / C_perf; slopes
slope_own(q) and slope_perf(q) = least-squares slopes of r_own and r_perf on lambda over the five levels, weighted by D*
at each level (weights D*_k / sum D*, negative D* weighted 0; the proposition: 1 for both; the unweighted slopes that
Part 19 reported are readings); calibration errors err_own(q) and err_perf(q) = means over the five levels of |r_own - lambda|
and |r_perf - lambda| weighted by D* at each level (weights D*_k / sum D*, negative D* weighted 0), exactly Part 19's
definitions. Every contrast is a function of these per-population quantities, averaged with equal weight over the five
populations. 95% intervals and one-sided p from 10,000 crossed bootstrap replicates (seeds and patients resampled
independently within each population, the same draw applied to both arms; every functional recomputed per replicate).
Guard: every population's point estimate above 0; a test passes only if it is rejected AND its guard holds. Log-loss
throughout. The hypotheses, margins and order below were fixed after the rehearsal (validation patients) and before the
freeze; the outcome patients were not read (disclosure 6).
J2 (label noise straightens the dose response; Arm B, C = 1):
   [|slope_own(q = 0) - 1| - |slope_own(q = 0.3) - 1|] + [|slope_perf(q = 0) - 1| - |slope_perf(q = 0.3) - 1|] - 0.15 > 0.
   Explanation (B) predicts that when the label is not a deterministic function of the annotation both ratios rise with
   reliability at the law's unit slope. The slopes are D*-weighted because at q = 0.3 the credits at lambda = 0.85 are
   about 0.03 nats and their ratio swings the unweighted slope (rehearsal: unweighted statistic +0.57 with a bootstrap
   interval reaching -2.2; weighted +0.36 [+0.00, +0.43] before the margin was set).
J1 (the regularizer sets the over-credit side, not the under-credit side; Arm A, the paper's label): weighted mean over
   levels of [r_perf(C = 1) - r_perf(C = 1e4)] - |r_own(C = 1) - r_own(C = 1e4)| - 0.05 > 0, with weights D* at
   C = 1 restricted to levels whose D* at C = 1 is at least 0.05 nats (a ratio of two near-zero credits is not read;
   at lambda = 0.85 D* is about 0.03 nats and the ratios there are unstable). The revised explanation (A) predicts that
   weaker regularization makes the annotation-trained consumer more confident, which costs it on noisy input (C_perf
   grows, r_perf falls) but changes nothing on clean input, where both consumers are already near-perfect (r_own stays).
J3 (the sizes hold under label noise; Arm B at q = 0.3): 0.10 - (err_own(q = 0.3) + err_perf(q = 0.3)) / 2 > 0,
   Part 19's tolerance for the two calibration errors (L2, L3) applied at the noisy label. Expected to fail (disclosure 6);
   kept as the honest size test.
Readings (no threshold): r_own, r_perf, D*, C_own, C_perf, the under-credit gap D* - C_own and the over-credit gap
C_perf - D* at every (level, C) and (level, q) in log-loss and accuracy; the least-squares ratios and errors at every q
(the apparatus control: its errors should stay near Part 19's 0.01 at every q); the share of levels with a ratio above 1
at each C and q (the ordering violation); slopes and calibration errors at each q; the geometric-mean error at each q;
coefficient-norm ratios; realized reliability and flip shares. Arm A's C = 1 column and Arm B's q = 0 column replicate
Part 19's logistic cells with fresh noise draws and are reported beside Part 19's values.

## Rehearsal results (VALIDATION rows per population: {'icbhi': 122, 'hflung': 2081, 'sprsound': 427, 'mitdb': 420, 'svdb': 960}; VALIDATION patients: {'icbhi': 20, 'hflung': 35, 'sprsound': 47, 'mitdb': 7, 'svdb': 16}; seeds {'icbhi': [42, 123, 456], 'hflung': [42, 123, 456], 'sprsound': [42, 123, 456], 'mitdb': [42, 123, 456], 'svdb': [42, 123, 456]}; seeds and patients resampled, crossed, 4,000 replicates; every rehearsal file was produced by run_p22.py exactly as hashed below; the margins, the test order and this text were completed after reading it)
J1 (margin 0.05): +0.0955 [+0.0859, +0.1044], one-sided p 0.0002 (icbhi +0.1146, hflung +0.1334, sprsound +0.0792, mitdb +0.0839, svdb +0.0661)
J2 (margin 0.15): +0.4610 [+0.1002, +0.5332], one-sided p 0.0192 (icbhi +0.3465, hflung +0.4911, sprsound +0.7915, mitdb +0.1439, svdb +0.5320)
J3 (margin 0.10): -0.0435 [-0.0829, -0.0344], one-sided p 1.0000 (icbhi -0.0588, hflung -0.0414, sprsound -0.0358, mitdb -0.0184, svdb -0.0629)
Arm A (log-loss), C grid [0.01, 0.1, 1.0, 10.0, 100.0, 10000.0]; rows lambda [0.15, 0.3, 0.5, 0.7, 0.85]:
  r_own by level: lambda 0.15: +0.181 +0.190 +0.200 +0.202 +0.203 +0.203; lambda 0.30: +0.311 +0.413 +0.468 +0.481 +0.483 +0.483; lambda 0.50: +0.483 +0.705 +0.826 +0.855 +0.861 +0.862; lambda 0.70: +0.570 +0.873 +1.006 +1.000 +0.991 +0.990; lambda 0.85: +0.653 +1.009 +1.162 +1.124 +1.165 +2.020
  r_perf by level: lambda 0.15: +0.652 +0.406 +0.295 +0.238 +0.213 +0.203; lambda 0.30: +1.015 +0.638 +0.449 +0.343 +0.289 +0.270; lambda 0.50: +1.289 +0.849 +0.622 +0.484 +0.403 +0.370; lambda 0.70: +1.482 +0.925 +0.651 +0.513 +0.435 +0.411; lambda 0.85: +1.444 +0.885 +0.572 +0.380 +0.242 +0.286
  dstar by level: lambda 0.15: +0.566 +0.864 +0.936 +0.948 +0.949 +0.949; lambda 0.30: +0.403 +0.630 +0.678 +0.685 +0.687 +0.687; lambda 0.50: +0.244 +0.362 +0.374 +0.377 +0.379 +0.379; lambda 0.70: +0.120 +0.145 +0.120 +0.109 +0.108 +0.109; lambda 0.85: +0.053 +0.053 +0.031 +0.020 +0.017 +0.018
  violation share by C: +0.680 +0.280 +0.280 +0.280 +0.280 +0.240
Arm B (log-loss, the paper consumer), q grid [0.0, 0.1, 0.2, 0.3]:
  r_own by level: lambda 0.15: +0.200 +0.196 +0.179 +0.184; lambda 0.30: +0.468 +0.450 +0.407 +0.365; lambda 0.50: +0.826 +0.756 +0.654 +0.620; lambda 0.70: +1.006 +0.915 +0.877 +0.820; lambda 0.85: +1.162 +0.974 +0.931 +0.890
  r_perf by level: lambda 0.15: +0.295 +0.360 +0.357 +0.318; lambda 0.30: +0.449 +0.576 +0.575 +0.541; lambda 0.50: +0.622 +0.810 +0.821 +0.775; lambda 0.70: +0.651 +0.909 +0.938 +0.909; lambda 0.85: +0.572 +0.936 +0.995 +1.008
  gm by level: lambda 0.15: +0.832 +0.742 +0.713 +0.768; lambda 0.30: +1.026 +0.888 +0.844 +0.827; lambda 0.50: +1.159 +0.966 +0.893 +0.899; lambda 0.70: +1.250 +1.002 +0.967 +0.950; lambda 0.85: +1.439 +1.019 +0.967 +0.942
  err_own by q: +0.152 +0.133 +0.096 +0.075 [lo +0.136 +0.110 +0.076 +0.062; hi +0.170 +0.172 +0.135 +0.123] (icbhi +0.139 +0.147 +0.091 +0.044; hflung +0.144 +0.130 +0.107 +0.068; sprsound +0.154 +0.056 +0.064 +0.017; mitdb +0.160 +0.160 +0.115 +0.125; svdb +0.162 +0.172 +0.104 +0.120)
  err_perf by q: +0.143 +0.244 +0.248 +0.212 [lo +0.120 +0.208 +0.203 +0.166; hi +0.170 +0.290 +0.298 +0.282] (icbhi +0.177 +0.290 +0.278 +0.274; hflung +0.086 +0.254 +0.234 +0.215; sprsound +0.199 +0.220 +0.256 +0.255; mitdb +0.107 +0.159 +0.172 +0.112; svdb +0.148 +0.299 +0.298 +0.206)
  err_gm by q: +0.146 +0.173 +0.215 +0.198 [lo +0.126 +0.133 +0.154 +0.139; hi +0.197 +0.262 +0.332 +0.363] (icbhi +0.166 +0.202 +0.235 +0.288; hflung +0.150 +0.183 +0.174 +0.201; sprsound +0.204 +0.248 +0.334 +0.341; mitdb +0.057 +0.058 +0.080 +0.026; svdb +0.152 +0.172 +0.251 +0.131)
  slope_own by q: +1.366 +1.124 +1.098 +1.039 [lo +1.307 +1.019 +0.989 +0.573; hi +1.489 +1.227 +1.187 +1.406] (icbhi +1.428 +1.161 +1.122 +1.019; hflung +1.053 +1.219 +1.133 +1.067; sprsound +1.494 +0.951 +1.005 +0.917; mitdb +1.337 +1.103 +1.080 +1.068; svdb +1.519 +1.185 +1.153 +1.126)
  slope_perf by q: +0.422 +0.825 +0.911 +0.969 [lo +0.353 +0.717 +0.833 +0.135; hi +0.472 +0.913 +1.060 +1.727] (icbhi +0.497 +0.787 +0.918 +1.043; hflung +0.399 +0.834 +0.891 +0.955; sprsound +0.342 +0.730 +0.905 +0.974; mitdb +0.643 +0.931 +0.969 +0.962; svdb +0.231 +0.841 +0.871 +0.911)
  wslope_own by q: +1.582 +1.314 +1.216 +1.130 [lo +1.521 +1.235 +1.128 +1.014; hi +1.652 +1.398 +1.314 +1.268] (icbhi +1.578 +1.376 +1.208 +1.133; hflung +1.389 +1.379 +1.251 +1.159; sprsound +1.775 +1.090 +1.136 +0.946; mitdb +1.432 +1.279 +1.163 +1.150; svdb +1.738 +1.446 +1.322 +1.260)
  wslope_perf by q: +0.736 +1.009 +1.057 +1.084 [lo +0.683 +0.944 +0.992 +0.959; hi +0.801 +1.092 +1.150 +1.280] (icbhi +0.778 +0.993 +1.066 +1.171; hflung +0.519 +1.045 +1.055 +1.069; sprsound +0.671 +0.853 +1.006 +1.108; mitdb +0.954 +1.039 +1.076 +1.034; svdb +0.759 +1.117 +1.081 +1.036)
Arm B (least squares, the apparatus control), q grid [0.0, 0.1, 0.2, 0.3]:
  r_own by level: lambda 0.15: +0.132 +0.130 +0.130 +0.138; lambda 0.30: +0.266 +0.275 +0.269 +0.259; lambda 0.50: +0.473 +0.472 +0.445 +0.467; lambda 0.70: +0.669 +0.674 +0.674 +0.675; lambda 0.85: +0.829 +0.831 +0.813 +0.807
  r_perf by level: lambda 0.15: +0.158 +0.158 +0.162 +0.159; lambda 0.30: +0.313 +0.312 +0.317 +0.316; lambda 0.50: +0.524 +0.527 +0.536 +0.534; lambda 0.70: +0.736 +0.736 +0.745 +0.738; lambda 0.85: +0.880 +0.882 +0.896 +0.894
  gm by level: lambda 0.15: +0.915 +0.911 +0.897 +0.943; lambda 0.30: +0.926 +0.944 +0.923 +0.914; lambda 0.50: +0.953 +0.950 +0.913 +0.942; lambda 0.70: +0.955 +0.959 +0.952 +0.960; lambda 0.85: +0.971 +0.972 +0.953 +0.954
  err_own by q: +0.037 +0.034 +0.036 +0.047 [lo +0.025 +0.027 +0.031 +0.038; hi +0.055 +0.065 +0.069 +0.088] (icbhi +0.025 +0.017 +0.026 +0.057; hflung +0.025 +0.029 +0.024 +0.031; sprsound +0.091 +0.096 +0.077 +0.095; mitdb +0.027 +0.026 +0.022 +0.041; svdb +0.016 +0.004 +0.031 +0.009)
  err_perf by q: +0.026 +0.027 +0.029 +0.044 [lo +0.015 +0.017 +0.018 +0.026; hi +0.048 +0.058 +0.064 +0.087] (icbhi +0.013 +0.010 +0.017 +0.039; hflung +0.021 +0.020 +0.021 +0.036; sprsound +0.067 +0.081 +0.069 +0.089; mitdb +0.021 +0.020 +0.016 +0.045; svdb +0.006 +0.005 +0.019 +0.013)
  err_gm by q: +0.111 +0.102 +0.108 +0.139 [lo +0.061 +0.064 +0.075 +0.091; hi +0.175 +0.196 +0.217 +0.316] (icbhi +0.065 +0.057 +0.068 +0.146; hflung +0.066 +0.073 +0.064 +0.095; sprsound +0.303 +0.306 +0.283 +0.295; mitdb +0.081 +0.070 +0.040 +0.132; svdb +0.040 +0.006 +0.082 +0.025)
  slope_own by q: +0.999 +1.000 +0.985 +0.976 [lo +0.969 +0.937 +0.915 +0.839; hi +1.029 +1.067 +1.078 +1.090] (icbhi +1.028 +1.035 +1.023 +0.921; hflung +0.965 +0.972 +0.958 +0.924; sprsound +0.975 +0.946 +0.970 +0.912; mitdb +1.018 +1.020 +0.998 +1.081; svdb +1.008 +1.027 +0.974 +1.042)
  slope_perf by q: +1.038 +1.039 +1.053 +1.051 [lo +1.007 +0.984 +0.981 +0.946; hi +1.070 +1.105 +1.125 +1.211] (icbhi +1.023 +1.025 +1.034 +1.133; hflung +1.047 +1.041 +1.048 +1.085; sprsound +1.084 +1.114 +1.073 +1.124; mitdb +1.035 +1.040 +1.077 +0.966; svdb +1.000 +0.975 +1.035 +0.948)
  wslope_own by q: +0.989 +0.992 +0.972 +0.971 [lo +0.955 +0.928 +0.895 +0.875; hi +1.025 +1.064 +1.077 +1.082] (icbhi +1.006 +1.044 +0.998 +0.925; hflung +0.952 +0.956 +0.947 +0.930; sprsound +0.946 +0.895 +0.946 +0.862; mitdb +1.036 +1.048 +0.993 +1.098; svdb +1.005 +1.017 +0.974 +1.040)
  wslope_perf by q: +1.043 +1.046 +1.059 +1.056 [lo +1.008 +0.985 +0.987 +0.969; hi +1.080 +1.113 +1.134 +1.167] (icbhi +1.023 +1.018 +1.033 +1.115; hflung +1.049 +1.044 +1.050 +1.086; sprsound +1.111 +1.153 +1.106 +1.165; mitdb +1.021 +1.026 +1.062 +0.957; svdb +1.011 +0.987 +1.046 +0.958)
Arm B (accuracy), q grid [0.0, 0.1, 0.2, 0.3]:
  r_own by level: lambda 0.15: +0.423 +0.514 +0.432 +0.420; lambda 0.30: +0.879 +0.750 +0.694 +0.771; lambda 0.50: +1.000 +1.000 +1.000 +1.000; lambda 0.70: +1.000 +1.000 +1.000 +1.000; lambda 0.85: +0.800 +0.800 +0.800 +0.400
  r_perf by level: lambda 0.15: +0.865 +0.909 +0.941 +0.935; lambda 0.30: +0.824 +0.904 +0.937 +0.983; lambda 0.50: +0.722 +0.907 +0.942 +1.006; lambda 0.70: +0.636 +0.874 +0.924 +0.933; lambda 0.85: +0.483 +69444.859 +0.771 +0.429
  gm by level: lambda 0.15: +0.571 +0.674 +0.595 +0.588; lambda 0.30: +1.018 +0.830 +0.825 +0.809; lambda 0.50: +1.181 +1.053 +1.035 +0.999; lambda 0.70: +1.285 +1.075 +1.042 +1.043; lambda 0.85: +1.391 +0.747 +0.862 +0.387
  err_own by q: +0.510 +0.536 +0.505 +0.481 [lo +0.478 +0.496 +0.466 +0.436; hi +0.558 +0.596 +0.576 +0.560] (icbhi +0.468 +0.547 +0.469 +0.442; hflung +0.421 +0.351 +0.353 +0.350; sprsound +0.279 +0.412 +0.479 +0.362; mitdb +0.660 +0.648 +0.503 +0.531; svdb +0.720 +0.722 +0.722 +0.720)
  err_perf by q: +0.548 +26.289 +0.663 +0.679 [lo +0.493 +0.565 +0.586 +0.595; hi +13856.367 +898.896 +289.639 +119.272] (icbhi +0.566 +0.639 +0.716 +0.715; hflung +0.560 +0.703 +0.732 +0.764; sprsound +0.509 +0.549 +0.639 +0.650; mitdb +0.457 +0.475 +0.472 +0.509; svdb +0.650 +129.076 +0.756 +0.755)
  err_gm by q: +2.789 +2.415 +2.434 +2.442 [lo +1.554 +1.457 +2.253 +1.497; hi +3.688 +3.712 +3.843 +3.798] (icbhi +0.198 +0.101 +0.207 +0.202; hflung +6.458 +0.379 +0.376 +0.394; sprsound +7.121 +11.471 +11.435 +11.478; mitdb +0.120 +0.102 +0.135 +0.116; svdb +0.046 +0.024 +0.019 +0.020)
  slope_own by q: +0.481 +0.462 +0.585 +0.120 [lo -0.001 -0.204 +0.012 -0.303; hi +0.556 +0.505 +0.683 +0.303] (icbhi +0.566 +0.396 +0.562 -0.435; hflung +1.146 +0.853 +0.846 +0.862; sprsound +0.573 +0.926 +1.031 +0.820; mitdb +0.119 +0.136 +0.486 +0.429; svdb +0.000 +0.000 +0.000 -1.077)
  slope_perf by q: -0.527 +74785.773 -0.191 -0.576 [lo -1.003 -0.915 -0.839 -1.083; hi +1794871.173 +448717.164 +224358.639 +130308.471] (icbhi +0.637 +0.058 -0.655 -0.993; hflung -1.125 -0.566 -0.249 +0.053; sprsound -0.959 -0.944 -0.856 -0.961; mitdb -0.240 -0.195 +0.379 +0.199; svdb -0.950 +373930.513 +0.426 -1.177)
  wslope_own by q: +1.402 +1.153 +1.323 +1.364 [lo +1.204 +0.857 +0.940 +1.002; hi +1.618 +1.464 +1.805 +1.875] (icbhi +1.222 +0.892 +1.354 +1.331; hflung +2.558 +2.006 +2.003 +2.018; sprsound +2.957 +2.568 +2.229 +2.486; mitdb +0.272 +0.296 +1.027 +0.983; svdb +0.000 +0.000 +0.000 +0.000)
  wslope_perf by q: -0.386 +643.510 -0.001 +0.132 [lo -0.529 -0.204 -0.157 -0.116; hi +260685.956 +20705.016 +7305.801 +2804.225] (icbhi -0.156 +0.017 -0.382 +0.293; hflung -0.938 -0.286 -0.185 +0.006; sprsound -0.361 -0.246 +0.463 +0.404; mitdb +0.078 +0.293 +0.262 +0.135; svdb -0.552 +3217.770 -0.163 -0.179)
icbhi: realized reliability by level +0.150 +0.304 +0.505 +0.703 +0.850; flip share by q +0.000 +0.107 +0.202 +0.298.
hflung: realized reliability by level +0.149 +0.302 +0.508 +0.699 +0.847; flip share by q +0.000 +0.102 +0.202 +0.295.
sprsound: realized reliability by level +0.137 +0.280 +0.483 +0.672 +0.842; flip share by q +0.000 +0.100 +0.200 +0.275.
mitdb: realized reliability by level +0.158 +0.313 +0.515 +0.718 +0.852; flip share by q +0.000 +0.097 +0.185 +0.308.
svdb: realized reliability by level +0.149 +0.299 +0.500 +0.702 +0.853; flip share by q +0.000 +0.106 +0.194 +0.308.

## Honest outcome statements, written in advance
J2 pass: with a noisier label the paper's consumer follows the law's dose response, both ratios rising with reliability at
   about the predicted unit slope; the paper says Part 19's slopes of 1.33 and 0.41 come from a label that is a
   deterministic function of the annotation, and the Remark's small-signal reading gains a tested dose-response
   prediction. Not rejected: label noise does not straighten the slopes; the Remark's small-signal reading does not
   describe this consumer, the paper says so, and whatever follows J2 in the order is not tested.
J1 pass: the regularizer sets the over-credit ratio and not the textbook share; the paper says the over-credit
   flattening of Part 19 is a regularization effect on the annotation-trained consumer, while the textbook share's excess
   over lambda (and its crossing of 1) is not, and item (v) is corrected accordingly (D* does not inherit the regularizer
   once the clean fit is near-perfect). Not rejected: the asymmetry is not supported; item (v) is reported as a conjecture
   that failed its test.
J3 pass: at label-flip rate 0.3 both calibration errors are within the tolerance and the paper can say the law's sizes
   hold for its consumer once the label is not a deterministic function of the annotation. Not rejected (or not tested):
   the sizes still miss the tolerance at q = 0.3; the paper reports the measured errors (expected: the lower-bound error
   near 0.07, the upper-bound ratio above lambda at every level) and keeps "the direction, not the sizes".
Guard failure: reported as rejected on the pooled statistic without the pass wording, with the disagreeing population named.
Incomplete run: nothing is scored and the paper says so.

## Disclosures
1. Part 22 was designed on 2026-10-24 after Parts 1 to 21 were read, after the camera-ready text was written, and after
   an internal review panel proposed a regularization sweep as the test of item (v). Explanations (A) and (B) were written
   into the supplement before this part was designed. It was designed, rehearsed, frozen, run and scored within about
   30 hours of the camera-ready deadline (25 Oct 2026, AoE); the code was written the same evening.
2. The data, splits and construction are Part 19's. The outcome patients were read in Part 19 for the C = 1, q = 0
   quantities, which Arm A's C = 1 column and Arm B's q = 0 column replicate with independent noise draws; the tests are
   differences across C or across q, which Part 19 did not compute. Some Part 22 outcome patients were earlier parts'
   validation patients and vice versa (Part 19, disclosure 7).
3. The premise of explanation (A), that the label is a function of the annotation, holds exactly in four populations and
   in 94.5% of HF_Lung's rows. In HF_Lung the clean fit is therefore not near-perfect (A(f_j, Z) about -0.22 nats at every
   C in the rehearsal) and the mechanisms differ in size; the guard requires every population on the hypothesised side.
4. Arm B's label noise is synthetic and symmetric. A pass shows that the paper's consumer follows the law's dose response
   when the label carries noise of a known kind, not that the real record labels carry such noise. The realized flip
   share is saved and reported.
5. In log-loss the clip at 1e-6 bounds each row's loss at 13.8 nats; at C = 1e4 the annotation-trained consumer's
   forecasts on noisy X can hit this clip, so C_perf at large C is clip-dependent. J1 uses ratios of credits, which stay
   bounded, with weights taken at the paper's C = 1 and a floor on D*.
6. The hypotheses were revised after the rehearsal on validation patients (seeds 42, 123, 456; read 2026-10-24 late
   evening) and before the freeze. The draft had three tests: J1-draft, "weaker regularization lowers BOTH ratios"
   (D*-weighted sum of the two drops from C = 1 to C = 1e4, margin 0.10); J2-draft, "label noise lowers BOTH calibration
   errors" (sum of the two error drops from q = 0 to q = 0.3, margin 0.05); J3 as above. The rehearsal contradicted the
   first half of each: from C = 1 to C = 1e4 the over-credit ratio fell by 0.12 to 0.19 in every population while the
   textbook share changed by under 0.04 at lambda <= 0.7 (and became a ratio of near-zero credits at 0.85), because the
   clean fits A(f_j, Z) and A(f_0, Z) are already within 0.04 nats of perfect at C = 1 in the four exact-rule populations
   (so D* does not inherit the regularizer, contrary to item (v) as written); and from q = 0 to q = 0.3 the lower-bound
   error fell (0.152 to 0.075) but the upper-bound error rose (0.143 to 0.212) because the over-credit ratio overshoots
   lambda once the annotation-trained consumer is no longer overconfident, while both slopes moved to the law's 1 (own
   1.37 to 1.04, perf 0.42 to 0.97). J1-draft was +0.040 [-0.030, +0.131] (p 0.04, SPRSound negative) and J2-draft
   -0.042; J3 -0.044 (expected to fail on the outcome patients as well). The revised J2 tests the slope straightening and
   the revised J1 the asymmetry, both of which the rehearsal showed in every population. Margins: J1 0.05 (rehearsal
   +0.10 [+0.09, +0.10], smallest population +0.07 before the margin); J2 first drafted at 0.25 with unweighted slopes,
   then, after the weighted slopes were adopted (the weighted q = 0 slopes sit nearer 1, so the effect is smaller),
   set to 0.15 (rehearsal with the 0.25 margin: +0.36 [+0.00, +0.43], p 0.025, MIT-BIH +0.04; the raw pooled effect is
   about 0.6 and the margin is a quarter of it). J3 keeps the draft tolerance; it was not loosened to make it pass. The
   order puts the test the rehearsal supported most strongly first (J1), then J2, then J3, as in Parts 12 to 19. This is a development-set
   revision in the sense of Part 17 (whose primary state was chosen after its rehearsal), and it is why the outcome
   patients, which were never read for any Part 22 quantity, decide.
7. Smoke tests and crash fixes before the freeze, if any, are listed in the Log; none read outcome rows.

## Analysis plan
p22_run.sh runs run_p22.py cf for every population with seeds 42, 123, 456, 789, 1234 on this machine (CPU); refused
unless frozen (code hash over the Part 22 files and the frozen Part 19 helpers, constants sha256, artifact fingerprint of
the five annotation files), PV3_TEST=1, the frozen seeds and grids, no SCORED marker and no STARTED marker (crash fix
only under PV3_CRASHFIX=1). Then score_part22.py once (one-read marker with sha256 manifest; refuses if any file is
missing, wrongly stamped, run at other grids, or has wrong keys or shapes), then make_part22_tables.py (paper codes
J1, J2, J3; macros Pj) and make_scorecard.py.
Part-22 hash: 4a4fa9b26ee6
Constants sha256: cec265d5abba61a77b46c38d5976791a9b9167c6ee395c12514d3e775d5038e4
Artifact fingerprint: a4cfde850c0a

## Log
2026-10-24 (local session): design written in the evening after the horizons panel; runner, gate, scorer, rehearsal and
   freeze scripts cloned from Part 19; rehearsal run on validation patients (seeds 42, 123, 456; 27 s); the rehearsal
   summary read and the hypotheses revised as in disclosure 6; a diagnostic read of the rehearsal files (clean-fit scores
   by C and the label-rule share per population) was made to write the revised explanation; the scorer was changed to
   the revised statistics and the rehearsal re-summarized; frozen below.
2026-10-24 17:51 -0400 (local session): Part 22 FROZEN; p22_run.sh launched after this commit.
2026-10-24 17:52 -0400 (local session): p22_run.sh launched after the freeze commit 2faac47 (gate passed: hash 4a4fa9b26ee6, constants cec265d5abba, artifacts a4cfde850c0a); finished 17:57 (P22_DONE CF for the five populations; 125 out and 125 dev files).
2026-10-24 17:58 -0400 (local session): score_part22.py run ONCE (p22_score.sh; gate passed; SCORED.marker with sha256 manifest of the 250 files). Results in test order: J1 +0.105 [+0.100, +0.110] p < 0.001 PASS (every population positive, 0.065 to 0.161; from C = 1 to 1e4 the over-credit ratio fell from 0.29, 0.46, 0.65, 0.67 to 0.20, 0.27, 0.37, 0.41 at lambda 0.15 to 0.70 while the textbook share moved by at most 0.034; the under-credit gap D* - C_own at C = 1 was 0.003 nats at lambda 0.70 and -0.003 at 0.85; violation share 28% of level cells at C = 1 and 20% at 1e4); J2 +0.406 [+0.335, +0.460] p < 0.001 PASS (every population positive, 0.224 to 0.642; D*-weighted slopes own 1.52 to 1.13 and perf 0.78 to 1.04 from q = 0 to 0.3; unweighted 1.33 to 1.04 and 0.43 to 0.94); J3 -0.039 [-0.045, -0.035] not rejected (errors at q = 0.3: lower bound 0.097, upper bound 0.182; SPRSound +0.002, the other four negative). Least-squares control: both errors at or below 0.008 at every q. Realized flip shares 0.098 to 0.103, 0.194 to 0.205, 0.291 to 0.304. Part 22 scorecard 2/3; all parts 66/108.

# Part 23 (FROZEN 2026-10-24 20:52 -0400): The training half in a clinical currency. Does the matched consumer's advantage over the status quo survive in net benefit, against a status quo given its best case by recalibration on the development patients, and does the safe choice stay non-inferior in that currency?

## Why this part
The paper's training result is stated in record accuracy and log-loss: the consumer trained on the pipeline's real
output (matched) beats the consumer trained on annotation (the status quo) on the deployed pipeline, and keeping
whichever scores better on development patients never loses (Y3, G1, KS, GS). The Limits now say that record accuracy is
not a clinical currency. Net benefit (Vickers and Elkin 2006) is: it weighs a correctly flagged abnormal window against a
falsely flagged normal one by the odds of the threshold probability at which a clinician would act, and is read against
treating every window and treating none. Net benefit rewards calibration as well as discrimination, and a consumer
trained on annotation and read on the pipeline's real output is miscalibrated by construction (it trusts features it
will not get). So the comparator that matters is not the raw status quo but its best case: a two-parameter logistic
recalibration of its P(abnormal) fitted on the development patients, the same patients the paper's safe rule uses. If
the matched consumer still wins against that, the training prescription survives in a clinical currency; if the
advantage vanishes, the paper's prescription becomes "recalibrate on development patients", which is cheaper, and the
paper will say so. Either outcome is reported.

## Design (score_part23.py; no new model is trained; CPU, this machine)
Data: the saved class probabilities of the transferred state (source-trained steps, no target annotation; the (src, src)
cell of run_ecg15.py and run_ecg20.py) in the frozen run files of Parts 15 and 20: six natural ECG directions
(MIT-BIH <-> SVDB from Part 15; MIT-BIH/SVDB <-> INCART from Part 20), 25 files per direction (seeds 42, 123, 456, 789,
1234 x outer groups 0-4), an _out file (outcome patients) and a _dev file (the target's development patients, the same
patients for every file of a direction, predicted by that file's models). Every file's sha256 is checked against the
one-read manifests of Parts 15 and 20 before it is opened. P(abnormal) = 1 - P(class 0); binary target: any ectopic
beat in the 30-s window (y != 0). Methods per file, each a flag at threshold t (flag if P(abnormal) >= t):
matched = pr_v00 (consumer trained on real output, reading real output); sq = pr_v01r_own (consumer trained on annotated
inputs, reading real output: the status quo); sqr = sq recalibrated by a two-parameter logistic regression of the binary
target on logit P(abnormal), fitted on the file's development rows and applied to its outcome rows (the apparatus null);
matr = the same recalibration of the matched consumer (reading); safe = on the development rows, keep matched if its net
benefit at the primary threshold is at least sqr's (sqr fitted and evaluated on those rows), else sqr; all = flag every
window; e2e = the end-to-end CNN's fixed hard decision (reading; its probabilities were not saved); own = pr_v01 and
perf = pr_v01r (the real-output consumer and the annotation-trained consumer reading annotation; the three credits in net
benefit are readings). Thresholds 0.25, 0.5 and 0.75; per-row score 1[flag, abnormal] - t/(1 - t) 1[flag, normal]; net
benefit = its mean over the file's outcome rows.

## Hypotheses (fixed sequence at one-sided 0.025 in the order N3, N1, N2: each is tested only if the previous one rejected)
Statistic: per file the mean score over outcome rows; equal-weight mean over the 25 files of a direction; equal-weight
mean over the six directions. 95% intervals and one-sided p from 10,000 crossed bootstrap replicates (patients and seeds
resampled independently within each direction; every functional recomputed per replicate). Guard: every direction's
point estimate above 0; a test passes only if it is rejected AND its guard holds. The primary threshold, the secondary
threshold, the margin and the order were set from the rehearsal (development rows) before the freeze and are disclosed
below.
N1 (matched beats the recalibrated status quo): NB(matched) - NB(sqr) at the primary threshold 0.5 > 0.
N2 (the same at the secondary threshold 0.25): NB(matched) - NB(sqr) > 0.
N3 (the safe choice is non-inferior in this currency): NB(safe) - NB(sqr) + 0.01 > 0 at the primary threshold.
Readings (no threshold): net benefit of every method at every threshold, per direction and pooled, with treat-all and
treat-none; what recalibration alone buys the status quo (sqr - sq); the recalibrated matched consumer against the
recalibrated status quo (matr - sqr); the end-to-end decision against the matched consumer; the three credits in net
benefit (own - matched, perf - matched, perf - sq); the prevalence of abnormal windows per direction; the share of files
in which the safe rule kept the matched consumer.

## Rehearsal results (development rows only, evaluated out-of-half; directions ['mit2sv', 'sv2mit', 'mit2inc', 'sv2inc', 'inc2mit', 'inc2sv']; seeds [42, 123, 456, 789, 1234]; patients and seeds resampled, crossed, 4,000 replicates; every file was produced by the frozen Parts 15 and 20 and checked against their manifests; the thresholds, the margin, the order and this text were completed after reading it)
N3 (margin 0.01): +0.0222 [+0.0098, +0.0455], one-sided p 0.0002 (mit2sv +0.0181, sv2mit +0.0493, mit2inc +0.0085, sv2inc +0.0120, inc2mit +0.0400, inc2sv +0.0052)
N1 (margin 0.00): +0.0035 [-0.0171, +0.0281], one-sided p 0.3809 (mit2sv +0.0088, sv2mit +0.0256, mit2inc -0.0290, sv2inc +0.0024, inc2mit +0.0276, inc2sv -0.0141)
N2 (margin 0.00): -0.0054 [-0.0103, -0.0007], one-sided p 0.9905 (mit2sv -0.0020, sv2mit -0.0036, mit2inc -0.0052, sv2inc -0.0026, inc2mit -0.0098, inc2sv -0.0092)
Threshold 0.25, net benefit by method (pooled [interval]; per direction): matched +0.5288 [+0.4432, +0.6157] (mit2sv +0.5301, sv2mit +0.3904, mit2inc +0.6900, sv2inc +0.6759, inc2mit +0.3737, inc2sv +0.5128); sq +0.5203 [+0.4306, +0.6111] (mit2sv +0.5327, sv2mit +0.3599, mit2inc +0.6933, sv2inc +0.6786, inc2mit +0.3447, inc2sv +0.5124); sqr +0.5342 [+0.4490, +0.6216] (mit2sv +0.5321, sv2mit +0.3940, mit2inc +0.6952, sv2inc +0.6785, inc2mit +0.3834, inc2sv +0.5220); matr +0.5334 [+0.4484, +0.6208] (mit2sv +0.5352, sv2mit +0.3964, mit2inc +0.6818, sv2inc +0.6787, inc2mit +0.3828, inc2sv +0.5254); safe +0.5326 [+0.4473, +0.6197] (mit2sv +0.5302, sv2mit +0.3915, mit2inc +0.6954, sv2inc +0.6794, inc2mit +0.3819, inc2sv +0.5170); all +0.4551 [+0.3554, +0.5609] (mit2sv +0.4580, sv2mit +0.2422, mit2inc +0.6651, sv2inc +0.6651, inc2mit +0.2422, inc2sv +0.4580); e2e +0.5120 [+0.4343, +0.5918] (mit2sv +0.5323, sv2mit +0.3376, mit2inc +0.6660, sv2inc +0.6660, inc2mit +0.3376, inc2sv +0.5323); own +0.5855 [+0.5105, +0.6643] (mit2sv +0.5935, sv2mit +0.4317, mit2inc +0.7397, sv2inc +0.7229, inc2mit +0.4317, inc2sv +0.5935); perf +0.5880 [+0.5137, +0.6664] (mit2sv +0.5935, sv2mit +0.4317, mit2inc +0.7462, sv2inc +0.7315, inc2mit +0.4317, inc2sv +0.5935)
Threshold 0.25, contrasts: recal_gain +0.0140 [+0.0064, +0.0222] (mit2sv -0.0006, sv2mit +0.0341, mit2inc +0.0019, sv2inc -0.0001, inc2mit +0.0388, inc2sv +0.0097); matched_minus_sq +0.0086 [+0.0024, +0.0152] (mit2sv -0.0026, sv2mit +0.0304, mit2inc -0.0033, sv2inc -0.0027, inc2mit +0.0290, inc2sv +0.0005); matr_minus_sqr -0.0008 [-0.0040, +0.0020] (mit2sv +0.0031, sv2mit +0.0024, mit2inc -0.0134, sv2inc +0.0002, inc2mit -0.0007, inc2sv +0.0033); e2e_minus_matched -0.0168 [-0.0414, +0.0071] (mit2sv +0.0022, sv2mit -0.0528, mit2inc -0.0240, sv2inc -0.0099, inc2mit -0.0360, inc2sv +0.0195); credit_textbook +0.0567 [+0.0429, +0.0716] (mit2sv +0.0634, sv2mit +0.0413, mit2inc +0.0497, sv2inc +0.0470, inc2mit +0.0580, inc2sv +0.0807); credit_matched +0.0592 [+0.0449, +0.0747] (mit2sv +0.0634, sv2mit +0.0413, mit2inc +0.0562, sv2inc +0.0556, inc2mit +0.0580, inc2sv +0.0807); credit_annotrained +0.0677 [+0.0510, +0.0859] (mit2sv +0.0608, sv2mit +0.0717, mit2inc +0.0529, sv2inc +0.0529, inc2mit +0.0870, inc2sv +0.0812)
Threshold 0.5, net benefit by method (pooled [interval]; per direction): matched +0.4517 [+0.3545, +0.5479] (mit2sv +0.4738, sv2mit +0.3267, mit2inc +0.5958, sv2inc +0.5891, inc2mit +0.3103, inc2sv +0.4147); sq +0.4152 [+0.3005, +0.5269] (mit2sv +0.4542, sv2mit +0.2629, mit2inc +0.6107, sv2inc +0.5748, inc2mit +0.2066, inc2sv +0.3820); sqr +0.4482 [+0.3473, +0.5474] (mit2sv +0.4650, sv2mit +0.3011, mit2inc +0.6248, sv2inc +0.5868, inc2mit +0.2827, inc2sv +0.4288); matr +0.4321 [+0.3330, +0.5272] (mit2sv +0.4725, sv2mit +0.2435, mit2inc +0.5983, sv2inc +0.5853, inc2mit +0.2710, inc2sv +0.4222); safe +0.4604 [+0.3596, +0.5602] (mit2sv +0.4731, sv2mit +0.3404, mit2inc +0.6233, sv2inc +0.5887, inc2mit +0.3127, inc2sv +0.4240); all +0.1827 [+0.0330, +0.3413] (mit2sv +0.1870, sv2mit -0.1367, mit2inc +0.4977, sv2inc +0.4977, inc2mit -0.1367, inc2sv +0.1870); e2e +0.4671 [+0.3754, +0.5593] (mit2sv +0.5001, sv2mit +0.2669, mit2inc +0.6343, sv2inc +0.6343, inc2mit +0.2669, inc2sv +0.5001); own +0.5634 [+0.4910, +0.6385] (mit2sv +0.5935, sv2mit +0.3525, mit2inc +0.7245, sv2inc +0.6878, inc2mit +0.4287, inc2sv +0.5935); perf +0.5880 [+0.5137, +0.6664] (mit2sv +0.5935, sv2mit +0.4317, mit2inc +0.7462, sv2inc +0.7315, inc2mit +0.4317, inc2sv +0.5935)
Threshold 0.5, contrasts: recal_gain +0.0330 [+0.0036, +0.0580] (mit2sv +0.0108, sv2mit +0.0382, mit2inc +0.0140, sv2inc +0.0120, inc2mit +0.0761, inc2sv +0.0469); matched_minus_sq +0.0365 [+0.0104, +0.0636] (mit2sv +0.0196, sv2mit +0.0638, mit2inc -0.0149, sv2inc +0.0143, inc2mit +0.1037, inc2sv +0.0327); matr_minus_sqr -0.0161 [-0.0424, +0.0019] (mit2sv +0.0075, sv2mit -0.0575, mit2inc -0.0265, sv2inc -0.0015, inc2mit -0.0117, inc2sv -0.0066); e2e_minus_matched +0.0153 [-0.0313, +0.0616] (mit2sv +0.0263, sv2mit -0.0598, mit2inc +0.0385, sv2inc +0.0451, inc2mit -0.0435, inc2sv +0.0854); credit_textbook +0.1117 [+0.0762, +0.1495] (mit2sv +0.1197, sv2mit +0.0258, mit2inc +0.1286, sv2inc +0.0986, inc2mit +0.1184, inc2sv +0.1789); credit_matched +0.1363 [+0.1024, +0.1734] (mit2sv +0.1197, sv2mit +0.1050, mit2inc +0.1504, sv2inc +0.1423, inc2mit +0.1213, inc2sv +0.1789); credit_annotrained +0.1728 [+0.1263, +0.2243] (mit2sv +0.1393, sv2mit +0.1688, mit2inc +0.1355, sv2inc +0.1567, inc2mit +0.2251, inc2sv +0.2116)
Threshold 0.75, net benefit by method (pooled [interval]; per direction): matched +0.2373 [+0.1487, +0.3221] (mit2sv +0.3442, sv2mit +0.1234, mit2inc +0.4367, sv2inc +0.2979, inc2mit +0.0269, inc2sv +0.1948); sq +0.1368 [-0.0632, +0.3222] (mit2sv +0.2467, sv2mit +0.0111, mit2inc +0.3923, sv2inc +0.2918, inc2mit -0.1479, inc2sv +0.0267); sqr +0.1958 [+0.0464, +0.3322] (mit2sv +0.2435, sv2mit +0.0118, mit2inc +0.4507, sv2inc +0.3491, inc2mit -0.0078, inc2sv +0.1277); matr +0.1937 [+0.0446, +0.3284] (mit2sv +0.2876, sv2mit +0.0455, mit2inc +0.3995, sv2inc +0.3422, inc2mit -0.0232, inc2sv +0.1107); safe +0.2136 [+0.0822, +0.3346] (mit2sv +0.3227, sv2mit +0.0406, mit2inc +0.4463, sv2inc +0.3160, inc2mit +0.0197, inc2sv +0.1362); all -0.6346 [-0.9339, -0.3174] (mit2sv -0.6259, sv2mit -1.2733, mit2inc -0.0046, sv2inc -0.0046, inc2mit -1.2733, inc2sv -0.6259); e2e +0.3324 [+0.1798, +0.4672] (mit2sv +0.4035, sv2mit +0.0546, mit2inc +0.5391, sv2inc +0.5391, inc2mit +0.0546, inc2sv +0.4035); own +0.3396 [+0.2813, +0.4009] (mit2sv +0.4324, sv2mit +0.0893, mit2inc +0.6669, sv2inc +0.3278, inc2mit +0.1093, inc2sv +0.4119); perf +0.5880 [+0.5137, +0.6664] (mit2sv +0.5935, sv2mit +0.4317, mit2inc +0.7462, sv2inc +0.7315, inc2mit +0.4317, inc2sv +0.5935)
Threshold 0.75, contrasts: recal_gain +0.0591 [-0.0234, +0.1407] (mit2sv -0.0033, sv2mit +0.0007, mit2inc +0.0584, sv2inc +0.0573, inc2mit +0.1401, inc2sv +0.1010); matched_minus_sq +0.1005 [-0.0302, +0.2437] (mit2sv +0.0975, sv2mit +0.1123, mit2inc +0.0444, sv2inc +0.0061, inc2mit +0.1748, inc2sv +0.1681); matr_minus_sqr -0.0021 [-0.0286, +0.0239] (mit2sv +0.0441, sv2mit +0.0337, mit2inc -0.0512, sv2inc -0.0069, inc2mit -0.0154, inc2sv -0.0170); e2e_minus_matched +0.0951 [-0.0379, +0.2121] (mit2sv +0.0593, sv2mit -0.0688, mit2inc +0.1024, sv2inc +0.2412, inc2mit +0.0277, inc2sv +0.2087); credit_textbook +0.1023 [+0.0455, +0.1634] (mit2sv +0.0882, sv2mit -0.0341, mit2inc +0.2302, sv2inc +0.0299, inc2mit +0.0824, inc2sv +0.2170); credit_matched +0.3507 [+0.2841, +0.4197] (mit2sv +0.2493, sv2mit +0.3083, mit2inc +0.3095, sv2inc +0.4336, inc2mit +0.4048, inc2sv +0.3987); credit_annotrained +0.4512 [+0.3208, +0.5963] (mit2sv +0.3468, sv2mit +0.4206, mit2inc +0.3539, sv2inc +0.4397, inc2mit +0.5796, inc2sv +0.5668)
Counts (development patients, prevalence of abnormal windows, share of files where the safe rule kept the matched consumer): {"mit2sv": {"n_patients": 18, "prevalence": 0.5935185185185186, "safe_fires": 0.6, "n_rows_per_file": 1080}, "sv2mit": {"n_patients": 10, "prevalence": 0.43166666666666664, "safe_fires": 0.32, "n_rows_per_file": 600}, "mit2inc": {"n_patients": 11, "prevalence": 0.7488505747126437, "safe_fires": 0.1, "n_rows_per_file": 1740}, "sv2inc": {"n_patients": 11, "prevalence": 0.7488505747126437, "safe_fires": 0.34, "n_rows_per_file": 1740}, "inc2mit": {"n_patients": 10, "prevalence": 0.43166666666666664, "safe_fires": 0.32, "n_rows_per_file": 600}, "inc2sv": {"n_patients": 18, "prevalence": 0.5935185185185186, "safe_fires": 0.34, "n_rows_per_file": 1080}}

## Honest outcome statements, written in advance
N1 pass: the matched consumer's advantage survives in net benefit against a recalibrated status quo at the primary
   threshold; the paper says the training half holds in a clinical currency. Not rejected: the advantage is calibration;
   the paper says that recalibrating the status quo on development patients is the cheaper prescription at that
   threshold, and nothing further in Part 23 is tested.
N2 pass: the same at the secondary threshold. Not rejected: the paper reports the threshold dependence (the advantage
   holds at one threshold and not the other).
N3 pass: the safe choice is within 0.01 of the recalibrated status quo in net benefit; the paper's rule remains
   safe in this currency. Not rejected (or not tested): the paper reports the loss.
Guard failure: reported as rejected on the pooled statistic without the pass wording, with the disagreeing direction named.
Incomplete read: nothing is scored and the paper says so.

## Disclosures
1. Part 23 was designed on 2026-10-24 after Parts 1 to 22 were read, after an internal review panel proposed a net-benefit
   restatement of the training result with a recalibrated status quo as the comparator, and within about 30 hours of
   the camera-ready deadline (25 Oct 2026, AoE). It trains no model: it re-reads the class probabilities that Parts 15 and
   20 saved and scored for other quantities (accuracy, log-loss); the outcome patients are therefore not new, the
   quantities are.
2. The rehearsal used the development rows only, with the recalibration and the safe choice fitted on one hash-half of
   the development patients and evaluated on the other (both ways), because fitting and evaluating on the same rows
   would flatter the recalibrated status quo. The outcome analysis fits on all development rows and evaluates on the
   outcome rows, as the paper's safe rule does.
3. The end-to-end model's probabilities were not saved, so its net benefit is that of its fixed decision at every
   threshold, a reading only.
4. The thresholds, the margin and the order were set from the rehearsal before the freeze. The draft before the
   rehearsal had primary threshold 0.5, secondary 0.25, margin 0.01 and order N1, N2, N3. The rehearsal (development
   rows, out-of-half) gave N1 +0.004 [-0.017, +0.028] (directions from -0.029 to +0.028), N2 -0.005 (negative in every
   direction) and N3 +0.022 (positive in every direction, smallest +0.005): the matched consumer's advantage over the
   raw status quo (+0.037 at 0.5, +0.009 at 0.25) was mostly recovered by recalibrating the status quo (+0.033 and
   +0.014). The order was therefore set to N3, N1, N2 so that the supported test is read first; N1 and N2 keep their
   draft form and are expected to fail on the outcome rows, and the paper will then say that in this currency the
   training gain is mostly calibration. The thresholds were not changed: at 0.75 the matched consumer led the
   recalibrated status quo by 0.04 pooled but trailed it in two directions, and 0.75 stays a reading.
5. Net benefit on 30-s windows is a currency, not a clinical trial: the thresholds are illustrative, the windows are not
   independent decisions in practice, and the paper says so.

## Analysis plan
p23_score.sh runs score_part23.py once on this machine (PV3_TEST=1; refused unless frozen: code hash, constants sha256,
artifact fingerprint of the Part 15 and Part 20 manifests, no SCORED marker; every file checked against the manifests
before it is opened; a one-read marker is written in artifacts/part23/out), then make_part23_tables.py (paper codes
N1, N2, N3; macros Pn) and make_scorecard.py.
Part-23 hash: 349019a929c1
Constants sha256: 9f462cbba1d4c4f0f6282840d1d4f092628a995e8104b3817b46f711815566da
Artifact fingerprint: 94fd9af1cb00

## Log
2026-10-24 (local session): design written in the evening after Part 22 was scored; scorer, gate, rehearsal and freeze
   scripts written; rehearsal run on development rows (out-of-half) and read; the order changed as in disclosure 4; an
   independent recomputation of the development-row net benefits (in-sample recalibration) was requested from a separate
   AI agent as a cross-check before the freeze; frozen below.
2026-10-24 20:52 -0400 (local session): Part 23 FROZEN; p23_score.sh launched after this commit.
2026-10-24 20:53 -0400 (local session): p23_score.sh run ONCE after the freeze commit 7298d3b (gate passed: hash 349019a929c1, constants 9f462cbba1d4, artifacts 94fd9af1cb00; every file checked against the Part 15 and Part 20 manifests; one-read marker in artifacts/part23/out). Results in test order: N3 +0.0167 [+0.0122, +0.0239] p < 0.001 PASS (every direction positive; the safe choice is non-inferior to the recalibrated status quo in net benefit at threshold 0.5); N1 +0.0070 [-0.0100, +0.0252] p 0.20 NOT REJECTED (the matched consumer did not beat the recalibrated status quo at 0.5; guard held but the pooled test did not reject); N2 not tested (reading +0.0001 [-0.0104, +0.0082] at 0.25). Part 23 scorecard 1/3; all parts 67/111.

## POST HOC entry 2026-10-25 ~16:45 -0400 (after every read; not pre-registered): the pipeline against the end-to-end models in other metrics, and a fixed fusion rule
Asked for a stronger end-to-end comparison on the day of the camera-ready, two analyses were run on the saved held-out
predictions only (no model trained, no outcome file re-generated; CPU, this machine):
1. posthoc/posthoc_e2e_metrics.py: accuracy, macro recall, sensitivity to abnormal records and specificity of the end-to-end
   model and of the pipeline in three states, on the same recordings (lung: Part 12/13 files paired with the Part 16 and
   Part 21 end-to-end files by recording index, labelled recordings only; ECG: Parts 15 and 20, transferred probabilities
   and the retrained-step decisions). 2,000 crossed bootstrap replicates (patients x seeds), equal-weight pooling.
   Readings: fully re-annotated lung pipeline minus frozen end-to-end, macro recall +0.032 [+0.009, +0.050] (hf2spr +0.111,
   spr2hf -0.007, hf2icbhi +0.012, spr2icbhi +0.012); minus fine-tuned end-to-end +0.029 [+0.005, +0.045] (+0.088, -0.034,
   +0.030, +0.030); accuracy +0.015 [-0.002, +0.035] and +0.015 [-0.005, +0.036]; sensitivity to abnormal +0.017 [-0.019, +0.046]
   and -0.023 [-0.059, +0.002]; specificity +0.037 and +0.070. Findings-only re-annotation: macro recall -0.008 and -0.011
   (n.s.), sensitivity -0.043 and -0.084, specificity +0.069 and +0.103. ECG, both steps retrained minus end-to-end CNN:
   accuracy -0.026 [-0.054, -0.000]; macro recall +0.005 (n.s.); sensitivity +0.054 [+0.031, +0.089], every direction positive;
   specificity -0.130 [-0.178, -0.094]. The ECG sensitivity gain is an operating-point difference (specificity falls more),
   not a win; it is consistent with Part 23's net-benefit reading.
2. posthoc/posthoc_fusion_e2e.py: a fixed rule with no fitted weights (the end-to-end probabilities were not saved): the
   pipeline consumer's label when its highest class probability is at least tau in {0.5,...,0.95}, else the end-to-end
   decision; also a three-way vote (ECG). Best gains in accuracy over the frozen-feature end-to-end: ECG tau 0.8 +0.016
   [+0.004, +0.027] (mit2sv -0.006); lung, findings re-annotated, tau 0.6 +0.010 [+0.005, +0.017]; lung, both re-annotated,
   tau 0.6 +0.013 [+0.006, +0.020]. Over the fine-tuned end-to-end: at most +0.006 (tau 0.6, both re-annotated); transferred
   pipeline + fine-tuned: negative at every tau below 0.9. The vote lost to the CNN in ECG (-0.045). The gains come from the
   directions in which the pipeline already matched the end-to-end model.
What enters the paper: ONE sentence in Results F (macro recall, both end-to-end models, children-to-adults exception,
labelled post hoc) through generated macros (paper_v17/numbers_posthoc_e2e.tex); the supplement records everything above
including the fusion rule's failure to improve on the fine-tuned model. The pre-registered W3/F1/F2/Z1/Z2 outcomes are unchanged.

## POST HOC entry 2026-10-25 ~17:05 -0400 (after every read; not pre-registered): the end-to-end model with a balanced objective
Test of the macro-recall reading above (is it the pipeline's discrimination or the end-to-end objective?). run_e2e_posthoc.py
(new; copied to the GPU desktop C:\Projects\PhaseChainV3 whose run_transfer.py, run_alloc.py, run_mca.py, hf_common.py and
pv3/data.py hash-match this copy) retrained the Part-16 clip classifier per (target, seed, outer group) with the same data,
splits, seeds and epochs, saving softmax probabilities, plus a class-balanced variant (cross-entropy weights = inverse class
shares of FIT_g, same seed). Launched 17:00 as a scheduled task, done 17:03 (75 files, ~1 s each; outputs copied to
artifacts/e2e_posthoc/). Replication: the plain retraining's argmax equals the frozen Part-16 decision on every row of every
file (agreement 1.000 in all 75), so the saved probabilities are those of the scored models. No frozen file was modified.
posthoc/posthoc_e2e_balanced.py (4,000 crossed replicates), four lung transfers, labelled recordings:
- balancing the end-to-end model: macro recall +0.023 [+0.008, +0.036] (hf2spr +0.083); accuracy -0.041 [-0.055, -0.030]
  (hf2spr -0.141); rare-class recall +0.120. Prior correction of the plain model's probabilities: macro recall +0.034, accuracy -0.032.
- fully re-annotated pipeline (W3), raw argmax, minus the balanced end-to-end: macro recall +0.009 [-0.014, +0.027] (n.s.);
  minus the prior-corrected plain model: -0.002 [-0.023, +0.017]. So most of the +0.032 macro-recall gap reported at 16:45 is
  the end-to-end objective, not the pipeline. The 16:45 sentence in Results F is REPLACED accordingly.
- pipeline at the same balanced operating point (its consumer probabilities divided by the FIT class shares): accuracy
  -0.007 [-0.020, +0.004] vs its own argmax (hf2spr -0.020), macro recall +0.020 [+0.009, +0.034]. Against the balanced
  end-to-end: accuracy +0.049 [+0.031, +0.070] (hf2spr +0.177, spr2hf -0.020, icbhi +0.021 x2); macro recall +0.029
  [+0.007, +0.048] (hf2spr +0.072, spr2hf -0.013, icbhi +0.029 x2). Against the prior-corrected plain model: accuracy +0.040
  [+0.018, +0.064], macro recall +0.018 [-0.003, +0.039]. Findings-only re-annotation (W2) at the balanced point vs the
  prior-corrected model: accuracy +0.032 [+0.011, +0.056], macro recall -0.012 [-0.034, +0.011].
Reading entered in the paper (one post hoc sentence in Results F, generated macros numbers_posthoc_e2e_bal.tex): the
end-to-end model's accuracy rests on the common class; balancing it costs 0.14 accuracy on children while the annotated
pipeline at the same balanced point loses 0.02 and leads the balanced model in both accuracy and macro recall pooled over
the four transfers, every direction but children to adults. Not retrained: the fine-tuned end-to-end model (probabilities
not saved) and the ECG CNN (the pipeline's accuracy is below it with INCART as target regardless).
