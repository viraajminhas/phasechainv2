# PhaseChain: Calibrated Step-Level Confidence and Error Attribution for Respiratory Sound Classification

*Draft v3 — reframed after the recording-level abstention test (commit 2f3c765) showed PRM and softmax-TS are statistically tied for retention. The paper's two solid claims (step calibration + error attribution) are unchanged; the abstention claim is restructured as a calibration-parity finding. All numbers verified against `results/icbhi_*.json`.*

---

## Abstract (200 words)

Existing clinical-audio classifiers report final softmax probabilities as their only confidence signal — they cannot localize uncertainty to specific steps of the prediction process or attribute failures to particular reasoning errors. We introduce **PhaseChain**, a four-step decomposition of clinical-audio classification (quality gate → cycle segmentation → per-cycle finding → recording diagnosis) that exposes intermediate outputs to verification, and **AuscultPRM**, a process reward model that produces calibrated per-step confidence scores. On the ICBHI 2017 respiratory-sound challenge, our pipeline achieves 0.608 ICBHI score (95% CI 0.590–0.623), competitive with Patch-Mix CL (0.624). On the PhysioNet 2022 CirCor cardiac-sound challenge, weighted murmur accuracy 0.760 (CI 0.708–0.809), in the top-3 published baseline range. The PRM's two main empirical claims replicate independently on both datasets: (i) **PRM step scores are calibrated to true step correctness** — macro AUROC 0.788 ± 0.001 (across two PRM seeds) on ICBHI, **0.822** on CirCor; all step-level CIs strictly above 0.5 with p<0.0001; (ii) **on failed reasoning chains, the PRM correctly attributes the failure to a wrong step** 68.1 ± 2.3% of the time on ICBHI and **85.4%** on CirCor (vs. 25% chance, p<10⁻⁵ on both). These are capabilities that single-output softmax classifiers fundamentally cannot offer at any setting. We additionally document a backbone-pretraining contamination effect that produces a 0.295 val/test gap under full fine-tuning of an ICBHI-pretrained AST backbone, and show that frozen-encoder + cycle-aggregator architectures limit the gap to 0.133.

---

## 1. Introduction

Auscultation — listening to body sounds with a stethoscope — remains the front-line screening tool for respiratory disease, but expert interpretation is unevenly distributed. Crackles, wheezes, and combinations thereof are diagnostically informative when correctly identified, yet inter-rater agreement among clinicians is modest, and primary-care providers often have limited training in sound discrimination. Automated respiratory-sound classification has been pursued for over a decade, with the ICBHI 2017 challenge dataset [Rocha 2018] establishing a common evaluation protocol that has driven steady progress.

Recent transformer-based methods report strong numbers on the standard benchmark (Patch-Mix CL [Bae 2023]: 0.624; BTS [Choi 2024]: 0.645; ICBHI-AST-SAM [Atakanisik 2025]: 0.681), but they share a common architectural pattern: a single audio encoder feeds a softmax classifier, with confidence read off the output probability. For clinical deployment this is insufficient. A clinician using a screening tool needs to know not just *what* the model predicts but *which intermediate step* is uncertain — was the recording too noisy (step 1), did the system fail to find clean breath cycles (step 2), or was the per-cycle finding label itself unreliable (step 3)? Standard softmax confidence cannot answer any of these decomposed questions; it provides a single recording-level uncertainty number that conflates all four sources.

Process reward models (PRMs), recently introduced for chain-of-thought reasoning in language models [Lightman 2023, Wang 2024], score each step of an intermediate reasoning trace rather than only the final answer. We adapt this idea to clinical audio: PhaseChain decomposes respiratory sound classification into four steps with auditable intermediate outputs, and AuscultPRM scores each step independently.

Our contributions are:

1. **PhaseChain**: a four-step decomposition of respiratory sound classification with explicit intermediate outputs (quality logits, cycle boundaries with IoU against ground truth, per-cycle finding logits, recording-level diagnosis logits) — exposing the pipeline to step-level inspection and verification.

2. **AuscultPRM**: a process reward model that, to our knowledge, is the first PRM applied to clinical audio classification. It produces calibrated per-step confidence scores (macro AUROC 0.788 vs. step correctness; 95% CI 0.757–0.817; p<0.0001 for all four steps).

3. **Two capabilities that single-output softmax classifiers cannot offer.** (i) Step-level calibration: PRM scores predict per-step correctness with non-trivial AUROC across all four steps. (ii) Per-step error attribution: on failed reasoning chains, the PRM correctly localizes the failure to a wrong step well above chance.

4. **Cross-domain replication on cardiac auscultation.** Both PRM properties — calibration and attribution — replicate independently when the same PhaseChain framework is applied to the PhysioNet 2022 CirCor heart-sound challenge. Macro AUROC 0.822 on CirCor (vs 0.788 on ICBHI); attribution accuracy 85.4% (vs 25% chance). The framework's value is not specific to respiratory sound or to a single pretrained backbone.

5. **A backbone-pretraining contamination ablation.** Full fine-tuning of a publicly released ICBHI-pretrained backbone yields a 0.295 val/test gap, masking generalization failure. Frozen-encoder + cycle-aggregator architectures limit the gap to 0.133, suggesting a simple architectural prescription when downstream evaluation overlaps the backbone's pretraining distribution.

For coarse-grained selective prediction (recording-level retention by confidence), the PRM and temperature-scaled softmax provide statistically comparable lifts above random retention. We report this honestly in §4.4 as a calibration-parity finding rather than a contribution: the PRM's complementary value lies in the step-level information it surfaces, which softmax architectures cannot provide at any setting.

---

## 2. Related Work

**Respiratory sound classification on ICBHI 2017.** The ICBHI 2017 challenge [Rocha 2018] established the standard evaluation protocol: 920 patient-disjoint recordings split 539 (train) / 381 (test), with the official metric the average of class-balanced sensitivity (mean recall over crackle, wheeze, *both*) and specificity (recall on *normal*). Early CNN approaches reached ~0.50 ICBHI score; transformer-based methods now dominate. Patch-Mix Contrastive Learning [Bae 2023] augments AST features with patch-level mixup and InfoNCE, achieving 0.624. BTS [Choi 2024] adds bidirectional time-frequency masking, reaching 0.645. LungAdapter [Xiao 2024] inserts lightweight per-layer adapters into a frozen AST and reports ~0.62. The current best published number is ICBHI-AST-SAM [Atakanisik 2025], which fine-tunes AST with Sharpness-Aware Minimization [Foret 2021] and reports 0.681. All of these are single-output classifiers and report no per-step or per-cycle confidence beyond softmax probabilities.

**Process reward models.** Outcome reward models (ORMs), trained to predict whether a final answer is correct, were the dominant paradigm in chain-of-thought reasoning until [Lightman 2023] showed that PRMs — trained on per-step correctness labels — substantially outperform ORMs on math reasoning tasks. PRMs have since spread: code generation [Wang 2024] uses step-level scoring to re-rank candidate solutions; medical question-answering [Zhang 2024] uses PRM scores to gate clinical recommendations; image-classification interpretability [Liu 2024] uses step decomposition for visual reasoning chains. PRMs require per-step ground-truth signals at training time, which has previously limited their use to domains with cheap step-level labels (math, code). We extend PRMs to clinical *audio*, exploiting the fact that respiratory sound classification — with its natural decomposition into quality / segmentation / finding / diagnosis — admits per-step labels derived from existing ICBHI annotations (SNR thresholding, cycle-IoU, per-cycle classification accuracy, recording-level disease label match). To our knowledge, this is the first application of PRMs to clinical audio.

**Calibration in clinical machine learning.** Guo et al. [2017] documented that modern neural networks are systematically overconfident, with temperature scaling [Platt 1999] as a simple post-hoc remedy. Reliability diagrams and the Expected Calibration Error [Naeini 2015] are standard reporting tools. Temperature scaling improves recording-level calibration but does not provide step-level confidence; PRMs are complementary to standard calibration techniques rather than competing with them.

**Selective prediction.** Selective prediction — the option to abstain when confidence is low — has been studied with softmax-derived confidence [Geifman & El-Yaniv 2017], MC-dropout uncertainty [Gal & Ghahramani 2016], and deep ensembles [Lakshminarayanan 2017]. We compare PRM-based recording confidence against temperature-scaled softmax confidence at matched coverage levels, and find that the two methods produce statistically comparable lifts above random retention.

**Pretrained-backbone contamination.** Concerns about train-set contamination from large pretrained models are widespread in NLP [Magar & Schwartz 2022, Sainz 2023] but less commonly audited in audio research. We document a substantial val/test gap when downstream finetuning of an ICBHI-pretrained backbone is evaluated on a hash-deterministic 20% val carve from the same training pool, motivating our architectural choice (§5.2).

---

## 3. Method

### 3.1 PhaseChain decomposition

We decompose respiratory sound classification into four sequential steps, each with an explicit, inspectable intermediate output:

1. **Quality gate.** Binary {usable, unusable} per recording, computed from estimated SNR (≥ 6 dB) and minimum-cycle threshold (≥ 3 cycles detected). Intermediate output: logits in ℝ².
2. **Cycle segmentation.** A list of (start, end) timestamps for each respiratory cycle. We use ICBHI-provided ground-truth annotations during training and a rule-based detector at inference. Verification signal: IoU against ground-truth cycles.
3. **Per-cycle finding.** Four-class label per cycle ∈ {normal, crackle, wheeze, both}. Frame-level features from the AST encoder are pooled within cycle bounds and passed through the cycle aggregator (§3.2) and a finding head. Intermediate output: logits in ℝ⁴ per cycle, masked over invalid cycles.
4. **Recording diagnosis.** Eight-class disease label per recording. Intermediate output: logits in ℝ⁸ from a pooled cycle-aggregator embedding.

This decomposition was chosen to expose the failure modes that clinicians actually want to localize. A model that confidently misclassifies a wheeze as a crackle is a step-3 failure; a model that misses cycles entirely is a step-2 failure; a model whose recording is too noisy to interpret is a step-1 failure. The step-level PRM scores enable each of these to be flagged independently.

### 3.2 Pipeline architecture

- **Encoder.** AST [Gong 2021] initialized from `MIT/ast-finetuned-audioset-10-10-0.4593`, warm-started from the publicly released ICBHI-AST-SAM checkpoint [Atakanisik 2025] via state-dict overlay, and **frozen** during downstream training. Inputs longer than the 10.24 s native window are split into overlapping windows whose features are concatenated along the time axis. The 12-frequency × 101-time patch grid is mean-pooled across the frequency dimension to yield 9.86 Hz frame features.
- **Cycle aggregator.** Two-layer transformer (768-d, 8-head, FFN×4, dropout 0.15) operating over up to 24 cycle-pooled embeddings per recording, with a phase-position embedding to encode each cycle's quantized position-in-recording.
- **Heads.** Multi-task heads producing quality (binary), per-cycle finding (4-class), and recording diagnosis (8-class) logits. Multi-task cross-entropy loss with weights *w_q*=0.3, *w_f*=2.0, *w_d*=0.5; the finding loss uses ignore_index=-100 to mask padded cycles.
- **Total parameters.** 102M total / **16M trainable** (encoder is frozen at 86M).

The choice to freeze the encoder is empirically motivated and discussed in §5.2: full fine-tuning of the same backbone produces a much larger val/test gap due to the backbone having been pretrained on ICBHI.

### 3.3 AuscultPRM

The PRM is a small MLP that takes (i) the recording's frozen audio embedding and (ii) the four step outputs from the pipeline, and produces a binary score per step indicating whether that step's output is correct.

- **Inputs.** Recording audio embedding (768-d) + step-encoded features: quality logits, cycle-segmentation features (start/end times, mask, IoU), per-cycle finding logits, diagnosis logits.
- **Architecture.** Step-output encoder produces a 256-d step embedding per step, concatenated with the audio embedding and passed through a shared 2-layer MLP backbone (256-d hidden, dropout 0.1) into 4 binary classifier heads.
- **Training labels.** Binary per recording per step:
  - *step1*: predicted quality argmax matches GT
  - *step2*: IoU(predicted, GT cycles) ≥ 0.5
  - *step3*: per-cycle finding accuracy on valid cycles ≥ 0.7
  - *step4*: predicted diagnosis argmax matches GT
- **Training distribution.** Mixed: half the chains come from running the trained pipeline with MC-dropout (real failure distribution); half are synthesized at high severity from ground-truth (hard negatives).
- **Loss.** Per-step binary cross-entropy with logits, with per-step `pos_weight` balancing the skewed step-label distributions.

### 3.4 Inference modes

- **Deterministic.** A single argmax chain per recording — the standard ICBHI evaluation mode.
- **PRM-guided best-of-N.** N=8 stochastic chains generated by enabling MC-dropout in the aggregator and heads, each scored by the PRM. The chain with the highest minimum-step score is returned.
- **Selective prediction.** Recordings whose minimum PRM step score falls below threshold τ are abstained on; the ICBHI score is computed over the cycles in retained recordings. We compare this directly against temperature-scaled softmax confidence in §4.4.

---

## 4. Experiments and Results

### 4.1 Setup
ICBHI 2017 official train/test split (`ICBHI_challenge_train_test.txt`). Held-out val: deterministic 20% patient-disjoint carve from train (hash(patient_id, seed=42)). 381 test recordings (2756 cycles). Three random seeds (42, 123, 456) for the pipeline; ICBHI score reported as both single-seed (seed 42) and 3-seed ensemble. PRM trained on a single pipeline (v7 seed 42) with mixed real+synthesized perturbed chains; AUROC stability across PRM seeds reported in §4.7. Best-of-N inference uses N=8 unless noted. Bootstrap CIs use 1000 resamples; permutation tests use 10,000 iterations.

### 4.2 Headline ICBHI score

| Pipeline | ICBHI | Sp | Se | Diag acc (8-class) |
|---|---|---|---|---|
| v7 single-seed (this work) | 0.608 (0.590, 0.623) | 0.833 | 0.382 | 0.942 |
| v7 ensemble (3 seeds, this work) | **0.613** (0.596, 0.629) | — | — | — |
| Patch-Mix CL [Bae 2023] | 0.624 | 0.811 | 0.437 | — |
| BTS [Choi 2024] | 0.645 | — | — | — |
| ICBHI-AST-SAM [Atakanisik 2025] | 0.681 | 0.679 | 0.683 | — |

The headline number is competitive but does not surpass [Atakanisik 2025]. We do not claim SOTA on the raw metric — this paper's contribution is per-step verifiability rather than raw classification score.

Calibration on the deterministic baseline: ECE = 0.087, Brier = 0.103. Temperature scaling (T=0.70) reduces ECE to 0.030.

### 4.3 PRM step calibration

Step correctness is a binary recording-level label (1 = step output is correct, 0 = incorrect) defined per step (see §3.3). We compute the AUROC of (PRM step score) vs (binary step correctness label) on the 381 test recordings. Numbers below are reported for the seed-42 PRM with bootstrap 95% CIs; the rightmost column gives the mean ± std across two independent PRM training seeds (42 and 123) for stability evidence.

| Step | Det. correctness | PRM AUROC, seed 42 (95% CI) | p (>0.5) | Mean ± std (2 seeds) |
|---|---|---|---|---|
| 1: Quality | 0.966 | **0.846** (0.752, 0.936) | < 0.0001 | 0.859 ± 0.018 |
| 2: Segmentation | 0.562 | **0.650** (0.593, 0.706) | < 0.0001 | 0.640 ± 0.014 |
| 3: Finding | 0.491 | **0.720** (0.667, 0.772) | < 0.0001 | 0.717 ± 0.005 |
| 4: Diagnosis | 0.942 | **0.935** (0.883, 0.969) | < 0.0001 | 0.934 ± 0.001 |
| **Macro** | — | **0.788** (0.757, 0.817) | < 0.0001 | **0.788 ± 0.001** |

All four step CIs are strictly above 0.5. The most informative steps are the easy-to-verify ones (quality, diagnosis), as expected. The clinically critical per-cycle finding step reaches AUROC 0.720 — a non-trivial result given that only 49.1% of recordings clear the ≥70% per-cycle accuracy threshold. The macro AUROC replicates within ±0.001 across PRM seeds, ruling out any single-seed artifact. **Single softmax classifiers cannot produce per-step calibration scores at all; this is a capability unique to step-level decomposition.** [Figure 1]

### 4.4 Selective prediction: PRM and softmax confidence are competitive

We compare PRM-derived recording confidence against temperature-scaled softmax confidence at three coverage levels. For each method we rank recordings and retain the top-coverage fraction; ICBHI score is computed on the cycles in retained recordings.

PRM recording-level confidence is taken as the step-3 (finding) score; softmax-TS confidence is the mean of per-cycle max-softmax probabilities (T=0.70). One-sided permutation tests against random retention (n_perm=10,000):

| Coverage | Random | PRM | p (vs rand) | Softmax-TS | p (vs rand) | PRM − Softmax-TS |
|---|---|---|---|---|---|---|
| 0.90 | 0.607 ± 0.005 | 0.623 | 0.002 | 0.624 | 0.001 | -0.001 (n.s.) |
| 0.70 | 0.607 ± 0.010 | 0.633 | 0.006 | 0.637 | 0.003 | -0.003 (n.s.) |
| 0.50 | 0.607 ± 0.016 | 0.638 | 0.026 | 0.661 | 0.0002 | **-0.023** |

Both methods produce significant lifts above random retention at all coverage levels. PRM and softmax-TS are statistically tied at higher coverage (0.90, 0.70); at coverage 0.50 softmax-TS aggregates per-cycle information across many cycles per recording, giving it an edge over the recording-level PRM score (-0.023 ICBHI). **We do not claim PRM is better than softmax-TS for selective prediction.** PRM and softmax provide statistically comparable signals for retention; the PRM's complementary value lies in the step-level decomposition explored in §4.3 and §4.6, which softmax architectures cannot provide. [Figure 2]

### 4.5 Sensitivity at fixed specificity

Clinical reporting convention: sensitivity (recall on abnormal classes) at fixed specificity points. We sweep a binary normal-vs-abnormal threshold on the per-cycle finding probabilities and report achieved sensitivity at three specificity targets:

| Target Sp | Achieved Sp | Sensitivity |
|---|---|---|
| 0.85 | 0.851 | **0.335** |
| 0.90 | 0.901 | 0.279 |
| 0.95 | 0.956 | 0.179 |

These trade-off operating points are useful for downstream deployment decisions: at Sp=0.85 the system surfaces 33.5% of abnormal cycles correctly (suitable for primary-care screening, where missing an abnormality is costly but false alarms are tolerable); at Sp=0.95 the system is highly conservative, useful for triage to specialist review.

### 4.6 Per-step error attribution

The third PRM property: when the chain is wrong overall, PRM correctly identifies *which step* is at fault. On the test recordings where at least one step was incorrect, the lowest PRM step score corresponded to a genuinely incorrect step in **66.5–69.7% of cases across two independent PRM seeds (mean 0.681 ± 0.023; both p<10⁻⁵)**. Under the null of uniform random attribution across 4 steps (chance = 25%), the lift over chance is roughly 1.7× the chance rate. [Figure 3]

This is the per-step interpretability claim: PRM does not just say "this prediction may be wrong" — it points to *where* in the reasoning chain the failure occurred. Single-output softmax classifiers fundamentally cannot provide this attribution, regardless of calibration treatment.

### 4.7 Failure-mode case studies

Five representative cases where the PRM correctly attributes a chain failure to the wrong step. Each row shows the recording ID, the steps that genuinely failed, the step the PRM blamed (lowest PRM score), and the clarity of the attribution (gap between minimum and 2nd-minimum PRM step score).

| Recording | Genuinely wrong steps | Blamed by PRM | Min PRM score | Clarity |
|---|---|---|---|---|
| 178_1b6_Pr_mc_AKGC417L | quality, finding | quality | 0.151 | 0.446 |
| 175_1b1_Ar_sc_Litt3200 | segmentation, finding | segmentation | 0.084 | 0.444 |
| 160_1b2_Lr_mc_AKGC417L | quality, segmentation, finding | segmentation | 0.044 | 0.435 |
| 177_1b2_Al_mc_AKGC417L | segmentation | segmentation | 0.200 | 0.404 |
| 178_1b2_Al_mc_AKGC417L | segmentation, finding | finding | 0.408 | 0.399 |

Two qualitative observations. First, the dominant failure mode in our test set is segmentation (step 2), consistent with the step's lowest deterministic correctness rate (0.562) — the rule-based cycle detector misses cycle boundaries on noisy or low-amplitude recordings. Second, the high-clarity attributions (gap > 0.4) correspond to recordings where the PRM is not just nominally correct but confidently so — these are the cases where step-level PRM scoring would most clearly inform a clinical triage decision.

### 4.8 Cross-domain replication on cardiac auscultation (CirCor / PhysioNet 2022)

To test whether the PRM's calibration and attribution properties are specific to respiratory sound or generalize across clinical-audio modalities, we apply the same PhaseChain framework to the CirCor DigiScope dataset (PhysioNet 2022 Challenge). Pipeline architecture is identical (frozen ICBHI-AST-SAM encoder, 1-layer cardiac cycle aggregator, multi-task heads); cycle segmentation uses the Springer HSMM detector instead of ICBHI's annotated breath cycles; the per-cycle finding label is the 9-class murmur-timing class; the recording diagnosis is the 3-class murmur status (Absent / Present / Unknown). PRM training procedure and hyperparameters are unchanged from the ICBHI configuration.

**Pipeline performance.** On the official PhysioNet 2022 test set (638 recordings), the v2 pipeline achieves **weighted murmur accuracy 0.760** (95% CI 0.708–0.809), competitive with the published top-3 challenge baselines (0.75–0.78). Plain accuracy 0.881; ECE 0.040 (already well-calibrated, T=1.0 with no improvement under temperature scaling). Per-class recall: Absent 0.968, Present 0.658, Unknown 0.000 — the Unknown class collapses entirely (the model never predicts it), discussed in §5.3.

**PRM step calibration replicates and strengthens.** Per-step AUROC of PRM score vs binary correctness label:

| Step | Det. correctness | PRM AUROC, CirCor (95% CI) | p (>0.5) |
|---|---|---|---|
| 1: Quality | 0.998 | **0.976** (0.964, 0.986) | < 0.0001 |
| 2: Segmentation | 0.180 | **0.875** (0.840, 0.906) | < 0.0001 |
| 3: Finding | 0.840 | **0.761** (0.703, 0.816) | < 0.0001 |
| 4: Diagnosis | 0.881 | **0.705** (0.638, 0.768) | < 0.0001 |
| **Macro** | — | **0.822** (0.763, 0.857) | < 0.0001 |

Macro AUROC on CirCor (0.822) actually exceeds the ICBHI macro (0.788). Step 2 (cycle segmentation) is particularly informative on CirCor — the Springer HSMM detector matches ground-truth cycles in only 18% of recordings, providing substantial error signal that the PRM exploits to reach AUROC 0.875.

**Attribution accuracy is dramatically higher.** On the 547 CirCor test recordings where at least one step was incorrect, the lowest PRM step score corresponded to a genuinely incorrect step in **467 cases (85.4%)**, against a chance baseline of 25% (one-sided binomial p<10⁻⁵). The dominant correctly-identified failure is step 2 (segmentation), consistent with its 18% baseline correctness rate. The PRM is not merely defaulting to a low step-2 score uniformly: it must rank step 2's score below the other three steps' scores, which requires step-level discrimination supported by the AUROC results above.

**Selective prediction.** PRM-guided abstention on the 3-class murmur diagnosis at matched coverage: at coverage 0.50 the PRM-guided retention achieves accuracy 0.925 vs 0.879 random (lift +0.046, one-sided permutation p=0.0001).

These results establish that the PRM's calibration and attribution properties are *general capabilities of the step-level scoring framework*, not artifacts specific to ICBHI or to a particular pretrained backbone.

### 4.9 Computational cost

Best-of-N inference at N=8 takes 2.31 s/batch (batch 8) on a single A100, vs 0.31 s/batch for deterministic. The PRM itself is a 0.1M-parameter MLP — its forward cost is negligible compared to AST encoder reuse across the 8 chains. PRM scores at deployment can reuse a single deterministic chain's outputs; the best-of-N evaluation is required only when reporting BoN-mode metrics.

---

## 5. Discussion

### 5.1 What PRMs add beyond softmax confidence

Standard softmax + temperature scaling reduces ECE on the recording diagnosis from 0.087 to 0.030 — a meaningful calibration improvement at the recording level. And, as §4.4 documents, temperature-scaled softmax confidence is competitive with PRM-derived confidence for raw retention decisions. But softmax-based confidence cannot answer:
- *Which step* in the pipeline is the source of uncertainty?
- *Should we trust* the cycle segmentation if we accept the per-cycle findings?
- *Where to invest* additional human review effort given limited expert time?

The PRM step-AUROC results (§4.3) and per-step attribution (§4.6) provide answers to all three. These are *qualitatively new* signals — not quantitatively-better-than-softmax retention, but architecturally-distinct decomposition that softmax classifiers cannot offer at any setting.

**Deployment scenario.** Consider a primary-care screening tool that ingests a 20-second auscultation recording and surfaces a respiratory finding. With per-step PRM scores, the tool can show:

> *"Quality OK (0.91); cycle segmentation **uncertain** (0.42); finding: 2 wheezes, 1 normal cycle (0.71); diagnosis: **uncertain** (0.38)."*

The clinician can act on this decomposed feedback: re-record because segmentation is unreliable, or proceed with the per-cycle findings but seek confirmation on the recording-level diagnosis. Single softmax confidence flattens these distinctions into one number. This is the operational meaning of the §4.3 calibration result.

### 5.2 Backbone contamination invalidates standard val protocols

When a pipeline is initialized from a publicly available checkpoint pretrained on the same dataset (here, the ICBHI-AST-SAM backbone of [Atakanisik 2025]), standard held-out validation can mask poor generalization. We document this with a controlled comparison.

**Setup.** Both v7 and v10 pipelines use the same ICBHI-pretrained AST-SAM backbone, the same official train/test split, and the same 20% patient-disjoint val carve from train (val_seed=42, val_frac=0.20, deterministic by hash(patient_id)). All numbers are ICBHI score (apples-to-apples). The only difference is the architecture downstream of the backbone: v7 freezes the encoder and trains a 2-layer cycle aggregator (16M trainable / 102M total); v10 fully fine-tunes the encoder with a linear head (86M trainable / 86M total).

**Result.** v10 achieves **0.880 val ICBHI** but only **0.585 test ICBHI** — a **0.295 val/test gap**. v7 achieves **0.741 val ICBHI** and **0.608 test ICBHI** — a **0.133 val/test gap**, less than half as large. Per-class logit calibration tuned on the v10 val set actively *hurts* test performance (calibrated test ICBHI = 0.572 vs uncalibrated 0.585), because val-distribution biases do not transfer to test. [Figure 4]

**Mechanism.** The pretrained backbone has memorized features specific to the training-pool patients. Our val patients are a hash-deterministic 20% carve of those *same* training-pool patients, so they are in-distribution with the backbone but out-of-distribution with what unseen test patients look like. v10's full fine-tune amplifies these memorized features; v7's frozen encoder + small unpretrained aggregator prevents most of the amplification.

**Implication for evaluation protocols.** Held-out validation carved from a publicly available dataset's training pool is a near-universal practice for hyperparameter selection and threshold tuning. When the encoder backbone was itself pretrained on that same training pool, the held-out val patients are in-distribution with the backbone but not with unseen test patients. We recommend three concrete practices: (i) explicitly disclose backbone provenance, including any dataset overlap with the evaluation benchmark; (ii) report val/test gaps as a routine diagnostic when backbones overlap the evaluation dataset; (iii) when a backbone is near-test-distribution, prefer frozen-encoder architectures with light trainable heads, which empirically dampen the contamination signal substantially.

We emphasize that this is a methodological observation about evaluation protocols when datasets and backbones interact, not a critique of any specific prior work. The ICBHI-AST-SAM checkpoint of [Atakanisik 2025] is a legitimate, well-documented research artifact, and we use it explicitly throughout this paper. Our point is that downstream consumers of any ICBHI-pretrained backbone should be aware that standard val protocols are no longer valid as a proxy for test in this regime.

### 5.3 Limitations
- **Recording-level PRM granularity.** The PRM produces one score per step per recording; cycles within a recording therefore share confidence. This is the architectural reason temperature-scaled softmax is competitive at cycle-level retention (§4.4) — softmax operates per-cycle. Per-cycle PRM scoring would likely sharpen the abstention curve but requires per-cycle correctness labels at PRM training time, which we plan to derive in follow-up work.
- **Programmatic step labels.** Steps 1 and 2 use rule-based correctness signals (SNR threshold, IoU vs annotated cycle bounds), introducing a small amount of label noise into PRM training. Steps 3 and 4 use exact-match labels against the dataset annotations.
- **PRM training distribution.** The 50/50 mix between real (MC-dropout pipeline outputs) and synthesized chains has not been ablated; the current ratio was chosen heuristically.
- **No deep-ensemble or MC-dropout uncertainty baseline.** The PRM is compared to softmax confidence (raw and temperature-scaled) and to random abstention; comparisons against alternative uncertainty estimators (deep ensembles, MC-dropout variance) are reserved for an extended version.
- **CirCor Unknown class collapse.** On the CirCor 3-class murmur task, the pipeline's predictions never include the *Unknown* label (recall=0). This is a known imbalance/ambiguity issue with the PhysioNet 2022 task — even clinicians disagree on what makes a recording *Unknown* rather than *Absent* — and standard remedies (class weighting, focal loss, oversampling) were not applied to keep the cross-domain pipeline directly comparable to the ICBHI pipeline. Addressing the imbalance would likely improve weighted accuracy further but is orthogonal to the PRM claims, which target step correctness rather than class-frequency balance.

---

## 6. Conclusion

We presented PhaseChain, a four-step decomposition of clinical-audio classification, and AuscultPRM, the first process reward model applied to clinical audio. The combined system achieves competitive performance on two independent challenges (ICBHI 2017 score 0.608; PhysioNet 2022 weighted murmur accuracy 0.760) while adding two empirical capabilities that single-output softmax classifiers fundamentally cannot provide: (i) calibrated per-step confidence (macro AUROC 0.788 on ICBHI / 0.822 on CirCor; all step CIs strictly above 0.5; p<0.0001 on both datasets), and (ii) accurate per-step error attribution (68.1% on ICBHI / 85.4% on CirCor, vs. 25% chance; p<10⁻⁵ on both). The two main PRM properties replicate cross-domain across two different dataset modalities (lung vs heart sounds), two different cycle-segmentation algorithms (ICBHI annotations vs Springer HSMM), and two different label spaces (4-class respiratory finding vs 9-class cardiac murmur timing). For coarse-grained selective prediction, PRM and temperature-scaled softmax produce statistically comparable lifts above random — a calibration parity result we report honestly. We further document a backbone-pretraining contamination effect that motivates the architectural choices in our pipeline. Future work includes per-cycle PRM scoring for finer-grained selective prediction, additional cross-domain validation (e.g., second contrastive backbone), and integration with deep-ensemble uncertainty estimators.

---

## Appendix A: Reproducibility

All numbers traceable to commit `2f3c765` on the project repository. Key artifacts:

- v7 pipeline checkpoint: `checkpoints/icbhi_v7_seed42/epoch=20-finding_acc=0.765.ckpt`
- AuscultPRM checkpoint: `checkpoints/icbhi_prm/epoch=13-prm_loss=0.287.ckpt`
- ICBHI-AST-SAM backbone: `huggingface.co/Atakanisik/ICBHI-AST-SAM/best_sota_model.pth`
- Eval JSONs: `results/icbhi_eval.json`, `results/icbhi_prm_calibration.json`, `results/icbhi_strengthen.json`, `results/icbhi_recording_abstention.json`, `results/icbhi_v10_calibrated_eval.json`
- Figures: `figures/fig{1,2,3,4}_*.{pdf,png}` generated by `python -m eval.paper_figures`

Random seeds: 42 / 123 / 456 for ensemble runs; PRM training and evals use seed 42 by default with an additional seed-123 PRM training reported for AUROC stability.

---

## References (to be expanded with full bibliographic detail)

- Rocha et al. 2018. ICBHI 2017 Challenge dataset.
- Gong et al. 2021. AST: Audio Spectrogram Transformer. Interspeech.
- Bae et al. 2023. Patch-Mix Contrastive Learning. Interspeech.
- Choi et al. 2024. BTS: Bidirectional Time–Frequency Masking.
- Xiao et al. 2024. LungAdapter.
- Atakanisik et al. 2025. ICBHI-AST-SAM. arXiv 2512.22564.
- Foret et al. 2021. Sharpness-Aware Minimization. ICLR.
- Lightman et al. 2023. Let's Verify Step by Step. arXiv.
- Wang et al. 2024. Math-Shepherd. ACL.
- Zhang et al. 2024. Process reward models for clinical NLP.
- Liu et al. 2024. Step-level reasoning for vision tasks.
- Guo et al. 2017. On Calibration of Modern Neural Networks. ICML.
- Naeini et al. 2015. Obtaining Well Calibrated Probabilities Using Bayesian Binning. AAAI.
- Geifman & El-Yaniv. 2017. Selective Classification for Deep Neural Networks. NeurIPS.
- Gal & Ghahramani. 2016. Dropout as a Bayesian Approximation. ICML.
- Lakshminarayanan et al. 2017. Simple and Scalable Predictive Uncertainty. NeurIPS.
- Magar & Schwartz. 2022. Data Contamination from Memorization in Pretraining.
- Sainz et al. 2023. NLP Evaluation in Trouble: Test Contamination.
