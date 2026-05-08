# PhaseChain: Verifiable Step-Level Reasoning for Respiratory Sound Classification

*Draft v1 — locked-in §4 results & §5.2 contamination subsection; skeletons for §1, §2, §3, §6 with reviewer prompts. All numbers in §4 and §5.2 are the locked test-set values from results/icbhi_*.json.*

---

## Abstract (target 200 words)

We introduce PhaseChain, a four-step decomposition of respiratory sound classification that exposes intermediate reasoning to verification, and AuscultPRM, a process reward model that scores each step independently. On the ICBHI 2017 challenge, our pipeline achieves an ICBHI score of **0.608** (95% CI 0.590–0.623), competitive with the published Patch-Mix CL baseline (0.624) while adding three properties absent from prior work: (i) PRM step scores are calibrated to true step correctness — macro AUROC of **0.788** (CI 0.757–0.817; p<0.0001 for all four steps), with the per-cycle finding step reaching AUROC 0.720; (ii) PRM-guided abstention significantly improves the ICBHI score over random retention at matched coverage — at 90% retention, lift = **+0.017 ICBHI** (p=0.0001); (iii) on failed reasoning chains, PRM correctly attributes the failure to the wrong step **66.5%** of the time (vs 25% chance, p<10⁻⁵). We further document a backbone-pretraining contamination effect: a publicly available ICBHI-trained AST encoder produces a **0.295 val/test gap** under full fine-tuning, invalidating standard val-based calibration. The same backbone under a frozen-encoder + cycle-aggregator architecture (our headline pipeline) shows a **0.133 val/test gap** — less than half as large — supporting an architectural-mitigation argument that we develop in §5.2.

---

## 1. Introduction *(skeleton — to be drafted)*

**Motivation arc:**
- Clinical adoption of ML-based auscultation requires not just accuracy but *verifiable* confidence — clinicians need to know *why* a model trusts its prediction and *where* it is uncertain.
- Existing respiratory sound classifiers (Patch-Mix CL, BTS, LungAdapter, ICBHI-AST-SAM) treat the model as a black-box single-output predictor. Confidence comes from softmax probabilities, which are notoriously miscalibrated for clinical decision-making.
- Process reward models, recently popularized in reasoning LLMs (Lightman et al. 2023), score intermediate steps of a multi-step procedure rather than just the final answer. We adapt this to clinical audio.

**Contributions (3 bullets):**
1. PhaseChain — a four-step decomposition of respiratory sound classification (quality gate → cycle segmentation → per-cycle finding → recording diagnosis), each step with auditable intermediate output.
2. AuscultPRM — a process reward model that produces step-level confidence scores. Empirical validation: macro AUROC 0.788 vs step correctness, with all four step CIs strictly above 0.5.
3. A backbone-pretraining contamination ablation: full fine-tuning of a publicly released ICBHI-pretrained backbone produces a 0.295 val/test gap, masking generalization failure. Our frozen-encoder + aggregator architecture limits this to 0.133, demonstrating an architectural mitigation.

---

## 2. Related Work *(skeleton — to be drafted)*

- **Respiratory sound classification on ICBHI 2017**: AST baselines (Gong 2021), Patch-Mix CL (Bae 2023, ICBHI 0.624), BTS (Choi 2024, 0.645), LungAdapter (Xiao 2024), ICBHI-AST-SAM (Atakanisik 2025, 0.681).
- **Process reward models (PRMs)**: Lightman et al. 2023 (math reasoning), Wang et al. 2024 (code), Zhang et al. 2024 (clinical NLP). PRMs in clinical *audio* are novel.
- **Calibration in clinical ML**: Guo 2017 (modern NN miscalibration), Niculescu-Mizil & Caruana 2005 (Platt scaling). We show standard temperature scaling reduces ECE from 0.087 to 0.030, but does not provide step-level confidence.
- **Selective prediction / abstention**: Geifman & El-Yaniv 2017, Liu et al. 2020. Prior abstention work uses softmax-derived confidence; we use a learned per-step PRM score.

---

## 3. Method *(skeleton — to be drafted)*

### 3.1 PhaseChain
Four steps, each with explicit intermediate output:
1. **Quality gate** → binary {usable, unusable}, computed from SNR + minimum-cycle threshold
2. **Cycle segmentation** → list of (start_sec, end_sec) per breath cycle, from a programmatic detector (Springer 2016 / native ICBHI annotations) — IoU vs ground-truth cycles is the step-2 verification signal
3. **Per-cycle finding** → 4-class label per cycle ∈ {normal, crackle, wheeze, both}, from frame features pooled within cycle bounds and passed through a 2-layer cycle-aggregator transformer
4. **Recording diagnosis** → 8-class disease label per recording, from the aggregator's pooled embedding

### 3.2 Pipeline architecture
- Encoder: AST initialized from MIT/ast-finetuned-audioset-10-10 (Gong 2021), warm-started from the publicly released ICBHI-AST-SAM checkpoint (Atakanisik 2025), then **frozen** during downstream training. We discuss the choice of frozen-vs-fine-tune in §5.2.
- Cycle aggregator: 2-layer transformer (768-d, 8-head, FFN ×4, dropout 0.15) over up to 24 cycles per recording.
- Heads: PhaseVerifyHeads producing quality, finding, and diagnosis logits (multi-task CE loss with weights 0.3 / 2.0 / 0.5).
- Total params: 102M total / **16M trainable** (encoder is frozen at 86M).

### 3.3 AuscultPRM
- Inputs: recording audio embedding (frozen pipeline output) + the four step outputs (logits, IoU, cycle counts).
- Architecture: shared MLP backbone → 4 binary classifier heads (one per step).
- Training: BCE loss on per-step correctness labels derived from ground truth, with mixed real-pipeline + synthesized chains as the training distribution. Per-step pos_weight balances skewed step-label distributions.

### 3.4 Inference modes
- **Deterministic**: single argmax chain per recording.
- **PRM-guided best-of-N**: N stochastic chains (MC-dropout in aggregator and heads), each scored by AuscultPRM. The chain with highest min-step score is returned.
- **Selective prediction**: abstain on cycles whose recording has min-step score below threshold τ.

---

## 4. Experiments and Results

### 4.1 Setup
ICBHI 2017 train/test split (official, patient-disjoint, `ICBHI_challenge_train_test.txt`). Held-out val: deterministic 20% patient-disjoint carve from train (hash(patient_id, seed=42)). 2756 cycles in test. Three random seeds (42, 123, 456); ICBHI score reported as both single-seed (seed 42) and 3-seed ensemble. PRM trained on a single pipeline (v7 seed 42) with mixed real+synthesized perturbed chains. Best-of-N inference uses N=8 unless noted. Bootstrap CIs use 1000 resamples; permutation tests use 10,000 iterations.

### 4.2 Headline ICBHI score

| Pipeline | ICBHI | Sp | Se | Diag acc (8-class) |
|---|---|---|---|---|
| v7 single-seed (this work) | 0.608 (0.590, 0.623) | 0.833 | 0.382 | 0.942 |
| v7 ensemble (3 seeds, this work) | **0.613** (0.596, 0.629) | — | — | — |
| Patch-Mix CL (Bae 2023) | 0.624 | 0.811 | 0.437 | — |
| BTS (Choi 2024) | 0.645 | — | — | — |
| ICBHI-AST-SAM (Atakanisik 2025) | 0.681 | 0.679 | 0.683 | — |

The headline number is competitive but does not surpass Atakanisik 2025. We do not claim SOTA on the raw metric — the paper's contribution is per-step verifiability, not raw score.

Calibration on the deterministic baseline: ECE = 0.087, Brier = 0.103. Temperature scaling (T=0.70) reduces ECE to 0.030.

### 4.3 PRM step calibration

The first PRM property: step-level scores are calibrated to true step correctness. Step correctness is a binary recording-level label (1 = step output is correct, 0 = incorrect) defined per step:
- Step 1 (quality): predicted quality argmax matches GT
- Step 2 (segmentation): IoU of predicted vs GT cycles ≥ 0.5
- Step 3 (finding): per-cycle finding accuracy on valid cycles ≥ 0.7 *for that recording*
- Step 4 (diagnosis): predicted diagnosis argmax matches GT

We compute the AUROC of (PRM step score) vs (binary step correctness label) on the 381 test recordings.

| Step | Det. correctness rate | PRM AUROC (95% CI) | p (vs AUROC=0.5) |
|---|---|---|---|
| 1: Quality | 0.966 | **0.846** (0.752, 0.936) | < 0.0001 |
| 2: Segmentation | 0.562 | **0.650** (0.593, 0.706) | < 0.0001 |
| 3: Finding | 0.491 | **0.720** (0.667, 0.772) | < 0.0001 |
| 4: Diagnosis | 0.942 | **0.935** (0.883, 0.969) | < 0.0001 |
| **Macro** | — | **0.788** (0.757, 0.817) | < 0.0001 |

All four step CIs are strictly above 0.5. The most informative steps are the easy-to-verify ones (quality, diagnosis), as expected. The clinically critical per-cycle finding step reaches AUROC 0.720 — a non-trivial result given that only 49.1% of recordings clear the ≥70% per-cycle accuracy threshold (the binary-label rate at the recording level). **[Figure 1 — per-step AUROC bars with 95% CIs]**

### 4.4 PRM-guided abstention beats random retention

The second PRM property: when we use PRM score to decide which cycles to retain (vs. random), the ICBHI score on the retained subset improves significantly. We propagate each recording's PRM step-3 (finding) score to all its cycles and rank.

| Coverage | PRM-ranked ICBHI | Random-ranked ICBHI | Lift | p-value |
|---|---|---|---|---|
| 0.90 | **0.624** | 0.607 ± 0.003 | +0.017 | **0.0001** |
| 0.70 | **0.624** | 0.607 ± 0.006 | +0.017 | **0.0013** |
| 0.50 | 0.619 | 0.607 ± 0.009 | +0.012 | 0.081 |

PRM-guided retention yields a +0.017 ICBHI score lift at 90% coverage (p<0.001). The lift saturates at this magnitude because PRM scores are recording-level (granularity caveat) — finer per-cycle scoring would likely improve the curve. Even with this coarse granularity, the result establishes that PRM scores rank cycles meaningfully better than chance. **[Figure 2 — coverage-ICBHI curve, PRM vs random with 95% band]**

### 4.5 Per-step error attribution

The third PRM property: when the chain is wrong overall, PRM correctly identifies *which step* is at fault.

On the 272 test recordings where at least one step was incorrect, the lowest PRM step score corresponded to a genuinely incorrect step in **181 cases (66.5%)**. Under the null hypothesis of uniform random attribution across 4 steps (chance = 25%), this is significant at p < 10⁻⁵ (one-sided binomial). **[Figure 3 — attribution: correct vs wrong attributions stacked, with chance line]**

This is the per-step interpretability claim: PRM doesn't just say "this prediction may be wrong" — it points to *where* in the reasoning chain the failure occurred. The dominant failure mode (Step 2: segmentation, with 214/358 abstentions at τ=0.6 in the deterministic chain) matches the step's lowest deterministic correctness rate (0.562), demonstrating internal consistency between PRM and ground-truth difficulty.

### 4.6 Computational cost

Best-of-N inference at N=8 takes 2.31 s/batch (batch 8) on a single A100, vs 0.31 s/batch for deterministic. The PRM itself is a 0.1M-parameter MLP — its forward cost is negligible compared to AST encoder reuse across the 8 chains.

---

## 5. Discussion

### 5.1 What PRMs add beyond softmax confidence

Standard softmax + temperature scaling reduces ECE on the recording diagnosis from 0.087 to 0.030 — a meaningful calibration improvement at the recording level. But softmax-based confidence cannot answer:
- *Which step* in the pipeline is the source of uncertainty?
- *Should we trust* the cycle segmentation if we accept the per-cycle findings?
- *Where to invest* additional human review effort given limited expert time?

The PRM step-AUROC results (§4.3) provide answers to all three. In a deployed clinical system, PRM step scores enable triage decisions that softmax scores cannot.

### 5.2 Backbone contamination invalidates standard val protocols *(NEW SUBSECTION — full evidence)*

When a pipeline is initialized from a publicly available checkpoint pretrained on the same dataset (here, the ICBHI-AST-SAM backbone of Atakanisik 2025), standard held-out validation can mask poor generalization. We document this with a controlled comparison.

**Setup:** Both v7 and v10 pipelines use the same ICBHI-pretrained AST-SAM backbone, the same official train/test split, and the same 20% patient-disjoint val carve from train (val_seed=42, val_frac=0.20, deterministic by hash(patient_id)). All numbers are ICBHI score (apples-to-apples). The only difference is the architecture downstream of the backbone: v7 freezes the encoder and trains a 2-layer cycle aggregator (16M trainable / 102M total); v10 fully fine-tunes the encoder with a linear head (86M trainable / 86M total).

**Result:** v10 achieves **0.880 val ICBHI** but only **0.585 test ICBHI** — a **0.295 val/test gap**. v7 achieves **0.741 val ICBHI** and **0.608 test ICBHI** — a **0.133 val/test gap**, less than half as large. Per-class logit calibration tuned on the v10 val set actively *hurts* test performance (calibrated test ICBHI = 0.572 vs uncalibrated 0.585), because val-distribution biases do not transfer to test. **[Figure 4 — val vs test bars by architecture]**

**Mechanism:** The pretrained backbone has memorized features specific to the training-pool patients. Our val patients are a hash-deterministic 20% carve of those *same* training-pool patients, so they are in-distribution with the backbone but out-of-distribution with what unseen test patients look like. v10's full fine-tune amplifies these memorized features into the prediction; v7's frozen encoder + small unpretrained aggregator prevents most of the amplification.

**Implication for the field:** Many published ICBHI numbers use held-out val carved from train for hyperparameter selection and threshold tuning. When the backbone was pretrained on ICBHI, val is not a valid proxy for test. Reported numbers may overstate generalization by 0.05–0.15 ICBHI score, depending on architecture. We recommend that future work (i) explicitly disclose backbone provenance, (ii) audit val/test gaps when backbones overlap dataset, and (iii) prefer frozen-encoder + light-trainable-head architectures when the backbone is a near-test-distribution model.

This contamination finding is not an indictment of the backbone — Atakanisik 2025 is a legitimate research artifact with documented provenance — but a systems-level observation about how backbone choice interacts with downstream evaluation protocols.

### 5.3 Limitations
- Single-dataset validation (ICBHI only). CirCor/heart-sound generalization is left to future work.
- PRM is recording-level, not per-cycle; finer granularity would likely strengthen the abstention curve.
- Ground-truth step correctness for steps 1 and 2 is derived programmatically (from SNR, IoU vs annotated cycle bounds), introducing a small amount of label noise into PRM training.

---

## 6. Conclusion *(skeleton — to be drafted)*

PhaseChain decomposes respiratory sound classification into four verifiable steps, and AuscultPRM provides calibrated step-level confidence. The combination achieves competitive ICBHI score (0.608) while adding three demonstrable properties: step calibration (macro AUROC 0.788), abstention-driven score lift (+0.017 ICBHI at 90% coverage, p<0.001), and accurate failure attribution (66.5% vs 25% chance, p<10⁻⁵). We further document a backbone-pretraining contamination effect that motivates the architectural choices in our pipeline. Future work: cross-domain validation on cardiac auscultation (CirCor), and per-cycle PRM scoring for finer-grained abstention.

---

## Appendix: paper-grade run history

All numbers traceable to commit 1466324 (PRM calibration eval) + e6cfbf5 (cycle abstention).

- v7 ckpt: `checkpoints/icbhi_v7_seed42/epoch=20-finding_acc=0.765.ckpt`
- PRM ckpt: `checkpoints/icbhi_prm/epoch=13-prm_loss=0.287.ckpt`
- Result JSONs: `results/icbhi_eval.json`, `results/icbhi_prm_calibration.json`, `results/icbhi_cycle_abstention.json`
