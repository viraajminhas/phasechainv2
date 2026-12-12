# PhaseChain: Step-Level Attribution and Matched Training for Auscultation and ECG Pipelines

Viraaj Minhas, Green Level High School, Cary, North Carolina. IEEE BIBM 2026 Undergraduate and High School Symposium (paper B1188; poster 3 December 2026, Dallas).

This repository holds everything behind the paper: the code, the pre-registrations, the scored summaries of every experiment, the paper and supplement sources, and the poster.

## What the paper shows

A clinical pipeline's downstream model (the consumer) is usually trained on annotated inputs and debugged by ceiling analysis, which swaps one step's output for its annotation while the consumer stays fixed. Both habits are biased by what the consumer was trained on. The textbook credit of a step is a lower bound on the true value of annotating it, the annotation-trained credit an upper bound, and the gap between them is exactly what retraining the consumer buys. In the simplest case both errors are set by one number, the step's reliability (regression dilution). PhaseChain trains each consumer, and credits each step, on what its upstream actually produces. Twenty-three pre-registered experiments on seven public datasets (lung sounds: SPRSound, HF_Lung_V1, ICBHI 2017, CirCor; ECG: MIT-BIH Arrhythmia, MIT-BIH Supraventricular Arrhythmia, INCART); every pre-registered test is listed in the supplement with its outcome.

## Layout

| Path | Contents |
|---|---|
| `paper_v17/` | Camera-ready sources (`main.tex`), supplement (`supplement.tex`), poster (`poster.tex`), the figures, and the number macros generated from the scored summaries (`numbers_*.tex`) |
| `docs/PREREGISTRATION.md` | The frozen pre-registration of every part, with code hashes, constants hashes, timestamps, rehearsal results, honest outcome statements written in advance, disclosures, and the log of each single read |
| `docs/prereg_part*.txt` | The frozen text of Parts 3, 4 and 6 to 23 |
| `artifacts/part*/` | The scored summary of each part (`part*_summary.json`), its scorecard and its `SCORED.marker` |
| `artifacts/final/` | The summaries of the early parts, which `scoring/make_scorecard.py` combines with the later scorecards into the paper's totals |
| `experiments/` | The runner of each part (`run_*.py`), the data builders, probes and shared helpers |
| `protocol/` | The pre-registration machinery: freeze scripts (`freeze_part*.py`), gates (`part*_gate.py`) and rehearsals (`make_part*_rehearsal.py`) |
| `scoring/` | The scorer of each part (`score_part*.py`), run once, and `make_scorecard.py` |
| `paper_build/` | Figure, table and number-macro scripts (`make_*.py`, `fig_style.py`), drawn from the scored summaries with no new computation |
| `scripts/` | The batch and shell runners used on the GPU machine |
| `pv3/`, `ecg/` | Lung-sound loaders, classifiers, verifiers and the chain; ECG preparation and models |
| `tests/` | CPU unit tests on synthetic tensors (`python -m pytest tests/`) |

Run every script from the repository root, for example `python experiments/run_p19.py`; each script adds the script folders to its import path in its first lines.

## How the pre-registration works

Each experiment (a part) was frozen before its outcome data were read: hypotheses in a fixed test order, margins, constants, a sha256 code hash over the part's scripts, and a fingerprint of its input artifacts, all written into `docs/PREREGISTRATION.md` with a timestamp. The runner refuses to produce outcome files unless the gate finds that text, the hash and the constants unchanged; the scorer reads the outcome files once, writes a `SCORED.marker` with a sha256 manifest of every file it read, and refuses to run twice. Rehearsals use validation patients only. Where a hypothesis was revised after a rehearsal, the revision and the draft it replaced are in the part's disclosures.

The code hashes were computed on the original flat layout, kept as the tag `camera-ready-frozen`. To check a part's gate, for example Part 22, check out that tag first:

```
git checkout camera-ready-frozen
python -c "import part22_gate as G; print(G.part22_hash())"
```

and compare with the hash line of its frozen text in `docs/prereg_part22.txt`.

Commit hashes quoted in the pre-registration log refer to the private working copy where the experiments were run.

## Data

All seven datasets are public. The recordings are not redistributed here; the loaders read them from their original releases (PhysioNet for the ECG databases). Cached features and trained checkpoints are not tracked either.

## Contact

viraajminhas2009@gmail.com
