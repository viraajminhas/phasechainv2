#!/usr/bin/env bash
# Part 19 post-run: the single outcome read (scoring/score_part19.py), paper inputs, scorecard.
set -euo pipefail
cd "$(dirname "$0")/.."
A=artifacts/part19
ls $A/runs/cf/p19_*_out.npz | wc -l
python scoring/score_part19.py $A/runs $A/part19_constants.json $A/out | tee $A/score.log
python paper_build/make_part19_paper.py $A/out/part19_summary.json paper_v17/numbers_part19.tex paper_v17/tab_part19.tex $A/out/part19_scorecard.json | tail -3
cp $A/out/part19_scorecard.json artifacts/final/part19_scorecard.json
python scoring/make_scorecard.py artifacts/final paper_v17 | tail -5
echo SCORED
