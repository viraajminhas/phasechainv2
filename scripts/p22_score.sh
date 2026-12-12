#!/usr/bin/env bash
# Part 22 post-run: the single outcome read (scoring/score_part22.py), paper inputs, scorecard.
set -euo pipefail
cd "$(dirname "$0")/.."
A=artifacts/part22
ls $A/runs/cf/p22_*_out.npz | wc -l
python scoring/score_part22.py $A/runs $A/part22_constants.json $A/out | tee $A/score.log
python paper_build/make_part22_tables.py $A/out/part22_summary.json paper_v17/numbers_part22.tex paper_v17/tab_part22.tex $A/out/part22_scorecard.json | tail -4
cp $A/out/part22_scorecard.json artifacts/final/part22_scorecard.json
python scoring/make_scorecard.py artifacts/final paper_v17 | tail -5
echo SCORED
