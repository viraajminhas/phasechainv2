#!/usr/bin/env bash
# Part 10 post-run, step 2 of 2: the single outcome read (stage 2), then paper inputs.
set -euo pipefail
cd /c/Projects/phasechain-verify
A=artifacts/part10
SHA=$(grep -o 'Decisions sha256: [0-9a-f]*' $A/decide.log | awk '{print $3}')
python scoring/score_part10.py score $A/alloc $A/triage_cf $A/part10_constants.json $A/out "$SHA" | tee $A/score.log
python paper_build/make_part10_tables.py $A/out/part10_summary.json $A/out | tail -5
cp $A/out/numbers_part10.tex paper_v9/numbers_part10.tex
cp $A/out/part10_scorecard.json artifacts/final/part10_scorecard.json
python scoring/make_scorecard.py artifacts/final paper_v9 | tail -3
python paper_build/make_fig_part10.py $A/alloc/cf $A/triage_cf paper_v9/fig_part10.pdf
echo SCORED
