#!/usr/bin/env bash
# Part 21 post-run: fetch the frozen outcome files, the single outcome read (scoring/score_part21.py), paper inputs.
# Pairs with the Part 12 (crosspop), Part 13 (mca) and Part 16 (e2e16) outcome files already fetched for those parts.
set -euo pipefail
cd "$(dirname "$0")/.."
A=artifacts/part21
R=viraa@100.71.26.126:C:/Projects/PhaseChainV3/e2e21/cf
mkdir -p $A/e2e21/cf $A/out
scp -q "$R/e2e21_*_s*_g*.npz" $A/e2e21/cf/
scp -q "$R/STARTED_e2e21_*" $A/e2e21/cf/
ls $A/e2e21/cf/e2e21_*.npz | wc -l
python scoring/score_part21.py $A/e2e21 artifacts/part12/crosspop/cf artifacts/part13/mca/cf artifacts/part16/e2e16/cf $A/part21_constants.json $A/out | tee $A/score.log
scp -q $A/e2e21/cf/SCORED.marker "$R/SCORED.marker"
python paper_build/make_part21_tables.py $A/out/part21_summary.json paper_v17/numbers_part21.tex $A/out/part21_scorecard.json | tail -3
cp $A/out/part21_scorecard.json artifacts/final/part21_scorecard.json
python scoring/make_scorecard.py artifacts/final paper_v17 | tail -5
echo SCORED
