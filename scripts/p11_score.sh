#!/usr/bin/env bash
# Part 11 post-run: fetch the frozen outcome files, the single outcome read (scoring/score_part11.py), paper inputs.
set -euo pipefail
cd /c/Projects/phasechain-verify
A=artifacts/part11
R=viraa@100.71.26.126:C:/Projects/PhaseChainV3/misled/cf
mkdir -p $A/misled/cf $A/out
scp -q "$R/misled_cf_s*_g*.npz" $A/misled/cf/
scp -q "$R/STARTED_misled_cf" $A/misled/cf/
ls $A/misled/cf/misled_cf_s*_g*.npz | wc -l
python scoring/score_part11.py $A/misled $A/part11_constants.json $A/out | tee $A/score.log
scp -q $A/misled/cf/SCORED.marker "$R/SCORED.marker"
python paper_build/make_part11_tables.py $A/out/part11_summary.json paper_v10/numbers_part11.tex $A/out/part11_scorecard.json | tail -3
cp $A/out/part11_scorecard.json artifacts/final/part11_scorecard.json
python scoring/make_scorecard.py artifacts/final paper_v10 | tail -4
echo SCORED
