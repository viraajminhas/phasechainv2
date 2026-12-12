#!/usr/bin/env bash
# Part 18 post-run: fetch the frozen outcome files, the single outcome read (scoring/score_part18.py), paper inputs.
set -euo pipefail
cd /c/Projects/phasechain-verify
A=artifacts/part18
R=viraa@100.71.26.126:C:/Projects/PhaseChainV3/ecg18/cf
mkdir -p $A/ecg18/cf $A/out
scp -q "$R/ecg18_*_s*_g*_*.npz" $A/ecg18/cf/
scp -q "$R/STARTED_ecg18_*" $A/ecg18/cf/
ls $A/ecg18/cf/ecg18_*_out.npz | wc -l
python scoring/score_part18.py $A/ecg18 $A/part18_constants.json $A/out | tee $A/score.log
scp -q $A/ecg18/cf/SCORED.marker "$R/SCORED.marker"
python paper_build/make_part18_tables.py $A/out/part18_summary.json paper_v17/numbers_part18.tex $A/out/part18_scorecard.json | tail -3
sed -i 's/\\Pm/\\Pn/g' paper_v17/numbers_part18.tex     # Part 11 already uses the Pm prefix; the tables script is frozen, so rename here
cp $A/out/part18_scorecard.json artifacts/final/part18_scorecard.json
python scoring/make_scorecard.py artifacts/final paper_v17 | tail -5
echo SCORED
