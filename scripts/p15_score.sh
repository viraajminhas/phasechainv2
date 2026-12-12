#!/usr/bin/env bash
# Part 15 post-run: fetch the frozen outcome files, the single outcome read (scoring/score_part15.py), paper inputs.
set -euo pipefail
cd /c/Projects/phasechain-verify
A=artifacts/part15
R=viraa@100.71.26.126:C:/Projects/PhaseChainV3/ecg15/cf
mkdir -p $A/ecg15/cf $A/out
scp -q "$R/ecg15_*_s*_g*_*.npz" $A/ecg15/cf/
scp -q "$R/STARTED_ecg15_*" $A/ecg15/cf/
ls $A/ecg15/cf/ecg15_*_out.npz | wc -l
python scoring/score_part15.py $A/ecg15 $A/part15_constants.json $A/out | tee $A/score.log
scp -q $A/ecg15/cf/SCORED.marker "$R/SCORED.marker"
python paper_build/make_part15_tables.py $A/out/part15_summary.json $A/out/numbers_part15_raw.tex $A/out/part15_scorecard.json | tail -6
python -c "
s=open('$A/out/numbers_part15_raw.tex').read(); s=s.replace('{-0','{'+chr(92)+'textminus{}0'); open('paper_v14/numbers_part15.tex','w').write(s)"
cp $A/out/part15_scorecard.json artifacts/final/part15_scorecard.json
python scoring/make_scorecard.py artifacts/final paper_v14 | tail -4
echo SCORED
