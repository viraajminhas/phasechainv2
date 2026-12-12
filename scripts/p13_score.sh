#!/usr/bin/env bash
# Part 13 post-run: fetch the frozen outcome files, the single outcome read (scoring/score_part13.py), paper inputs.
set -euo pipefail
cd /c/Projects/phasechain-verify
A=artifacts/part13
R=viraa@100.71.26.126:C:/Projects/PhaseChainV3/mca/cf
mkdir -p $A/mca/cf $A/out
scp -q "$R/mca_*_s*_g*_*.npz" $A/mca/cf/
scp -q "$R/STARTED_mca_*" $A/mca/cf/
ls $A/mca/cf/mca_*_out.npz | wc -l
python scoring/score_part13.py $A/mca $A/part13_constants.json $A/out | tee $A/score.log
scp -q $A/mca/cf/SCORED.marker "$R/SCORED.marker"
python paper_build/make_part13_tables.py $A/out/part13_summary.json $A/out/numbers_part13_raw.tex $A/out/part13_scorecard.json | tail -9
python -c "
s=open('$A/out/numbers_part13_raw.tex').read(); s=s.replace('{-0','{'+chr(92)+'textminus{}0'); open('paper_v13/numbers_part13.tex','w').write(s)"
cp $A/out/part13_scorecard.json artifacts/final/part13_scorecard.json
python scoring/make_scorecard.py artifacts/final paper_v13 | tail -4
echo SCORED
