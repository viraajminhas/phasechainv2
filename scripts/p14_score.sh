#!/usr/bin/env bash
# Part 14 post-run: fetch the frozen outcome files, the single outcome read (scoring/score_part14.py), paper inputs.
set -euo pipefail
cd /c/Projects/phasechain-verify
A=artifacts/part14
R=viraa@100.71.26.126:C:/Projects/PhaseChainV3/heads14/cf
mkdir -p $A/heads14/cf $A/out
scp -q "$R/heads14_*_s*_g*.npz" $A/heads14/cf/
scp -q "$R/STARTED_heads14_*" $A/heads14/cf/
ls $A/heads14/cf/heads14_*.npz | wc -l
python scoring/score_part14.py $A/heads14 $A/part14_constants.json $A/out | tee $A/score.log
scp -q $A/heads14/cf/SCORED.marker "$R/SCORED.marker"
python paper_build/make_part14_tables.py $A/out/part14_summary.json $A/out/numbers_part14_raw.tex $A/out/part14_scorecard.json | tail -3
python -c "
s=open('$A/out/numbers_part14_raw.tex').read(); s=s.replace('{-0','{'+chr(92)+'textminus{}0'); open('paper_v13/numbers_part14.tex','w').write(s)"
cp $A/out/part14_scorecard.json artifacts/final/part14_scorecard.json
python scoring/make_scorecard.py artifacts/final paper_v13 | tail -4
echo SCORED
