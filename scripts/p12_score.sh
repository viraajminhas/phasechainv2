#!/usr/bin/env bash
# Part 12 post-run: fetch the frozen outcome files, the single outcome read (scoring/score_part12.py), paper inputs.
set -euo pipefail
cd /c/Projects/phasechain-verify
A=artifacts/part12
R=viraa@100.71.26.126:C:/Projects/PhaseChainV3/crosspop/cf
mkdir -p $A/crosspop/cf $A/out
scp -q "$R/crosspop_*_s*_g*_*.npz" $A/crosspop/cf/
scp -q "$R/STARTED_crosspop_*" $A/crosspop/cf/
ls $A/crosspop/cf/crosspop_*_out.npz | wc -l
python scoring/score_part12.py $A/crosspop $A/part12_constants.json $A/out | tee $A/score.log
scp -q $A/crosspop/cf/SCORED.marker "$R/SCORED.marker"
python paper_build/make_part12_tables.py $A/out/part12_summary.json $A/out/numbers_part12_raw.tex $A/out/part12_scorecard.json | tail -2
python -c "
s=open('$A/out/numbers_part12_raw.tex').read(); s=s.replace('{-0','{'+chr(92)+'textminus{}0'); open('paper_v12/numbers_part12.tex','w').write(s)"
cp $A/out/part12_scorecard.json artifacts/final/part12_scorecard.json
python scoring/make_scorecard.py artifacts/final paper_v12 | tail -4
python paper_build/make_fig_part12.py $A/out/part12_summary.json paper_v12/fig_part12.pdf
echo SCORED
