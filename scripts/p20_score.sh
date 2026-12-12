#!/usr/bin/env bash
# Part 20 post-run: fetch the frozen outcome files, the single outcome read (scoring/score_part20.py), paper inputs.
set -euo pipefail
cd "$(dirname "$0")/.."
A=artifacts/part20
R=viraa@100.71.26.126:C:/Projects/PhaseChainV3/ecg20/cf
mkdir -p $A/ecg20/cf $A/out
scp -q "$R/ecg20_*_s*_g*_*.npz" $A/ecg20/cf/
scp -q "$R/STARTED_ecg20_*" $A/ecg20/cf/
ls $A/ecg20/cf/ecg20_*_out.npz | wc -l
python scoring/score_part20.py $A/ecg20 $A/part20_constants.json $A/out | tee $A/score.log
scp -q $A/ecg20/cf/SCORED.marker "$R/SCORED.marker"
python paper_build/make_part20_tables.py $A/out/part20_summary.json paper_v17/numbers_part20.tex $A/out/part20_scorecard.json | tail -3
python paper_build/dedupe_macros.py paper_v17/numbers_part20.tex     # the frozen tables script defines PwAgree<dir> twice (once per rule)
cp $A/out/part20_scorecard.json artifacts/final/part20_scorecard.json
python scoring/make_scorecard.py artifacts/final paper_v17 | tail -5
echo SCORED
