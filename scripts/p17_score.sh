#!/usr/bin/env bash
# Part 17 post-run: fetch the frozen outcome files, the single outcome read (scoring/score_part17.py), paper inputs.
set -euo pipefail
cd /c/Projects/phasechain-verify
A=artifacts/part17
R=viraa@100.71.26.126:C:/Projects/PhaseChainV3/ecg17/cf
mkdir -p $A/ecg17/cf $A/out
scp -q "$R/ecg17_*_s*_g*_*.npz" $A/ecg17/cf/
scp -q "$R/STARTED_ecg17_*" $A/ecg17/cf/
ls $A/ecg17/cf/ecg17_*_out.npz | wc -l
python scoring/score_part17.py $A/ecg17 $A/part17_constants.json $A/out | tee $A/score.log
scp -q $A/ecg17/cf/SCORED.marker "$R/SCORED.marker"
python paper_build/make_part17_tables.py $A/out/part17_summary.json paper_v16/numbers_part17.tex $A/out/part17_scorecard.json | tail -3
# the frozen tables script writes {h, passed, tested}; the scorecard builder reads {h, tested, ok}
python -c "
import json; S=json.load(open('$A/out/part17_scorecard.json'))
json.dump(dict(part='17', title='positive control, weakened detector (ECG)', hypotheses=[dict(h=x['h'], tested=x['tested'], ok=x['passed']) for x in S['hypotheses']]),
          open('artifacts/final/part17_scorecard.json', 'w'), indent=1)"
python scoring/make_scorecard.py artifacts/final paper_v16 | tail -5
echo SCORED
