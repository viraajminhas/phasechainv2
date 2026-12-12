#!/usr/bin/env bash
# Part 23: the single outcome read (scoring/score_part23.py on the _out files of Parts 15 and 20; refused unless frozen), paper inputs, scorecard.
set -euo pipefail
cd "$(dirname "$0")/.."
A=artifacts/part23
export PV3_TEST=1
python scoring/score_part23.py $A/part23_constants.json $A/out | tee $A/score.log
python paper_build/make_part23_tables.py $A/out/part23_summary.json paper_v17/numbers_part23.tex paper_v17/tab_part23.tex $A/out/part23_scorecard.json | tail -4
cp $A/out/part23_scorecard.json artifacts/final/part23_scorecard.json
python scoring/make_scorecard.py artifacts/final paper_v17 | tail -4
echo SCORED
