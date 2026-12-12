#!/usr/bin/env bash
# Part 22 outcome run (frozen; CPU, local): refused unless the freeze gate passes.
set -euo pipefail
cd "$(dirname "$0")/.."
export PV3_TEST=1
unset PV3_CRASHFIX
mkdir -p artifacts/part22/logs
for pop in icbhi hflung sprsound mitdb svdb; do
  python experiments/run_p22.py cf $pop 42 123 456 789 1234 >> artifacts/part22/logs/p22_$pop.log 2>&1
done
echo done > artifacts/part22/logs/p22.done
