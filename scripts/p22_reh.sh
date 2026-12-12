#!/usr/bin/env bash
# Part 22 rehearsal (VALIDATION patients only; CPU, local). Never with PV3_TEST set.
set -euo pipefail
cd "$(dirname "$0")/.."
unset PV3_TEST
mkdir -p artifacts/part22/logs
for pop in icbhi hflung sprsound mitdb svdb; do
  python experiments/run_p22.py $pop 42 123 456 > artifacts/part22/logs/p22_reh_$pop.log 2>&1
done
echo done > artifacts/part22/logs/p22_reh.done
