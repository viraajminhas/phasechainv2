#!/usr/bin/env bash
# Part 10 post-run, step 1 of 2: copy outputs from the GPU box, run stage 1 (decisions only), log the decisions hash in
# the pre-registration and commit it. Stage 2 (scripts/p10_score.sh) is run only after this commit.
set -euo pipefail
cd /c/Projects/phasechain-verify
A=artifacts/part10
mkdir -p $A/alloc/cf $A/alloc/hftest $A/triage_cf $A/out
scp -q "viraa@100.71.26.126:C:/Projects/PhaseChainV3/alloc/cf/alloc_cf_*.npz" $A/alloc/cf/
scp -q "viraa@100.71.26.126:C:/Projects/PhaseChainV3/alloc/cf/STARTED_*" $A/alloc/cf/
scp -q "viraa@100.71.26.126:C:/Projects/PhaseChainV3/alloc/hftest/alloc_hft_*.npz" $A/alloc/hftest/ || echo "no hftest files"
scp -q "viraa@100.71.26.126:C:/Projects/PhaseChainV3/triage/cf/triage_cf_*.npz" $A/triage_cf/ || echo "no triage files"
for f in p10_build_labels p10_build_feats p10_cf_spr p10_cf_hf p10_hftest p10_triage_cf; do
  scp -q "viraa@100.71.26.126:C:/Projects/PhaseChainV3/logs/$f.log" $A/ || true
done
ls $A/alloc/cf | wc -l; ls $A/alloc/hftest | wc -l; ls $A/triage_cf | wc -l
python scoring/score_part10.py decide $A/alloc $A/part10_constants.json $A/out | tee $A/decide.log
SHA=$(grep -o 'Decisions sha256: [0-9a-f]*' $A/decide.log | awk '{print $3}')
test -n "$SHA"
printf 'Decisions sha256: %s\n%s (local session): scoring/score_part10.py decide run on the copied development files; decisions logged above before any outcome file was opened.\n' "$SHA" "$(date '+%Y-%m-%d %H:%M %z')" >> docs/PREREGISTRATION.md
git add docs/PREREGISTRATION.md $A/decide.log $A/out/decisions.json
git commit -q -m "Part 10: decisions fixed from development files before the outcome read (Decisions sha256: $SHA)"
echo "DECIDED $SHA"
