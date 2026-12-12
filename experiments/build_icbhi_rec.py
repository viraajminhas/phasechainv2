"""Part 13 data build (no outcome is computed here). ICBHI 2017 as a third population: the original repository's
ICBHI step labels with step4_diagnosis REPLACED by the four-class record label in the common presence space, coded as
HF_Lung's (0 Normal, 1 CAS, 2 DAS, 3 CAS & DAS) from the annotated cycles inside the 20-s window (wheeze = CAS, crackle =
DAS; ICBHI cycle findings 0 normal, 1 crackle, 2 wheeze, 3 both, as HF_Lung's unit findings). Features: the Part 1-9 ICBHI AudioSet frame features, copied under the
new name in the same row order.

  python build_icbhi_rec.py         (writes ROOT/icbhi_rec/step_labels/icbhi_rec_labels.jsonl, ROOT/feats/icbhi_rec_*)"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import collections
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pv3.data import ROOT, REPO, DS        # noqa: E402

WINDOW = DS['icbhi']['window']


def record_label(row):
    s = {int(f) for (a, e), f in zip(row['gt_cycles'], row['step3_findings']) if e <= WINDOW + 1e-6}
    crackle, wheeze = bool(s & {1, 3}), bool(s & {2, 3})
    return 3 if crackle and wheeze else 1 if wheeze else 2 if crackle else 0


def main():
    src = os.path.join(REPO, 'step_labels', 'icbhi_labels.jsonl')
    rows = [json.loads(l) for l in open(src)]
    out_dir = os.path.join(ROOT, 'icbhi_rec', 'step_labels'); os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'icbhi_rec_labels.jsonl'), 'w', newline='\n') as fh:
        for r in rows:
            fh.write(json.dumps(dict(r, step4_diagnosis=record_label(r))) + '\n')
    ids = json.load(open(os.path.join(ROOT, 'feats', 'icbhi_ids.json')))
    assert ids == [r['recording_id'] for r in rows], 'ICBHI feature order differs from the labels'
    shutil.copyfile(os.path.join(ROOT, 'feats', 'icbhi_ids.json'), os.path.join(ROOT, 'feats', 'icbhi_rec_ids.json'))
    shutil.copyfile(os.path.join(ROOT, 'feats', 'icbhi_audioset.npy'), os.path.join(ROOT, 'feats', 'icbhi_rec_audioset.npy'))
    print('icbhi_rec: %d recordings, %d patients; record labels %s' % (
        len(rows), len({r['patient_id'] for r in rows}), dict(sorted(collections.Counter(record_label(r) for r in rows).items()))))


if __name__ == '__main__':
    main()
