"""Inventory of the later SPRSound test sets (BioCAS 2023/2024/2025) against BioCAS 2022 train + inter test:
recording counts, patient overlap, record-label availability and distribution, event-label availability.
Reads annotation JSON files only (no audio, no model).  usage: python probe_sprsound_external.py [root]"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import collections
import json
import os
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else r'data\SPRSound'


def pid(fname):
    return fname.split('_')[0]


def scan(d):
    out = {}
    for root, _, files in os.walk(d):
        for f in files:
            if f.endswith('.json'):
                out[f[:-5]] = os.path.join(root, f)
    return out


sets = {
    'train2022': os.path.join(ROOT, 'BioCAS2022', 'train2022_json'),
    'inter2022': os.path.join(ROOT, 'BioCAS2022', 'test2022_json', 'inter_test_json'),
    'intra2022': os.path.join(ROOT, 'BioCAS2022', 'test2022_json', 'intra_test_json'),
    'test2023': os.path.join(ROOT, 'BioCAS2023', 'test2023_json'),
    'test2024': os.path.join(ROOT, 'BioCAS2024', 'test2024_json'),
    'test2025': os.path.join(ROOT, 'BioCAS2025', 'test2025_json'),
    'cls_train': os.path.join(ROOT, 'Classification', 'train_classification_json'),
    'cls_valid': os.path.join(ROOT, 'Classification', 'valid_classification_json'),
}
P, R = {}, {}
for k, d in sets.items():
    if not os.path.isdir(d):
        print(k, 'missing', d); continue
    R[k] = scan(d)
    P[k] = {pid(r) for r in R[k]}
for k in R:
    rec = collections.Counter(); ev = collections.Counter(); has_rec = has_ev = 0
    for r, f in R[k].items():
        try:
            j = json.load(open(f, encoding='utf-8'))
        except Exception:
            continue
        if 'record_annotation' in j:
            has_rec += 1; rec[j['record_annotation']] += 1
        if j.get('event_annotation'):
            has_ev += 1
            for e in j['event_annotation']:
                ev[e.get('type')] += 1
    seen = P.get('train2022', set()) | P.get('inter2022', set())
    print('%-10s recordings %5d patients %4d | overlap with train2022 %4d, with inter2022 %3d | record labels %d %s | events in %d %s'
          % (k, len(R[k]), len(P[k]), len(P[k] & P.get('train2022', set())), len(P[k] & P.get('inter2022', set())),
             has_rec, dict(rec), has_ev, dict(ev)))
new = {k: P[k] - P['train2022'] - P['inter2022'] for k in ('test2023', 'test2024', 'test2025') if k in P}
for k, v in new.items():
    print('%s: patients unseen by train2022 and inter2022: %d; their recordings: %d' % (
        k, len(v), sum(pid(r) in v for r in R[k])))
for a in ('test2023', 'test2024', 'test2025'):
    for b in ('test2023', 'test2024', 'test2025'):
        if a < b and a in P and b in P:
            print('overlap %s-%s patients %d, identical recording ids %d' % (a, b, len(P[a] & P[b]), len(set(R[a]) & set(R[b]))))
