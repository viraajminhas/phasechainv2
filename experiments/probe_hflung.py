"""Inventory of HF_Lung_V1 TRAIN labels (the test archive is not downloaded until Part 8 is frozen).
Type codes, phases per file, adventitious events, derived record labels, date-x-device clusters.
usage (desktop): python probe_hflung.py [train_dir]"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import collections
import os
import re
import sys

D = sys.argv[1] if len(sys.argv) > 1 else r'data\HF_Lung_V1\train'


def t2s(t):
    h, m, s = t.split(':')
    return int(h) * 3600 + int(m) * 60 + float(s)


def cluster(stem):
    m = re.match(r'steth_(\d{8})_', stem)
    if m:
        return 'steth_' + m.group(1)
    m = re.match(r'trunc_(\d{4}-\d{2}-\d{2})-', stem)
    return 'trunc_' + m.group(1) if m else 'unknown'


types = collections.Counter(); per_file = []; rec = collections.Counter(); clusters = collections.Counter()
bad = 0
for f in sorted(os.listdir(D)):
    if not f.endswith('_label.txt'):
        continue
    stem = f[:-10]
    rows = []
    for line in open(os.path.join(D, f), encoding='utf-8', errors='replace'):
        p = line.split()
        if len(p) != 3:
            if line.strip():
                bad += 1
            continue
        rows.append((p[0], t2s(p[1]), t2s(p[2])))
        types[p[0]] += 1
    ph = [r for r in rows if r[0] in ('I', 'E')]
    cas = any(r[0] not in ('I', 'E', 'D') for r in rows); das = any(r[0] == 'D' for r in rows)
    lab = 3 if cas and das else 1 if cas else 2 if das else 0
    rec[lab] += 1; clusters[cluster(stem)] += 1
    per_file.append((len(ph), max([r[2] for r in rows], default=0)))
n = len(per_file)
print('files %d, malformed lines %d' % (n, bad))
print('type codes:', dict(types))
nph = sorted(x[0] for x in per_file)
print('phases per file: median %d, p95 %d, max %d, zero %d' % (nph[n // 2], nph[int(0.95 * n)], nph[-1], sum(x == 0 for x in nph)))
print('max label end time %.2f s' % max(x[1] for x in per_file))
print('record labels (0 Normal, 1 CAS, 2 DAS, 3 both):', dict(sorted(rec.items())), 'majority share %.3f' % (max(rec.values()) / n))
print('clusters (date x device): %d; steth %d, trunc %d; files per cluster median %d max %d' % (
    len(clusters), sum(k.startswith('steth') for k in clusters), sum(k.startswith('trunc') for k in clusters),
    sorted(clusters.values())[len(clusters) // 2], max(clusters.values())))
