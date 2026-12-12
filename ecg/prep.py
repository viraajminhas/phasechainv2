"""ECG data build for Part 15 (no model, no outcome). Reads the MIT-BIH Arrhythmia (mitdb) and MIT-BIH Supraventricular
Arrhythmia (svdb) databases with wfdb, keeps channel 0, resamples to 128 Hz, cuts non-overlapping 30-s windows and maps
beat annotations to three finding classes (AAMI EC57 grouping): 0 normal-type (N, L, R, e, j and fusion F), 1
supraventricular ectopic (A, a, J, S), 2 ventricular ectopic (V, E). Unclassifiable / paced symbols (/, f, Q) count as
beats of class 0; MIT-BIH's four paced records (102, 104, 107, 217) are excluded, as AAMI EC57 recommends. Window
(record) label, as for the lung pipelines: 0 none, 1 supraventricular present, 2 ventricular present, 3 both.
Patients: mitdb records 201 and 202 come from the same subject (one patient id); every other record is its own patient.

  python ecg/prep.py <mitdb_dir> <svdb_dir> <out_dir>   ->  <out_dir>/ecg_<db>.npz
"""
import os
import sys

import numpy as np
from scipy.signal import resample_poly
import wfdb

FS = 128
WIN = 30 * FS
N_SYM = set('NLRej') | {'F', '/', 'f', 'Q'}
S_SYM = set('aAJS')
V_SYM = set('VE')
PACED = {'102', '104', '107', '217'}


def beat_class(sym):
    if sym in S_SYM:
        return 1
    if sym in V_SYM:
        return 2
    if sym in N_SYM:
        return 0
    return None                                   # non-beat annotation (rhythm, noise, comment): ignored


def records(d):
    return sorted(f[:-4] for f in os.listdir(d) if f.endswith('.hea'))


def build(db, d):
    X, R, C, rec_id, pat, win_label = [], [], [], [], [], []
    for r in records(d):
        if db == 'mitdb' and r in PACED:
            continue
        sig, info = wfdb.rdsamp(os.path.join(d, r), channels=[0])
        fs = info['fs']
        ann = wfdb.rdann(os.path.join(d, r), 'atr')
        x = sig[:, 0].astype(np.float64)
        x = np.nan_to_num(x)
        up, down = (32, 90) if fs == 360 else (1, 1) if fs == 128 else (FS, int(fs))
        x = resample_poly(x, up, down)
        beats = [(int(round(s * FS / fs)), beat_class(sym)) for s, sym in zip(ann.sample, ann.symbol)]
        beats = [(s, c) for s, c in beats if c is not None]
        pid = '201' if (db == 'mitdb' and r in ('201', '202')) else r
        for w in range(len(x) // WIN):
            a, b = w * WIN, (w + 1) * WIN
            seg = x[a:b]
            seg = (seg - np.median(seg)) / (np.std(seg) + 1e-6)
            bb = [(s - a, c) for s, c in beats if a <= s < b]
            if len(bb) < 5:                       # windows without a usable rhythm (noise, flat) are skipped
                continue
            cls = {c for _, c in bb}
            X.append(seg.astype(np.float32))
            R.append(np.array([s for s, _ in bb], np.int32)); C.append(np.array([c for _, c in bb], np.int8))
            rec_id.append(r); pat.append('%s_%s' % (db, pid))
            win_label.append(3 if {1, 2} <= cls else 1 if 1 in cls else 2 if 2 in cls else 0)
    n = len(X)
    maxb = max(len(r) for r in R)
    Rm = np.full((n, maxb), -1, np.int32); Cm = np.full((n, maxb), -1, np.int8)
    for i, (r, c) in enumerate(zip(R, C)):
        Rm[i, :len(r)] = r; Cm[i, :len(c)] = c
    return dict(x=np.stack(X), r_peaks=Rm, beat_cls=Cm, record=np.array(rec_id), patient=np.array(pat), y=np.array(win_label, np.int64),
                fs=np.array(FS), window_s=np.array(30))


def main():
    mit, sv, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    for db, d in (('mitdb', mit), ('svdb', sv)):
        z = build(db, d)
        np.savez_compressed(os.path.join(out, 'ecg_%s.npz' % db), **z)
        y = z['y']; bc = z['beat_cls']
        print('%s: %d windows, %d patients, %d records; window labels %s; beats N/S/V %s' % (
            db, len(y), len(set(z['patient'])), len(set(z['record'])), np.bincount(y, minlength=4).tolist(),
            [int((bc == k).sum()) for k in (0, 1, 2)]))


if __name__ == '__main__':
    main()
