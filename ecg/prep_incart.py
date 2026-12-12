"""ECG data build for Part 20 (no model, no outcome): the St Petersburg INCART 12-lead Arrhythmia Database (PhysioNet
incartdb 1.0.0; 75 half-hour records from 32 patients, 257 Hz, 12 leads, AAMI-style beat annotations) in the format of
ecg/prep.py (Part 15), which is imported and not changed: lead II (channel 1, the lead closest to MIT-BIH's modified
lead II), resampled to 128 Hz, non-overlapping 30-s windows with at least five beats, beat classes 0 normal-type, 1
supraventricular ectopic, 2 ventricular ectopic by prep.beat_class, window label 0 none / 1 S / 2 V / 3 both. One
addition to prep's symbol table: INCART uses 'n' (supraventricular escape beat), which AAMI EC57 groups with the normal
class; it is mapped to class 0 here and counted in the printout. Patient id = the '# patient <k>' comment of the header
(records of one Holter recording share it), so patient-level splits never put one person on both sides.

  python ecg/prep_incart.py <incartdb_dir> <out_dir>   ->  <out_dir>/ecg_incart.npz
"""
import collections
import os
import sys

import numpy as np
from scipy.signal import resample_poly
import wfdb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ecg import prep as P                                     # noqa: E402

LEAD = 1                                                      # lead II
EXTRA_N = {'n'}


def beat_class(sym):
    if sym in EXTRA_N:
        return 0
    return P.beat_class(sym)


def patient_of(header):
    for c in header.comments:
        t = c.strip().lstrip('#').strip().split()
        if len(t) >= 2 and t[0].lower() == 'patient':
            return t[1]
    raise ValueError('no patient comment in header')


def build(d):
    X, R, C, rec_id, pat, win_label = [], [], [], [], [], []
    sym_count, dropped_sym = collections.Counter(), collections.Counter()
    for r in P.records(d):
        hdr = wfdb.rdheader(os.path.join(d, r))
        assert hdr.sig_name[LEAD].upper() == 'II', (r, hdr.sig_name)
        sig, info = wfdb.rdsamp(os.path.join(d, r), channels=[LEAD])
        fs = info['fs']
        ann = wfdb.rdann(os.path.join(d, r), 'atr')
        x = np.nan_to_num(sig[:, 0].astype(np.float64))
        x = resample_poly(x, P.FS, int(fs))
        beats = []
        for s, sym in zip(ann.sample, ann.symbol):
            c = beat_class(sym)
            sym_count[sym] += 1
            if c is None:
                dropped_sym[sym] += 1
                continue
            beats.append((int(round(s * P.FS / fs)), c))
        pid = patient_of(hdr)
        for w in range(len(x) // P.WIN):
            a, b = w * P.WIN, (w + 1) * P.WIN
            seg = x[a:b]
            seg = (seg - np.median(seg)) / (np.std(seg) + 1e-6)
            bb = [(s - a, c) for s, c in beats if a <= s < b]
            if len(bb) < 5:
                continue
            cls = {c for _, c in bb}
            X.append(seg.astype(np.float32))
            R.append(np.array([s for s, _ in bb], np.int32)); C.append(np.array([c for _, c in bb], np.int8))
            rec_id.append(r); pat.append('incart_%s' % pid)
            win_label.append(3 if {1, 2} <= cls else 1 if 1 in cls else 2 if 2 in cls else 0)
    n = len(X)
    maxb = max(len(r) for r in R)
    Rm = np.full((n, maxb), -1, np.int32); Cm = np.full((n, maxb), -1, np.int8)
    for i, (r, c) in enumerate(zip(R, C)):
        Rm[i, :len(r)] = r; Cm[i, :len(c)] = c
    print('annotation symbols:', dict(sym_count), '; non-beat (dropped):', dict(dropped_sym))
    return dict(x=np.stack(X), r_peaks=Rm, beat_cls=Cm, record=np.array(rec_id), patient=np.array(pat), y=np.array(win_label, np.int64),
                fs=np.array(P.FS), window_s=np.array(30), lead=np.array('II'), source_fs=np.array(257))


def main():
    d, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    z = build(d)
    np.savez_compressed(os.path.join(out, 'ecg_incart.npz'), **z)
    y = z['y']; bc = z['beat_cls']
    print('incart: %d windows, %d patients, %d records; window labels %s; beats N/S/V %s' % (
        len(y), len(set(z['patient'].tolist())), len(set(z['record'].tolist())), np.bincount(y, minlength=4).tolist(),
        [int((bc == k).sum()) for k in (0, 1, 2)]))
    per_pat = collections.Counter(z['patient'].tolist())
    print('windows per patient: min %d, median %d, max %d' % (min(per_pat.values()), int(np.median(list(per_pat.values()))), max(per_pat.values())))


if __name__ == '__main__':
    main()
