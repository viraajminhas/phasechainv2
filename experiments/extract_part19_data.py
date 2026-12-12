"""Part 19 data build (no model, no outcome). Per population, the annotated presence features the paper's consumers read
for the findings step, X^(findings) = [CAS present, DAS present, both] (lungs) or [S present, V present, both] (ECG), with
the record label and the patient id. Lung populations go through the frozen loaders (pv3.data.Data, hf_common.load,
run_mca.load_icbhi_rec) and run_crosspop.annotated_presence with run_mca.SETS, so the features are exactly the X^(j) of
Parts 12, 13 and 16; ECG populations come from ecg/prep.py's npz files through ecg.models.annotated_presence (Part 15).
Rows whose record label is undefined (IGN) are dropped. Nothing here reads a model output or an outcome.

  python extract_part19_data.py <out_dir>    ->  <out_dir>/annot_<pop>.npz, pop in icbhi, hflung, sprsound, mitdb, svdb
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hf_common as H                                        # noqa: E402
import run_crosspop as CP                                    # noqa: E402
import run_mca as RM                                         # noqa: E402
from ecg import models as EM                                 # noqa: E402
from pv3.data import Data, ROOT, IGN                         # noqa: E402

LUNG = ('icbhi', 'hflung', 'sprsound')
ECG = ('mitdb', 'svdb')


def lung(name):
    if name == 'icbhi':
        d, sets = RM.load_icbhi_rec(), RM.SETS['icbhi_rec']
    elif name == 'hflung':
        d, sets = H.load('hflung'), RM.SETS['hflung']
    else:
        d, sets = Data('sprsound', 'audioset'), RM.SETS['sprsound']
    y = d.diag.cpu().numpy()
    idx = np.flatnonzero(y != IGN)
    Z = CP.annotated_presence(d, idx, sets).astype(np.float32)
    return dict(Z=Z, y=y[idx].astype(np.int64), patient=np.array(['%s_%d' % (name, p) for p in d.patient[idx]]),
                record=np.array([str(d.ids[i]) for i in idx]), orig_split=d.split[idx].astype(np.int64),
                n_rows_total=np.array(d.N), n_dropped_ign=np.array(d.N - len(idx)),
                label_rule=np.array('annotated record label' if name == 'sprsound' else 'derived from the annotated findings'))


def ecg(name):
    z = np.load(os.path.join(ROOT, 'ecg', 'ecg_%s.npz' % name))
    y = z['y'].astype(np.int64)
    return dict(Z=EM.annotated_presence(z['beat_cls']).astype(np.float32), y=y, patient=z['patient'].astype(str),
                record=z['record'].astype(str), orig_split=np.zeros(len(y), np.int64), n_rows_total=np.array(len(y)),
                n_dropped_ign=np.array(0), label_rule=np.array('derived from the annotated beat classes'))


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for name in LUNG + ECG:
        z = lung(name) if name in LUNG else ecg(name)
        np.savez_compressed(os.path.join(out, 'annot_%s.npz' % name), **z)
        Z, y = z['Z'], z['y']
        cells = {(int(a), int(b)): int(((Z[:, 0] == a) & (Z[:, 1] == b)).sum()) for a in (0, 1) for b in (0, 1)}
        agree = float(np.mean(y == (2 * Z[:, 0] + Z[:, 1]).astype(int) * 0 + np.where(Z[:, 2] == 1, 3, np.where(Z[:, 0] == 1, 1, np.where(Z[:, 1] == 1, 2, 0)))))
        print('%s: %d rows (%d dropped, label undefined), %d patients; labels %s; presence cells (cas/S, das/V) %s; label = presence rule in %.1f%%'
              % (name, len(y), int(z['n_dropped_ign']), len(set(z['patient'].tolist())), np.bincount(y, minlength=4).tolist(), cells, 100 * agree), flush=True)


if __name__ == '__main__':
    main()
