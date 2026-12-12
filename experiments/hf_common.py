"""HF_Lung_V1 dataset registration for the pv3 code, done at runtime so that no Part 1-7 file (and no frozen hash) changes.
  hflung       : the official TRAIN folder only (FIT / VAL by the repo's cluster hash); no TEST rows exist.
  hflung_test  : the same train rows verbatim + the official TEST folder (built only after the Part-8 freeze).
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os

import pv3.data as D

HF_ROOT = os.path.join(D.ROOT, 'hf')
HF_CFG = dict(window=20.0, n_find=4, n_diag=4, max_gt=24, max_seg=16, n_phase=8, find_w=None)
FIND_NAMES = ['none', 'crackle', 'wheeze-type', 'both']
DIAG_NAMES = ['Normal', 'CAS', 'DAS', 'CAS & DAS']


def register():
    for k in ('hflung', 'hflung_test'):
        D.DS[k] = dict(HF_CFG)


def load(name='hflung', backbone='audioset'):
    register()
    repo = D.REPO
    try:
        D.REPO = HF_ROOT                       # Data reads {REPO}/step_labels/{name}_labels.jsonl
        return D.Data(name, backbone)
    finally:
        D.REPO = repo
