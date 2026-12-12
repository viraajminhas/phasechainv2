"""Status-quo heads for HF_Lung (dataset 'hflung', TRAIN folder only): run_clf.py unchanged, with the dataset registered
at runtime (hf_common). Epoch selection by 5-fold CV inside FIT, finals on FIT, out/hflung_audioset_seed{s}_final.pt.
usage: python run_clf_hf.py <seed> [<seed> ...]"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hf_common as H     # noqa: E402
import run_clf            # noqa: E402

H.register()
run_clf.Data = lambda ds, backbone: H.load(ds, backbone)
sys.argv = [sys.argv[0], 'hflung', 'audioset'] + sys.argv[1:]
run_clf.main()
