"""Part 7: external replication of the FROZEN Part-6 composed cascade on the later SPRSound test sets (BioCAS 2023,
2024, 2025; built by build_spr_ext.py), which no model in this project has seen.

Nothing in the method changes: the tagger, the cross-fitted consumer and the comparison heads are trained on the SAME
FIT recordings (the combined dataset copies the 2022 train rows verbatim; this script asserts identical FIT and VAL
recordings and features) with the same seeds, using run_compose.py's own functions. Only the evaluation recordings differ.

  python run_external.py <seed> [<seed> ...]
      Refused unless Part 7 of PREREGISTRATION.md reads "# Part 7 (FROZEN YYYY-MM-DD HH:MM +-hhmm", the Part-7 hash
      (external_hash()) appears in the Part-7 text, and no ext/external_seed*.npz exists (one read; PV3_CRASHFIX=1 for
      a logged crash fix of missing seeds only). Writes ext/external_seed{s}.npz.
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
from layout import locate  # noqa: E402
import datetime
import hashlib
import json
import os
import re
import sys
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pv3.data as D                                     # noqa: E402
from pv3.data import Data, ROOT, FIT, VAL, TEST, IGN     # noqa: E402
from pv3 import repair as R                              # noqa: E402
from pv3 import lseg as L                                # noqa: E402
from pv3 import edt as E                                 # noqa: E402
import run_compose as RC                                 # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.join(ROOT, 'ext')
HASHED = ('run_external.py', 'make_external_tables.py', 'build_spr_ext.py', 'run_compose.py', 'make_compose_tables.py',
          'pv3/lseg.py', 'pv3/repair.py', 'pv3/data.py', 'pv3/metrics.py', 'pv3/clf.py', 'pv3/edt.py')


def external_hash(base=HERE):
    h = hashlib.sha256()
    for f in HASHED:
        h.update(f.encode()); h.update(open(locate(base, f), 'rb').read().replace(bytes([13, 10]), bytes([10])))
    return h.hexdigest()[:12]


def load_ext_data():
    D.DS['sprsound_ext'] = dict(D.DS['sprsound'])
    base = Data('sprsound', 'audioset')
    repo = D.REPO
    try:
        D.REPO = EXT                                     # Data reads {REPO}/step_labels/{ds}_labels.jsonl
        data = Data('sprsound_ext', 'audioset')
    finally:
        D.REPO = repo
    for sp in (FIT, VAL):
        a, b = base.idx(sp), data.idx(sp)
        assert [base.ids[i] for i in a] == [data.ids[i] for i in b], 'FIT/VAL recordings differ from Part 6'
        assert torch.equal(base.F[torch.as_tensor(a, device=base.dev)], data.F[torch.as_tensor(b, device=data.dev)]), \
            'FIT/VAL features differ from Part 6'
    rows = [json.loads(l) for l in open(os.path.join(EXT, 'step_labels', 'sprsound_ext_labels.jsonl'))]
    ext_set = np.array([r.get('ext_set', '') for r in rows])
    del base
    torch.cuda.empty_cache()
    return data, ext_set


def freeze_gate():
    prereg = os.environ.get('PV3_PREREG') or os.path.join(HERE, 'docs', 'PREREGISTRATION.md')
    text = open(prereg, encoding='utf-8').read()
    m = re.search(r'# Part 7 \(FROZEN\s+(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}) ([+-]\d{4})', text)
    if m is None:
        raise SystemExit('refused: Part 7 of %s is not FROZEN with a timestamp' % prereg)
    stamp = datetime.datetime.strptime('%s %s %s' % m.groups(), '%Y-%m-%d %H:%M %z').timestamp()
    if stamp > time.time():
        raise SystemExit('refused: the Part-7 freeze stamp lies in the future')
    h = external_hash()
    if h not in text[m.start():]:
        raise SystemExit('refused: Part-7 hash %s is not in the Part-7 text' % h)
    print('Part-7 freeze gate passed (hash %s; torch %s, cuDNN %s)' % (h, torch.__version__, torch.backends.cudnn.version()), flush=True)


def main():
    seeds = [int(x) for x in sys.argv[1:]]
    freeze_gate()
    if os.environ.get('PV3_CRASHFIX') != '1':
        done = [s for s in seeds if os.path.exists(os.path.join(EXT, f'external_seed{s}.npz'))]
        if done:
            raise SystemExit('refused: external files exist for seeds %s (one read)' % done)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    data, ext_set = load_ext_data()
    K = data.cfg['n_find']
    fit = data.idx(FIT); ev = data.idx(TEST)
    it = torch.as_tensor(ev, device=data.dev)
    diag = data.diag.cpu().numpy()
    fit_d = fit[diag[fit] != IGN]
    pool = np.concatenate([fit, data.idx(VAL)]); pool = pool[diag[pool] != IGN]
    const = int(np.bincount(diag[pool]).argmax())
    acc_map, acc_maj, mixed = RC.composability(data, fit_d, diag)
    assert acc_map - acc_maj >= RC.GATE and mixed >= RC.MIXED_MIN, 'composability gates no longer pass on FIT'
    P_ann = RC.annotated_presence(data)
    onto = DecisionTreeClassifier(random_state=0).fit(P_ann[fit_d], diag[fit_d])
    gs, ge, gm = data.gt_s[it], data.gt_e[it], data.gt_m[it]
    print('external evaluation: %d recordings (%s), %d patients; constant class %d'
          % (len(ev), {y: int((ext_set[ev] == y).sum()) for y in sorted(set(ext_set[ev]))}, len(np.unique(data.patient[ev])), const), flush=True)
    for seed in seeds:
        t0 = time.time()
        z = dict(idx=ev, patient=np.asarray(data.patient[ev]), y=diag[ev], ext_set=ext_set[ev],
                 has_find=(data.find_valid[it].sum(1) > 0).cpu().numpy(), const=const)
        tag = L.train_tagger(data, fit, seed, joint=True)
        probs = L.predict_probs(tag, data, ev)
        s, e, m = L.decode(probs, data)
        mp, ul = RC.unit_presence(probs, s, e, m, K)
        a, b, c, _ = R.delivered_prf(data, it, ul, s, e, m)
        z.update(cc_rec=a.cpu().numpy(), cc_prec=b.cpu().numpy(), cc_f1=c.cpu().numpy())
        mp_g, ul_g = RC.unit_presence(probs, gs, ge, gm, K)
        z['tag_orc_f1'] = R.delivered_prf(data, it, ul_g, gs, ge, gm)[2].cpu().numpy()
        for v in ('sq', 'edt'):
            data.ds = 'sprsound'                                 # the Part-4 finals are stored under the 2022 name
            clf = E.load_variant(data, ROOT, seed, v)
            data.ds = 'sprsound_ext'
            for cname, cyc in (('det', (data.seg_s[it], data.seg_e[it], data.seg_m[it])), ('orc', (gs, ge, gm))):
                rec, prec, f1, dp = RC.heads_on(data, clf, it, *cyc)
                z[f'{v}_{cname}_f1'], z[f'{v}_{cname}_rec'], z[f'{v}_{cname}_prec'], z[f'{v}_{cname}_diag'] = f1, rec, prec, dp
        MP = RC.crossfit_presence(data, seed, K)
        lr = LogisticRegression(C=RC.LR_C, max_iter=5000).fit(MP[fit_d], diag[fit_d])
        z['cc_diag'] = lr.predict(mp)
        z['cc_diag_goldseg'] = lr.predict(mp_g)
        z['cc_diag_annot'] = lr.predict(P_ann[ev])
        pres_arg = (torch.nn.functional.one_hot(ul.argmax(-1), K).float() * m[..., None].float()).sum(1).clamp(max=1)
        z['onto_diag'] = onto.predict(pres_arg.cpu().numpy())
        z['onto_diag_annot'] = onto.predict(P_ann[ev])
        np.savez_compressed(os.path.join(EXT, f'external_seed{seed}.npz'), **z)
        hd, hf = z['y'] != IGN, z['has_find']
        print('seed %d [%.0fs] findings F1 composed %.3f vs sq det %.3f | diagnosis (record-labelled) composed %.3f sq %.3f edt %.3f const %.3f'
              % (seed, time.time() - t0, z['cc_f1'][hf].mean(), z['sq_det_f1'][hf].mean(), (z['cc_diag'][hd] == z['y'][hd]).mean(),
                 (z['sq_det_diag'][hd] == z['y'][hd]).mean(), (z['edt_det_diag'][hd] == z['y'][hd]).mean(), (const == z['y'][hd]).mean()),
              flush=True)
    print('EXTERNAL_DONE', flush=True)


if __name__ == '__main__':
    main()
