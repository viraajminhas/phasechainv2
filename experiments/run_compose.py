"""Part 6: the composed cascade (docs/PREREGISTRATION.md, Part 6).

One joint frame tagger (pv3.lseg, joint=True) cuts each recording into units and labels each unit's finding.
The diagnosis is COMPOSED from those findings: a multinomial logistic regression on the per-class presence
scores (max unit probability of each finding class), fitted on the tagger's CROSS-FITTED presence scores on FIT
(5 patient folds, tagger seed seed*10+k), so the consumer is trained on what its upstream step will hand it.
Composition is applied only where the composability gate passes on FIT annotations (the annotated finding-set ->
diagnosis map beats the FIT majority by >= GATE); elsewhere the diagnosis is not composed and only findings are scored.
Everything is trained on FIT only, like the status-quo and Part-4 heads it is compared with.

  python run_compose.py <dataset> <seed> [<seed> ...]
      Development mode (default): evaluation on VALIDATION, writes dev/compose_{ds}_seed{s}.npz.
      Test mode (PV3_TEST=1): evaluation on TEST, writes test/compose_{ds}_seed{s}.npz; refused until Part 6
      of PREREGISTRATION.md reads FROZEN, paper_out/compose_thresholds.json exists and no test/compose file
      predates the freeze.

Per recording the file stores findings recall/precision/F1 for the composed cascade (tagger units, tagger
labels), the status-quo and search-trained heads on the detector's and on annotated cycles, the tagger's labels
on annotated units; diagnosis predictions of the composed cascade, the ontology rule applied to predicted
presence, the constant, the heads on detector and annotated cycles, and the two executed substitutions that
blame each composed error on a step: annotated units with the tagger's labels (segmentation fixed) and the
annotated presence (segmentation and labelling fixed).
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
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
from pv3.data import Data, ROOT, FIT, VAL, TEST, IGN    # noqa: E402
from pv3 import repair as R                             # noqa: E402
from pv3 import lseg as L                               # noqa: E402
from pv3 import edt as E                                # noqa: E402
from pv3.clf import patient_folds                       # noqa: E402
from make_compose_tables import scoring_hash            # noqa: E402

FROZEN_MARK_P6 = '# Part 6 (FROZEN'
GATE = 0.10           # composability gate 1: annotated set->diagnosis map minus FIT majority (accuracy on FIT)
MIXED_MIN = 0.05      # gate 2: share of FIT recordings (>= 2 labelled units) whose units carry different findings;
                      # below it the per-unit findings are the recording label repeated (CirCor), and composing is circular
N_FOLDS = 5
LR_C = 1.0


def out_path_for(out_dir, ds, seed):
    return os.path.join(out_dir, f'compose_{ds}_seed{seed}.npz')


@torch.no_grad()
def unit_presence(probs, s, e, m, K):
    """max unit probability per finding class [n,K] and the unit logits [n,P,K]."""
    ul = L.unit_logits(probs, s, e, m, K)
    up = torch.softmax(ul, -1) * m[..., None]
    return up.max(1).values.cpu().numpy(), ul


def annotated_presence(data):
    K = data.cfg['n_find']
    find = data.find.cpu().numpy(); fv = data.find_valid.cpu().numpy()
    P = np.zeros((data.N, K))
    for i in range(data.N):
        P[i, find[i][fv[i]]] = 1.0
    return P


def composability(data, fit_d, diag):
    """FIT accuracy of the annotated finding-set -> diagnosis map, and of the FIT majority."""
    P = annotated_presence(data)
    keys = [tuple(np.flatnonzero(P[i])) for i in fit_d]
    table = {}
    for k, y in zip(keys, diag[fit_d]):
        table.setdefault(k, []).append(int(y))
    best = {k: np.bincount(v).argmax() for k, v in table.items()}
    acc_map = float(np.mean([best[k] == y for k, y in zip(keys, diag[fit_d])]))
    acc_maj = float(np.mean(diag[fit_d] == np.bincount(diag[fit_d]).argmax()))
    find = data.find.cpu().numpy(); fv = data.find_valid.cpu().numpy()
    multi = [i for i in fit_d if fv[i].sum() >= 2]
    mixed = float(np.mean([len(set(find[i][fv[i]].tolist())) > 1 for i in multi])) if multi else 0.0
    return acc_map, acc_maj, mixed


def crossfit_presence(data, seed, K):
    fit = data.idx(FIT)
    folds = patient_folds(data.patient[fit], N_FOLDS, seed)
    MP = np.zeros((data.N, K))
    for k in range(N_FOLDS):
        tag = L.train_tagger(data, fit[folds != k], seed * 10 + k, joint=True)
        ho = fit[folds == k]
        probs = L.predict_probs(tag, data, ho)
        s, e, m = L.decode(probs, data)
        MP[ho] = unit_presence(probs, s, e, m, K)[0]
    return MP


@torch.no_grad()
def heads_on(data, clf, it, s, e, m):
    rec, prec, f1, dp = [], [], [], []
    for i in range(0, len(it), 64):
        sl = slice(i, i + 64)
        q, f, d, s2, e2, m2 = R.execute(clf, data, it[sl], s[sl], e[sl], m[sl])
        a, b, c, _ = R.delivered_prf(data, it[sl], f, s2, e2, m2)
        rec += a.cpu().tolist(); prec += b.cpu().tolist(); f1 += c.cpu().tolist(); dp += d.argmax(-1).cpu().tolist()
    return np.array(rec), np.array(prec), np.array(f1), np.array(dp)


def _find_prereg():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cands = [os.environ.get('PV3_PREREG', ''), os.path.join(here, 'docs', 'PREREGISTRATION.md'),
             os.path.join(ROOT, 'docs', 'PREREGISTRATION.md')]
    return next((p for p in cands if p and os.path.exists(p)), None)


def freeze_gate_p6(test_dir):
    prereg = _find_prereg()
    if prereg is None:
        raise SystemExit('PV3_TEST=1 refused: PREREGISTRATION.md not found (set PV3_PREREG).')
    text = open(prereg, encoding='utf-8').read()
    m = re.search(r'# Part 6 \(FROZEN\s+(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}) ([+-]\d{4})', text)
    if m is None:
        raise SystemExit('PV3_TEST=1 refused: Part 6 of %s is not marked "%s YYYY-MM-DD HH:MM +-hhmm".' % (prereg, FROZEN_MARK_P6))
    thr = os.path.join(ROOT, 'paper_out', 'compose_thresholds.json')
    if not os.path.exists(thr):
        raise SystemExit('PV3_TEST=1 refused: %s is missing (run make_compose_tables.py dev first).' % thr)
    import datetime
    stamp = datetime.datetime.strptime('%s %s %s' % m.groups(), '%Y-%m-%d %H:%M %z').timestamp()
    if stamp > time.time():
        raise SystemExit('PV3_TEST=1 refused: the Part-6 freeze stamp lies in the future (check the UTC offset).')
    h = scoring_hash()
    if h not in text:
        raise SystemExit('PV3_TEST=1 refused: scoring hash %s (method and scoring files) is not in the Part-6 text.' % h)
    if os.path.getmtime(thr) > stamp:
        raise SystemExit('PV3_TEST=1 refused: compose_thresholds.json was modified after the Part-6 freeze.')
    old = [f for f in glob.glob(os.path.join(test_dir, 'compose_*_seed*.npz')) if os.path.getmtime(f) < stamp]
    if old:
        raise SystemExit('PV3_TEST=1 refused: %d test/compose files predate the Part-6 freeze.' % len(old))
    print('Part-6 freeze gate passed (%s; hash %s; torch %s, cuDNN %s)' % (prereg, h, torch.__version__,
          torch.backends.cudnn.version()), flush=True)


def main():
    ds = sys.argv[1]
    seeds = [int(x) for x in sys.argv[2:]]
    test_mode = os.environ.get('PV3_TEST') == '1'
    out_dir = os.path.join(ROOT, 'test' if test_mode else 'dev')
    if test_mode:
        freeze_gate_p6(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    if test_mode and os.environ.get('PV3_CRASHFIX') != '1':
        done = [s for s in seeds if os.path.exists(out_path_for(out_dir, ds, s))]
        if done:
            raise SystemExit('PV3_TEST=1 refused: test/compose files exist for %s seeds %s; the test split is read once '
                             '(set PV3_CRASHFIX=1 only for a logged crash fix, and only for missing seeds).' % (ds, done))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    data = Data(ds, 'audioset')
    K = data.cfg['n_find']
    fit = data.idx(FIT)
    ev = data.idx(TEST) if test_mode else data.idx(VAL)
    const_pool = np.concatenate([fit, data.idx(VAL)]) if test_mode else fit     # as in Parts 3-4
    it = torch.as_tensor(ev, device=data.dev)
    diag = data.diag.cpu().numpy()
    fit_d = fit[diag[fit] != IGN]
    cp = const_pool[diag[const_pool] != IGN]
    const = int(np.bincount(diag[cp]).argmax())
    acc_map, acc_maj, mixed = composability(data, fit_d, diag)
    map_ok = acc_map - acc_maj >= GATE
    composable = map_ok and mixed >= MIXED_MIN          # hypotheses are scored only here; map_ok alone -> exploratory
    P_ann = annotated_presence(data)
    onto = DecisionTreeClassifier(random_state=0).fit(P_ann[fit_d], diag[fit_d])
    print('%s %s: composability map %.3f vs majority %.3f, mixed-finding share %.3f -> %s'
          % (ds, 'TEST' if test_mode else 'VALIDATION', acc_map, acc_maj, mixed,
             'COMPOSE' if composable else ('compose (exploratory: findings repeat the recording label)' if map_ok else 'findings only')), flush=True)
    gs, ge, gm = data.gt_s[it], data.gt_e[it], data.gt_m[it]
    for seed in seeds:
        t0 = time.time()
        z = dict(idx=ev, patient=np.asarray(data.patient[ev]), y=diag[ev],
                 has_find=(data.find_valid[it].sum(1) > 0).cpu().numpy(), composable=composable, map_ok=map_ok,
                 acc_map=acc_map, acc_maj=acc_maj, mixed=mixed, const=const)
        tag = L.train_tagger(data, fit, seed, joint=True)
        probs = L.predict_probs(tag, data, ev)
        s, e, m = L.decode(probs, data)
        mp, ul = unit_presence(probs, s, e, m, K)
        a, b, c, _ = R.delivered_prf(data, it, ul, s, e, m)
        z.update(cc_rec=a.cpu().numpy(), cc_prec=b.cpu().numpy(), cc_f1=c.cpu().numpy(), cc_units=m.sum(1).cpu().numpy())
        mp_g, ul_g = unit_presence(probs, gs, ge, gm, K)                      # tagger labels on annotated units
        z['tag_orc_f1'] = R.delivered_prf(data, it, ul_g, gs, ge, gm)[2].cpu().numpy()
        for v in ('sq', 'edt'):
            clf = E.load_variant(data, ROOT, seed, v)
            for cname, cyc in (('det', (data.seg_s[it], data.seg_e[it], data.seg_m[it])), ('orc', (gs, ge, gm))):
                rec, prec, f1, dp = heads_on(data, clf, it, *cyc)
                z[f'{v}_{cname}_f1'], z[f'{v}_{cname}_rec'], z[f'{v}_{cname}_prec'], z[f'{v}_{cname}_diag'] = f1, rec, prec, dp
        if map_ok:
            MP = crossfit_presence(data, seed, K)
            lr = LogisticRegression(C=LR_C, max_iter=5000).fit(MP[fit_d], diag[fit_d])
            z['cc_diag'] = lr.predict(mp)
            z['cc_diag_goldseg'] = lr.predict(mp_g)                           # segmentation fixed, tagger labels
            z['cc_diag_annot'] = lr.predict(P_ann[ev])                        # segmentation and labels fixed
            pres_arg = (torch.nn.functional.one_hot(ul.argmax(-1), K).float() * m[..., None].float()).sum(1).clamp(max=1)
            z['onto_diag'] = onto.predict(pres_arg.cpu().numpy())                 # annotation rule on predicted presence
            z['onto_diag_annot'] = onto.predict(P_ann[ev])                          # annotation rule on annotated presence
            z['lr_coef'] = lr.coef_; z['lr_classes'] = lr.classes_
            z['mp'] = mp
        np.savez_compressed(out_path_for(out_dir, ds, seed), **z)
        hf, hd = z['has_find'], z['y'] != IGN
        msg = '%s seed %d [%.0fs] findings F1: composed %.3f | sq det %.3f orc %.3f | edt det %.3f | tagger on annotated units %.3f' % (
            ds, seed, time.time() - t0, z['cc_f1'][hf].mean(), z['sq_det_f1'][hf].mean(), z['sq_orc_f1'][hf].mean(),
            z['edt_det_f1'][hf].mean(), z['tag_orc_f1'][hf].mean())
        if map_ok:
            y = z['y']
            msg += '\n   diagnosis acc: composed %.3f | onto %.3f | const %.3f | sq det %.3f | edt det %.3f | goldseg %.3f | annot %.3f' % tuple(
                (np.asarray(p)[hd] == y[hd]).mean() for p in (z['cc_diag'], z['onto_diag'], np.full(len(y), const), z['sq_det_diag'],
                                                              z['edt_det_diag'], z['cc_diag_goldseg'], z['cc_diag_annot']))
        print(msg, flush=True)
    print('COMPOSE_DONE', ds, 'TEST' if test_mode else 'VALIDATION', flush=True)


if __name__ == '__main__':
    main()
