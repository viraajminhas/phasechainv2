"""Part 8 runner: PhaseChain on HF_Lung_V1 (hf_common; build_hflung.py). Every model is trained on FIT only.

  python run_hf.py <seed> [<seed> ...]
      Development (default): dataset 'hflung' (official TRAIN folder), evaluation on VAL, writes hf/dev/hf_seed{s}.npz.
      Test (PV3_TEST=1): dataset 'hflung_test' (TRAIN rows verbatim + the official TEST folder), evaluation on TEST, writes
      hf/test/hf_seed{s}.npz; refused unless Part 8 of PREREGISTRATION.md reads "# Part 8 (FROZEN YYYY-MM-DD HH:MM +-hhmm"
      with this Part's hash (part8_hash()) in its text, the stamp is not in the future, hf/paper_out/hf_thresholds.json
      predates the freeze, and no hf/test file exists (one read; PV3_CRASHFIX=1 only for missing seeds).

Arms per seed (same recordings):
  det   status-quo (sq) heads, trained on annotated units, executed on the rule-based detector's cycles
  orc   sq heads executed on the annotated units (oracle substitution)
  lrn   sq heads executed on the PhaseChain tagger's units (learned segmentation, status-quo consumer)
  cc    PhaseChain: joint tagger units + unit findings; record label COMPOSED by a logistic regression on per-class unit
        presence fitted on FIT presence from 5 patient(cluster)-fold cross-fitted taggers (run_compose.py functions)
  geo   audio-blind geometry twin: logistic regression on the tagger units' geometry (count, mean and SD duration,
        coverage, mean gap), cross-fitted the same way
  const the FIT + VAL majority record label
Blame readings: (a) ordered executed blame of composed errors as Part 6 (annotated units with tagger labels, then the
annotated presence); (b) signed two-step Shapley blame with the annotation rule as consumer over the four configurations
{tagger, annotated} units x {tagger, annotated} labels (errors fixed and errors introduced). Local error of the detector
per recording: share of annotated units reached by no detector cycle at IoU >= 0.5.
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
from layout import locate  # noqa: E402
import datetime
import glob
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
import hf_common as H                                          # noqa: E402
from pv3.data import ROOT, FIT, VAL, TEST, IGN, boundary_iou   # noqa: E402
from pv3 import repair as R                                    # noqa: E402
from pv3 import lseg as L                                      # noqa: E402
from pv3 import edt as E                                       # noqa: E402
from pv3.clf import patient_folds                              # noqa: E402
import run_compose as RC                                       # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HF = H.HF_ROOT
HASHED = ('run_hf.py', 'make_hf_tables.py', 'anchor_hf.py', 'hf_common.py', 'build_hflung.py', 'run_compose.py',
          'make_compose_tables.py', 'run_clf_hf.py', 'run_clf.py', 'pv3/lseg.py', 'pv3/repair.py', 'pv3/data.py',
          'pv3/metrics.py', 'pv3/clf.py', 'pv3/edt.py', 'pv3/method.py')
TEST_SEEDS = [42, 123, 456, 789, 1234]
REPO = r'C:\Users\viraa\OneDrive\Documents\phasechain'
# Code and development artifacts that define the test read but live outside this repository: fingerprinted at the freeze
# and checked by the gate (the repository's preprocessing, cycle detector, encoder and configs; the development labels,
# features, stopping epoch, head finals and thresholds).
ARTIFACTS = [os.path.join(REPO, p) for p in ('data/build_step_labels.py', 'data/preprocess.py', 'data/cycle_segment.py',
                                              'data/audio_cache.py', 'models/encoder.py', 'configs/base.yaml', 'configs/spr.yaml')] + \
    [os.path.join(HF, 'step_labels', 'hflung_labels.jsonl'), os.path.join(ROOT, 'feats', 'hflung_audioset.npy'),
     os.path.join(ROOT, 'feats', 'hflung_ids.json'), os.path.join(ROOT, 'out', 'estar_hflung_audioset.json'),
     os.path.join(HF, 'paper_out', 'hf_thresholds.json')] + \
    [os.path.join(ROOT, 'out', f'hflung_audioset_seed{s}_final.pt') for s in TEST_SEEDS]


def part8_hash(base=HERE):
    h = hashlib.sha256()
    for f in HASHED:
        h.update(f.encode()); h.update(open(locate(base, f), 'rb').read().replace(bytes([13, 10]), bytes([10])))
    return h.hexdigest()[:12]


def artifact_fingerprint():
    h = hashlib.sha256()
    for f in ARTIFACTS:
        h.update(os.path.basename(f).encode())
        with open(f, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b''):
                h.update(chunk.replace(bytes([13, 10]), bytes([10])) if f.endswith(('.py', '.yaml', '.json', '.jsonl')) else chunk)
    return h.hexdigest()[:12]


def check_fit_identity(data):
    """The test dataset must carry the development FIT/VAL recordings and features verbatim."""
    base = H.load('hflung')
    for sp in (FIT, VAL):
        a, b = base.idx(sp), data.idx(sp)
        assert [base.ids[i] for i in a] == [data.ids[i] for i in b], 'FIT/VAL recordings differ from development'
        assert torch.equal(base.F[torch.as_tensor(a, device=base.dev)], data.F[torch.as_tensor(b, device=data.dev)]), 'features differ'
    tr_c = set(np.unique(base.patient[np.concatenate([base.idx(FIT), base.idx(VAL)])]).tolist())
    te_c = set(np.unique(data.patient[data.idx(TEST)]).tolist())
    print('test clusters %d; test clusters (date x device) also present in train: %d' % (len(te_c), len(te_c & tr_c)), flush=True)
    del base
    torch.cuda.empty_cache()


def guard_one_read(out_dir, stem, seeds):
    if sorted(seeds) != sorted(TEST_SEEDS):
        raise SystemExit('refused: test mode needs exactly the seeds %s' % TEST_SEEDS)
    done = [s for s in seeds if os.path.exists(os.path.join(out_dir, f'{stem}_seed{s}.npz'))]
    if done and os.environ.get('PV3_CRASHFIX') != '1':
        raise SystemExit('refused: %s test files exist (one read)' % stem)
    if done:
        raise SystemExit('refused: PV3_CRASHFIX=1 re-runs only MISSING seeds; pass only the seeds without files (existing: %s)' % done)


def freeze_gate(out_dir):
    prereg = os.environ.get('PV3_PREREG') or os.path.join(HERE, 'docs', 'PREREGISTRATION.md')
    text = open(prereg, encoding='utf-8').read()
    m = re.search(r'# Part 8 \(FROZEN\s+(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}) ([+-]\d{4})', text)
    if m is None:
        raise SystemExit('refused: Part 8 is not FROZEN with a timestamp')
    stamp = datetime.datetime.strptime('%s %s %s' % m.groups(), '%Y-%m-%d %H:%M %z').timestamp()
    if stamp > time.time():
        raise SystemExit('refused: the Part-8 stamp lies in the future')
    h = part8_hash()
    if h not in text[m.start():]:
        raise SystemExit('refused: Part-8 hash %s is not in the Part-8 text' % h)
    thr = os.path.join(HF, 'paper_out', 'hf_thresholds.json')
    if not os.path.exists(thr) or os.path.getmtime(thr) > stamp:
        raise SystemExit('refused: hf_thresholds.json missing or written after the freeze')
    missing = [f for f in ARTIFACTS if not os.path.exists(f)]
    if missing:
        raise SystemExit('refused: missing development artifacts %s' % missing)
    fp = artifact_fingerprint()
    if fp not in text[m.start():]:
        raise SystemExit('refused: artifact fingerprint %s (repository code, development data, heads, thresholds) is not in the Part-8 text' % fp)
    print('Part-8 freeze gate passed (hash %s; artifacts %s; torch %s, cuDNN %s)' % (h, fp, torch.__version__,
          torch.backends.cudnn.version()), flush=True)


@torch.no_grad()
def geometry(s, e, m, window=15.0):
    """[n,5] audio-blind unit-set geometry: count, mean and SD duration, coverage, mean gap."""
    d = ((e - s) * m).cpu().numpy(); mm = m.cpu().numpy(); ss = s.cpu().numpy(); ee = e.cpu().numpy()
    out = np.zeros((len(d), 5))
    for i in range(len(d)):
        k = mm[i]
        if k.sum() == 0:
            continue
        di = d[i][k]; o = np.argsort(ss[i][k]); st, en = ss[i][k][o], ee[i][k][o]
        gaps = st[1:] - en[:-1] if len(st) > 1 else np.zeros(1)
        out[i] = [k.sum(), di.mean(), di.std(), di.sum() / window, gaps.mean()]
    return out


def crossfit(data, seed, K):
    """FIT presence and geometry from 5 cluster-fold cross-fitted joint taggers."""
    fit = data.idx(FIT)
    folds = patient_folds(data.patient[fit], RC.N_FOLDS, seed)
    MP = np.zeros((data.N, K)); GEO = np.zeros((data.N, 5))
    for k in range(RC.N_FOLDS):
        tag = L.train_tagger(data, fit[folds != k], seed * 10 + k, joint=True)
        ho = fit[folds == k]
        probs = L.predict_probs(tag, data, ho)
        s, e, m = L.decode(probs, data)
        MP[ho] = RC.unit_presence(probs, s, e, m, K)[0]
        GEO[ho] = geometry(s, e, m)
    return MP, GEO


@torch.no_grad()
def gold_labels_on(data, it, s, e, m):
    """[n,P] annotated finding of the best-matching annotated unit (IoU >= 0.5) for each predicted unit, else 0 (none)."""
    gs, ge, gm = data.gt_s[it], data.gt_e[it], data.gt_m[it]
    inter = (torch.minimum(ge[:, None, :], e[:, :, None]) - torch.maximum(gs[:, None, :], s[:, :, None])).clamp(min=0)
    union = (ge - gs)[:, None, :] + (e - s)[:, :, None] - inter
    iou = torch.where(gm[:, None, :] & m[:, :, None], inter / union.clamp(min=1e-6), torch.zeros_like(inter))
    best, j = iou.max(-1)
    lab = torch.gather(data.find[it], 1, j).clamp(min=0)
    return torch.where((best >= 0.5) & m, lab, torch.zeros_like(lab))


def presence_from_labels(lab, m, K):
    return (torch.nn.functional.one_hot(lab.clamp(min=0), K).float() * m[..., None].float()).sum(1).clamp(max=1).cpu().numpy()


@torch.no_grad()
def unreached(data, it):
    gs, ge, gm = data.gt_s[it], data.gt_e[it], data.gt_m[it]
    ss, se, sm = data.seg_s[it], data.seg_e[it], data.seg_m[it]
    inter = (torch.minimum(ge[:, :, None], se[:, None, :]) - torch.maximum(gs[:, :, None], ss[:, None, :])).clamp(min=0)
    union = (ge - gs)[:, :, None] + (se - ss)[:, None, :] - inter
    best = torch.where(gm[:, :, None] & sm[:, None, :], inter / union.clamp(min=1e-6), torch.zeros_like(inter)).max(-1).values
    n = gm.sum(1).float()
    return torch.where(n > 0, ((best < 0.5) & gm).sum(1).float() / n.clamp(min=1), torch.full_like(n, float('nan'))).cpu().numpy()


def main():
    seeds = [int(x) for x in sys.argv[1:]]
    test_mode = os.environ.get('PV3_TEST') == '1'
    out_dir = os.path.join(HF, 'test' if test_mode else 'dev')
    if test_mode:
        freeze_gate(out_dir)
        guard_one_read(out_dir, 'hf', seeds)
    os.makedirs(out_dir, exist_ok=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    data = H.load('hflung_test' if test_mode else 'hflung')
    if test_mode:
        check_fit_identity(data)
    K = data.cfg['n_find']
    fit = data.idx(FIT)
    ev = data.idx(TEST) if test_mode else data.idx(VAL)
    it = torch.as_tensor(ev, device=data.dev)
    diag = data.diag.cpu().numpy()
    pool = np.concatenate([fit, data.idx(VAL)])
    const = int(np.bincount(diag[pool]).argmax())
    fit_d = fit[diag[fit] != IGN]
    P_ann = RC.annotated_presence(data)
    onto = DecisionTreeClassifier(random_state=0).fit(P_ann[fit_d], diag[fit_d])
    acc_map, acc_maj, mixed = RC.composability(data, fit_d, diag)
    gs, ge, gm = data.gt_s[it], data.gt_e[it], data.gt_m[it]
    print('%s: %d recordings, %d clusters; constant class %d; gates map %.3f vs majority %.3f, mixed %.3f'
          % ('TEST' if test_mode else 'VALIDATION', len(ev), len(np.unique(data.patient[ev])), const, acc_map, acc_maj, mixed), flush=True)
    for seed in seeds:
        t0 = time.time()
        z = dict(idx=ev, rid=np.array([data.ids[i] for i in ev]), patient=np.asarray(data.patient[ev]), y=diag[ev], const=const, acc_map=acc_map, acc_maj=acc_maj,
                 mixed=mixed, has_find=(data.find_valid[it].sum(1) > 0).cpu().numpy(),
                 det_unreached=unreached(data, it),
                 det_iou=boundary_iou(data.seg_s[it], data.seg_e[it], data.seg_m[it], gs, ge, gm).cpu().numpy())
        tag = L.train_tagger(data, fit, seed, joint=True)
        z['fit_probe'] = float(L.predict_probs(tag, data, fit[:32])[..., :2].double().sum().item())   # determinism check vs dev
        probs = L.predict_probs(tag, data, ev)
        s, e, m = L.decode(probs, data)
        mp, ul = RC.unit_presence(probs, s, e, m, K)
        a, b, c, _ = R.delivered_prf(data, it, ul, s, e, m)
        z.update(cc_rec=a.cpu().numpy(), cc_prec=b.cpu().numpy(), cc_f1=c.cpu().numpy(),
                 lrn_iou=boundary_iou(s, e, m, gs, ge, gm).cpu().numpy())
        mp_g, ul_g = RC.unit_presence(probs, gs, ge, gm, K)
        clf = E.load_variant(data if data.ds == 'hflung' else _as(data, 'hflung'), ROOT, seed, 'sq')
        for cname, cyc in (('det', (data.seg_s[it], data.seg_e[it], data.seg_m[it])), ('orc', (gs, ge, gm)), ('lrn', (s, e, m))):
            rec, prec, f1, dp = RC.heads_on(data, clf, it, *cyc)
            z[f'{cname}_f1'], z[f'{cname}_rec'], z[f'{cname}_prec'], z[f'{cname}_diag'] = f1, rec, prec, dp
        MP, GEO = crossfit(data, seed, K)
        lr = LogisticRegression(C=RC.LR_C, max_iter=5000).fit(MP[fit_d], diag[fit_d])
        z['cc_diag'] = lr.predict(mp)
        z['cc_diag_goldseg'] = lr.predict(mp_g)
        z['cc_diag_annot'] = lr.predict(P_ann[ev])
        geo = LogisticRegression(C=RC.LR_C, max_iter=5000).fit(GEO[fit_d], diag[fit_d])
        z['geo_diag'] = geo.predict(geometry(s, e, m))
        # four configurations for the signed Shapley blame, annotation rule as consumer
        lab_t = ul.argmax(-1); lab_tg = ul_g.argmax(-1)
        z['v00'] = onto.predict(presence_from_labels(lab_t, m, K))                                  # tagger units, tagger labels
        z['v10'] = onto.predict(presence_from_labels(lab_tg, gm, K))                                # annotated units, tagger labels
        z['v01'] = onto.predict(presence_from_labels(gold_labels_on(data, it, s, e, m), m, K))      # tagger units, annotated labels
        z['v11'] = onto.predict(P_ann[ev])                                                          # annotated presence
        z['lr_coef'] = lr.coef_; z['lr_classes'] = lr.classes_
        np.savez_compressed(os.path.join(out_dir, f'hf_seed{seed}.npz'), **z)
        y = z['y']; hf = z['has_find']
        acc = lambda p: (np.asarray(p) == y).mean()
        print('seed %d [%.0fs] record-label acc: cc %.3f | det %.3f | lrn %.3f | orc %.3f | geo %.3f | const %.3f || findings F1 cc %.3f det %.3f lrn %.3f orc %.3f'
              % (seed, time.time() - t0, acc(z['cc_diag']), acc(z['det_diag']), acc(z['lrn_diag']), acc(z['orc_diag']), acc(z['geo_diag']),
                 acc(np.full(len(y), const)), z['cc_f1'][hf].mean(), z['det_f1'][hf].mean(), z['lrn_f1'][hf].mean(), z['orc_f1'][hf].mean()),
              flush=True)
    print('HF_DONE', 'TEST' if test_mode else 'VALIDATION', flush=True)


def _as(data, ds):
    """load_variant reads the head file by data.ds; the hflung_test dataset uses the heads trained on 'hflung'."""
    class V:
        pass
    v = V(); v.__dict__.update(data.__dict__); v.ds = ds
    return v


if __name__ == '__main__':
    main()
