"""Part 9: cross-dataset transfer of PhaseChain against a strong whole-recording (clip-level) classifier.

Two directions, both datasets labelled Normal / CAS / DAS / CAS & DAS by which adventitious sounds occur:
  HF -> SPR : every model trained on HF_Lung FIT (adult), evaluated on SPRSound (paediatric)
  SPR -> HF : every model trained on SPRSound FIT, evaluated on HF_Lung
Arms (trained on the SOURCE FIT only, five seeds): pc = PhaseChain (Part-6 joint tagger + composer on cross-fitted presence,
run_compose.py functions); clip = attention-pooled classifier on the frozen AST frames trained directly on record labels
(epochs by 5-fold CV inside the source FIT, seed 42, cached); sq = the source's status-quo heads on the target's detector
cycles; const = the source FIT + VAL majority label. In-domain arms: PhaseChain and the clip classifier trained on the
TARGET's own FIT (pc_own, clip_own) and the target's own majority label (const_own), on the same target recordings.

  python run_transfer.py <seed> [<seed> ...]
      dev (default): targets = SPRSound VAL (HF -> SPR) and HF_Lung VAL (SPR -> HF) -> transfer/dev/tr_seed{s}.npz
      test (PV3_TEST=1): targets = SPRSound 2022 inter-patient test, SPRSound BioCAS 2023 test (record-labelled) and the
      HF_Lung test folder -> transfer/test/tr_seed{s}.npz; refused unless Part 9 is FROZEN with this Part's hash and
      fingerprint, exactly the five seeds, and no test output exists.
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
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hf_common as H                                     # noqa: E402
import run_compose as RC                                  # noqa: E402
import run_external as RX                                 # noqa: E402
from pv3.data import Data, ROOT, FIT, VAL, TEST, IGN      # noqa: E402
from pv3 import lseg as L                                 # noqa: E402
from pv3 import repair as R                               # noqa: E402
from pv3 import edt as E                                  # noqa: E402
from pv3.clf import patient_folds                         # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'transfer')
TEST_SEEDS = [42, 123, 456, 789, 1234]
CLIP = dict(d=256, lr=1e-3, wd=0.01, batch=32, max_epochs=40, p=0.2)
HASHED = ('run_transfer.py', 'make_transfer_tables.py', 'run_compose.py', 'make_compose_tables.py', 'run_external.py',
          'run_hf.py', 'hf_common.py', 'transfer_test.bat', 'pv3/__init__.py', 'pv3/lseg.py', 'pv3/repair.py', 'pv3/data.py',
          'pv3/metrics.py', 'pv3/clf.py', 'pv3/edt.py', 'pv3/method.py', 'pv3/verifier.py', 'pv3/outputs.py')
REPO = r'C:\Users\viraa\OneDrive\Documents\phasechain'


def part9_hash(base=HERE):
    h = hashlib.sha256()
    for f in HASHED:
        h.update(f.encode()); h.update(open(locate(base, f), 'rb').read().replace(bytes([13, 10]), bytes([10])))
    return h.hexdigest()[:12]


def artifacts():
    """Everything outside this repository that defines the test read."""
    fs = [os.path.join(OUT, 'clip_epochs.json'), os.path.join(OUT, 'paper_out', 'transfer_thresholds.json')]
    fs += [os.path.join(OUT, 'dev', f'tr_seed{s}.npz') for s in TEST_SEEDS]
    for ds in ('hflung', 'sprsound'):
        fs += [os.path.join(ROOT, 'out', f'{ds}_audioset_seed{s}_final.pt') for s in TEST_SEEDS]
    for ds in ('hflung_test', 'sprsound', 'sprsound_ext'):
        fs += [os.path.join(ROOT, 'feats', f'{ds}_audioset.npy'), os.path.join(ROOT, 'feats', f'{ds}_ids.json')]
    fs += [os.path.join(H.HF_ROOT, 'step_labels', 'hflung_test_labels.jsonl'), os.path.join(REPO, 'step_labels', 'sprsound_labels.jsonl'),
           os.path.join(ROOT, 'ext', 'step_labels', 'sprsound_ext_labels.jsonl'),
           os.path.join(REPO, 'models', 'cycle_aggregator.py'), os.path.join(REPO, 'models', 'heads.py')]
    return fs


def artifact_fingerprint():
    h = hashlib.sha256()
    for f in artifacts():
        h.update(os.path.basename(f).encode())
        with open(f, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b''):
                h.update(chunk.replace(bytes([13, 10]), bytes([10])) if f.endswith(('.py', '.json', '.jsonl')) else chunk)
    return h.hexdigest()[:12]


def check_label_ids(spr):
    """Record-label ids must mean the same in both datasets (Normal 0, CAS 1, DAS 2, CAS & DAS 3). SPRSound findings:
    1 Rhonchi, 2 Wheeze, 3 Stridor (CAS); 4 Coarse, 5 Fine Crackle (DAS); 6 Wheeze+Crackle (both)."""
    find = spr.find.cpu().numpy(); fv = spr.find_valid.cpu().numpy(); y = spr.diag.cpu().numpy()
    fit = spr.idx(FIT)
    has = lambda i, ks: bool(np.isin(find[i][fv[i]], ks).any())
    cas = np.mean([has(i, [1, 2, 3, 6]) for i in fit if y[i] == 1]); das = np.mean([has(i, [4, 5, 6]) for i in fit if y[i] == 2])
    nor = np.mean([not has(i, [1, 2, 3, 4, 5, 6]) for i in fit if y[i] == 0])
    assert min(cas, das, nor) > 0.9, 'SPRSound record-label ids do not match Normal/CAS/DAS (%.2f %.2f %.2f)' % (nor, cas, das)
    print('label ids checked on SPRSound FIT: Normal without adventitious findings %.3f, CAS with CAS findings %.3f, '
          'DAS with DAS findings %.3f' % (nor, cas, das), flush=True)


def freeze_gate(seeds):
    prereg = os.environ.get('PV3_PREREG') or os.path.join(HERE, 'docs', 'PREREGISTRATION.md')
    text = open(prereg, encoding='utf-8').read()
    m = re.search(r'# Part 9 \(FROZEN\s+(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}) ([+-]\d{4})', text)
    if m is None:
        raise SystemExit('refused: Part 9 is not FROZEN with a timestamp')
    stamp = datetime.datetime.strptime('%s %s %s' % m.groups(), '%Y-%m-%d %H:%M %z').timestamp()
    if stamp > time.time():
        raise SystemExit('refused: the Part-9 stamp lies in the future')
    for v, name in ((part9_hash(), 'hash'), (artifact_fingerprint(), 'artifact fingerprint')):
        if v not in text[m.start():]:
            raise SystemExit('refused: Part-9 %s %s is not in the Part-9 text' % (name, v))
    thr = json.load(open(os.path.join(OUT, 'paper_out', 'transfer_thresholds.json')))
    if set(thr) != {'hf', 'spr2022', 'spr2023'}:
        raise SystemExit('refused: thresholds must cover hf, spr2022 and spr2023')
    started = os.path.join(OUT, 'test', 'STARTED')
    if os.environ.get('PV3_CRASHFIX') == '1':
        done = [s for s in seeds if os.path.exists(os.path.join(OUT, 'test', f'tr_seed{s}.npz'))]
        if done or not os.path.exists(started):
            raise SystemExit('refused: a crash fix re-runs only MISSING seeds of a started read (existing %s)' % done)
    else:
        if sorted(seeds) != TEST_SEEDS:
            raise SystemExit('refused: test mode needs exactly the seeds %s' % TEST_SEEDS)
        if os.path.exists(started) or any(os.path.exists(os.path.join(OUT, 'test', f'tr_seed{s}.npz')) for s in TEST_SEEDS):
            raise SystemExit('refused: the transfer test read has already started (one read; PV3_CRASHFIX=1 for missing seeds)')
    os.makedirs(os.path.join(OUT, 'test'), exist_ok=True)
    with open(started, 'a') as fh:
        fh.write('%s started seeds %s hash %s artifacts %s\n' % (time.strftime('%Y-%m-%d %H:%M:%S'), seeds, part9_hash(),
                                                                artifact_fingerprint()))
    print('Part-9 freeze gate passed (hash %s, artifacts %s)' % (part9_hash(), artifact_fingerprint()), flush=True)


class Clip(nn.Module):
    """Attention pooling over frozen frame features -> record label."""
    def __init__(self, n_out=4, hp=CLIP):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(768), nn.Dropout(hp['p']), nn.Linear(768, hp['d']), nn.GELU())
        self.att = nn.Linear(hp['d'], 1)
        self.out = nn.Sequential(nn.Dropout(hp['p']), nn.Linear(hp['d'], n_out))

    def forward(self, x):
        h = self.inp(x.float())
        a = torch.softmax(self.att(h).squeeze(-1), dim=1)
        return self.out((a[..., None] * h).sum(1))


def train_clip(data, idx, seed, epochs, eval_idx=None, hp=CLIP):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    idx = idx[data.diag[torch.as_tensor(idx, device=data.dev)].cpu().numpy() != IGN]
    model = Clip().to(data.dev)
    opt = torch.optim.AdamW(model.parameters(), lr=hp['lr'], weight_decay=hp['wd'])
    y = data.diag
    curve = []
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(idx)
        for i in range(0, len(perm), hp['batch']):
            it = torch.as_tensor(perm[i:i + hp['batch']], device=data.dev)
            loss = F.cross_entropy(model(data.F[it]), y[it])
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if eval_idx is not None:
            curve.append(clip_loss(model, data, eval_idx))
    model.eval()
    return model, curve


@torch.no_grad()
def clip_loss(model, data, idx):
    model.eval()
    it = torch.as_tensor(idx, device=data.dev)
    ok = data.diag[it] != IGN
    return float(F.cross_entropy(model(data.F[it[ok]]), data.diag[it[ok]]).item())


@torch.no_grad()
def clip_predict(model, data, idx):
    out = []
    for i in range(0, len(idx), 256):
        out.append(model(data.F[torch.as_tensor(idx[i:i + 256], device=data.dev)]).argmax(-1).cpu().numpy())
    return np.concatenate(out)


def clip_epochs(data, name, test_mode=False):
    """Epochs for the clip classifier by 5-fold CV inside FIT (seed 42), cached per source dataset with its settings."""
    path = os.path.join(OUT, 'clip_epochs.json')
    cache = json.load(open(path)) if os.path.exists(path) else {}
    if name in cache and cache[name].get('settings', CLIP) != CLIP:
        raise SystemExit('clip_epochs.json was computed under other clip settings')
    if test_mode and name not in cache:
        raise SystemExit('refused: clip epochs for %s missing in test mode' % name)
    if name not in cache:
        fit = data.idx(FIT); folds = patient_folds(data.patient[fit], 5, 42); curves = []
        for k in range(5):
            _, c = train_clip(data, fit[folds != k], 420 + k, CLIP['max_epochs'], eval_idx=fit[folds == k])
            curves.append(c)
        mean = np.mean(curves, 0)
        cache[name] = dict(e_star=int(mean.argmin()) + 1, curve=[float(x) for x in mean], settings=CLIP)
        os.makedirs(OUT, exist_ok=True); json.dump(cache, open(path, 'w'), indent=1)
    return cache[name]['e_star']


def phasechain(src, seed):
    K = src.cfg['n_find']
    fit = src.idx(FIT); diag = src.diag.cpu().numpy(); fit_d = fit[diag[fit] != IGN]
    tag = L.train_tagger(src, fit, seed, joint=True)
    MP = RC.crossfit_presence(src, seed, K)
    lr = LogisticRegression(C=RC.LR_C, max_iter=5000).fit(MP[fit_d], diag[fit_d])
    return tag, lr, K


def pc_predict(tag, lr, K, tgt, idx):
    probs = L.predict_probs(tag, tgt, idx)
    s, e, m = L.decode(probs, tgt)
    return lr.predict(RC.unit_presence(probs, s, e, m, K)[0])


def sq_predict(src, src_name, seed, tgt, idx):
    class V:
        pass
    v = V(); v.cfg, v.dev, v.ds, v.backbone = src.cfg, src.dev, src_name, 'audioset'
    clf = E.load_variant(v, ROOT, seed, 'sq')
    out = []
    for i in range(0, len(idx), 64):
        it = torch.as_tensor(idx[i:i + 64], device=tgt.dev)
        out.append(R.execute(clf, tgt, it, tgt.seg_s[it], tgt.seg_e[it], tgt.seg_m[it])[2].argmax(-1).cpu().numpy())
    return np.concatenate(out)


def majority(d):
    pool = np.concatenate([d.idx(FIT), d.idx(VAL)]); y = d.diag.cpu().numpy()[pool]
    return int(np.bincount(y[y != IGN]).argmax())


def main():
    seeds = [int(x) for x in sys.argv[1:]]
    test_mode = os.environ.get('PV3_TEST') == '1'
    if test_mode:
        freeze_gate(seeds)
    out_dir = os.path.join(OUT, 'test' if test_mode else 'dev'); os.makedirs(out_dir, exist_ok=True)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    hf = H.load('hflung_test' if test_mode else 'hflung')
    spr = Data('sprsound', 'audioset')
    check_label_ids(spr)
    for k in ('max_gt', 'n_phase', 'n_diag'):
        assert hf.cfg[k] == spr.cfg[k], 'configs differ on %s' % k
    if test_mode:
        import run_hf
        run_hf.check_fit_identity(hf)
    targets = {}                         # name -> (direction, target data, eval idx)
    if test_mode:
        sext, ext_set = RX.load_ext_data()
        e23 = sext.idx(TEST); e23 = e23[ext_set[e23] == '2023']
        targets = {'spr2022': ('hf2spr', spr, spr.idx(TEST)), 'spr2023': ('hf2spr', sext, e23), 'hf': ('spr2hf', hf, hf.idx(TEST))}
    else:
        targets = {'sprval': ('hf2spr', spr, spr.idx(VAL)), 'hfval': ('spr2hf', hf, hf.idx(VAL))}
    src_of = {'hf2spr': (hf, 'hflung'), 'spr2hf': (spr, 'sprsound')}
    own = {'hf2spr': (spr, 'sprsound'), 'spr2hf': (hf, 'hflung')}     # in-domain clip reading: trained on the target's FIT
    ep = {n: clip_epochs(d, n, test_mode) for d, n in ((hf, 'hflung'), (spr, 'sprsound'))}
    print('clip epochs %s; targets %s' % (ep, {k: len(v[2]) for k, v in targets.items()}), flush=True)
    for seed in seeds:
        t0 = time.time(); z = {}
        models = {}
        for direc, (src, name) in src_of.items():
            tag, lr, K = phasechain(src, seed)
            clip, _ = train_clip(src, src.idx(FIT), seed, ep[name])
            models[direc] = (tag, lr, K, clip, majority(src))
        own_clip = {'hf2spr': models['spr2hf'][3], 'spr2hf': models['hf2spr'][3]}   # the target's own-dataset clip model
        for tname, (direc, tgt, idx) in targets.items():
            tag, lr, K, clip, const = models[direc]
            src, sname = src_of[direc]
            z[f'{tname}_y'] = tgt.diag.cpu().numpy()[idx]; z[f'{tname}_patient'] = np.asarray(tgt.patient[idx]); z[f'{tname}_idx'] = idx
            z[f'{tname}_pc'] = pc_predict(tag, lr, K, tgt, idx)
            z[f'{tname}_clip'] = clip_predict(clip, tgt, idx)
            z[f'{tname}_sq'] = sq_predict(src, sname, seed, tgt, idx)
            z[f'{tname}_const'] = np.full(len(idx), const)
            z[f'{tname}_clip_own'] = clip_predict(own_clip[direc], tgt, idx)
            otag, olr, oK, _, oconst = models['spr2hf' if direc == 'hf2spr' else 'hf2spr']   # the target's own-dataset models
            z[f'{tname}_pc_own'] = pc_predict(otag, olr, oK, tgt, idx)
            z[f'{tname}_const_own'] = np.full(len(idx), oconst)
        z['part9_hash'] = part9_hash()
        np.savez_compressed(os.path.join(out_dir, f'tr_seed{seed}.npz'), **z)          # saved before anything is printed
        for tname in targets:
            y = z[f'{tname}_y']; ok = y != IGN
            print('seed %d %s: acc pc %.3f clip %.3f sq %.3f const %.3f | own-dataset: pc %.3f clip %.3f' % (
                seed, tname, *[(z[f'{tname}_{a}'][ok] == y[ok]).mean() for a in ('pc', 'clip', 'sq', 'const', 'pc_own', 'clip_own')]),
                flush=True)
        print('seed %d done [%.0fs]' % (seed, time.time() - t0), flush=True)
    print('TRANSFER_DONE', 'TEST' if test_mode else 'DEV', flush=True)


if __name__ == '__main__':
    main()
