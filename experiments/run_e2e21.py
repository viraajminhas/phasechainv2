"""Part 21: a stronger end-to-end model. Part 16 compared the ported pipeline with an end-to-end model whose features were
frozen (Part 9's attention-pooling clip classifier over the frozen AST frames). Part 21 repeats the comparison against an
end-to-end model whose backbone is fine-tuned: the same AST (MIT/ast-finetuned-audioset-10-10-0.4593) with its top four
transformer blocks (8 to 11 of 12) and final layer norm trainable and its lower eight blocks frozen (their outputs cached
once per dataset by cache_ast8.py, exactly as the frozen features were computed), the same frequency pooling to frames,
and the same attention-pooling head (run_transfer.Clip). Trained on the target's record labels only, per (target, seed,
outer group g) of Parts 12-13 (the same splits, seeds and outcome rows as Part 16), read on OUT_g.

Training recipe (fixed in advance; nothing is tuned on outcome rows): AdamW, learning rate 2e-5 for the backbone blocks
and 1e-3 for the head, weight decay 0.01, batch 16 recordings, gradient clipping 1.0, bfloat16 autocast, cross-entropy;
at most 8 epochs with early stopping on an inner hold-out of 20% of the training patients (md5('part21inner_<patient>')
mod 100 < 20) by cross-entropy, patience 2, the best epoch's weights kept. Dropout 0.2 in the head as Part 16.

  python run_e2e21.py <target> <seed> [...]                REHEARSAL: FIT -> VAL (as Part 16)
  PV3_TEST=1 python run_e2e21.py cf <target> <seed> [...]  CROSS-FIT: {ROOT}/e2e21/cf/e2e21_<target>_s<seed>_g<g>.npz
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import copy
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import ASTModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import run_alloc as RA                                    # noqa: E402
import run_e2e16 as E16                                   # noqa: E402  (frozen: the same loaders and splits as Part 16)
import run_transfer as RT                                 # noqa: E402  (frozen: the clip head)
from pv3.data import ROOT, FIT, VAL, IGN                  # noqa: E402

TARGETS = E16.TARGETS
OUT = os.path.join(ROOT, 'e2e21')
CACHE = os.path.join(ROOT, 'ast8')
HF_ID = 'MIT/ast-finetuned-audioset-10-10-0.4593'
N_FROZEN = 8
HP = dict(lr_backbone=2e-5, lr_head=1e-3, wd=0.01, batch=16, max_epochs=8, patience=2, inner_frac=20, clip=1.0)
AUDIO_OF = {'icbhi_rec': 'icbhi', 'sprsound': 'sprsound', 'sprsound_intra': 'sprsound_intra', 'hflung': 'hflung'}   # by data.ds: the
# cross-fit SPRSound dataset is the intra-patient build (Part 12's sprsound_intra rows), which has its own row order and cache


def h100(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16) % 100


class Tail(torch.nn.Module):
    """blocks N_FROZEN..11 of the AST, its final layer norm, frequency pooling to frames, and the clip head"""
    def __init__(self, ast, n_out=4):
        super().__init__()
        self.blocks = torch.nn.ModuleList(ast.encoder.layer[N_FROZEN:])
        self.norm = ast.layernorm
        self.head = RT.Clip(n_out)

    def forward(self, h):                       # h [B, n_win, 1214, 768] -> logits [B, n_out]
        B, W = h.shape[:2]
        x = h.reshape(B * W, h.shape[2], h.shape[3])
        for blk in self.blocks:
            o = blk(x)
            x = o[0] if isinstance(o, (tuple, list)) else o              # transformers 5 returns a tensor, 4 a tuple
        x = self.norm(x)[:, 2:, :]
        x = x.reshape(B * W, 12, 101, 768).mean(1).reshape(B, W * 101, 768)
        return self.head(x)


def open_cache(t, data):
    ds = AUDIO_OF[data.ds]
    meta = json.load(open(os.path.join(CACHE, '%s_meta.json' % ds)))
    assert meta['ids'] == list(data.ids), 'cache order differs from the dataset'
    assert meta['n_frozen'] == N_FROZEN and meta['model'] == HF_ID
    return np.load(os.path.join(CACHE, '%s.npy' % ds), mmap_mode='r')


def batches(mm, idx, dev):
    h = torch.from_numpy(np.ascontiguousarray(mm[np.sort(idx)])).to(dev, non_blocking=True)
    return h


def train_tail(data, mm, idx, seed, dev='cuda'):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    y_all = data.diag.cpu().numpy()
    idx = idx[y_all[idx] != IGN]
    inner = np.array([h100('part21inner_%d' % p) < HP['inner_frac'] for p in data.patient[idx]])
    tr, ho = idx[~inner], idx[inner]
    ast = ASTModel.from_pretrained(HF_ID)
    model = Tail(ast).to(dev)
    del ast
    back = [p for n, p in model.named_parameters() if not n.startswith('head.')]
    head = [p for n, p in model.named_parameters() if n.startswith('head.')]
    opt = torch.optim.AdamW([dict(params=back, lr=HP['lr_backbone']), dict(params=head, lr=HP['lr_head'])], weight_decay=HP['wd'])
    y = torch.as_tensor(y_all, device=dev)
    best, best_loss, bad, curve = None, float('inf'), 0, []
    for ep in range(HP['max_epochs']):
        model.train()
        perm = rng.permutation(tr)
        for i in range(0, len(perm), HP['batch']):
            it = np.sort(perm[i:i + HP['batch']])
            h = torch.from_numpy(np.ascontiguousarray(mm[it])).to(dev)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(h)
            loss = F.cross_entropy(logits.float(), y[torch.as_tensor(it, device=dev)])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), HP['clip']); opt.step()
        hl = eval_loss(model, mm, ho, y, dev)
        curve.append(hl)
        if hl < best_loss - 1e-6:
            best_loss, bad = hl, 0
            best = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= HP['patience']:
                break
    model.load_state_dict(best)
    model.eval()
    return model, curve, int(np.argmin(curve)) + 1, len(tr), len(ho)


@torch.no_grad()
def eval_loss(model, mm, idx, y, dev):
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(idx), 32):
        it = np.sort(idx[i:i + 32])
        h = torch.from_numpy(np.ascontiguousarray(mm[it])).to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(h)
        tot += F.cross_entropy(logits.float(), y[torch.as_tensor(it, device=dev)], reduction='sum').item(); n += len(it)
    return tot / max(n, 1)


@torch.no_grad()
def predict(model, mm, idx, dev='cuda'):
    model.eval()
    out = np.zeros(len(idx), np.int64)
    order = np.argsort(idx)
    for i in range(0, len(idx), 32):
        pos = order[i:i + 32]; it = idx[pos]
        h = torch.from_numpy(np.ascontiguousarray(mm[it])).to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out[pos] = model(h).float().argmax(-1).cpu().numpy()
    return out


def main():
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    args = sys.argv[1:]
    mode = 'cf' if args[0] == 'cf' else 'rehearsal'
    t = args[1] if mode == 'cf' else args[0]
    seeds = [int(a) for a in (args[2:] if mode == 'cf' else args[1:])]
    assert t in TARGETS
    if mode == 'rehearsal' and os.environ.get('PV3_TEST') == '1':
        raise SystemExit('rehearsal mode never reads outcome rows; unset PV3_TEST')
    if mode == 'cf':
        if os.environ.get('PV3_TEST') != '1':
            raise SystemExit('cf mode requires PV3_TEST=1 (and the Part-21 freeze)')
        import part21_gate as GATE
        CONST = GATE.freeze_gate()
        assert seeds == CONST['run_seeds'][t], 'seeds differ from the frozen list'
        assert CONST['hp'] == HP, 'the recipe differs from the frozen constants'
    data = E16.load(t, mode)
    mm = open_cache(t, data)
    if mode == 'rehearsal':
        od = os.path.join(OUT, 'rehearsal'); os.makedirs(od, exist_ok=True)
        fit, val = data.idx(FIT), data.idx(VAL)
        for seed in seeds:
            t0 = time.time()
            m, curve, ep, ntr, nho = train_tail(data, mm, fit, seed * 100 + 21)
            pred = predict(m, mm, val)
            y = data.diag.cpu().numpy()[val]; ok = y != IGN
            np.savez_compressed(os.path.join(od, 'e2e21_%s_seed%d.npz' % (t, seed)), idx=val, y=y, e2e=pred, epochs=np.array(ep), curve=np.array(curve))
            print('%s seed %d [%.0fs] VALIDATION: best epoch %d of %d (hold-out losses %s; %d train, %d hold-out recordings), accuracy %.3f, majority %.3f' % (
                t, seed, time.time() - t0, ep, len(curve), ' '.join('%.3f' % c for c in curve), ntr, nho, (pred[ok] == y[ok]).mean(),
                (y[ok] == np.bincount(y[ok]).argmax()).mean()), flush=True)
            del m; torch.cuda.empty_cache()
        print('E2E21_DONE REHEARSAL', t, flush=True)
        return
    od = os.path.join(OUT, 'cf'); os.makedirs(od, exist_ok=True)
    if os.path.exists(os.path.join(od, 'SCORED.marker')):
        raise SystemExit('refused: outcomes were already scored')
    crashfix = os.environ.get('PV3_CRASHFIX') == '1'
    h = GATE.part21_hash()
    RA.start_marker(od, 'e2e21_' + t, seeds, crashfix)
    open(os.path.join(od, 'STARTED_e2e21_' + t), 'a').write('part21_hash %s\n' % h)
    for seed in seeds:
        for g in range(RA.G_OUT):
            fo = os.path.join(od, 'e2e21_%s_s%d_g%d.npz' % (t, seed, g))
            if os.path.exists(fo) and not crashfix:
                raise SystemExit('refused: %s exists' % fo)
            if os.path.exists(fo):
                continue
            t0 = time.time()
            fit, _, out_g = E16.splits(data, t, g)
            m, curve, ep, ntr, nho = train_tail(data, mm, fit, seed * 100 + 21 + 1000 * g)
            RA.save_atomic(fo, idx=out_g, y=data.diag.cpu().numpy()[out_g], e2e=predict(m, mm, out_g), epochs=np.array(ep), curve=np.array(curve),
                           part21_hash=h)
            print('%s seed %d group %d done [%.0fs] (outcomes saved, not printed; best epoch %d of %d)' % (t, seed, g, time.time() - t0, ep, len(curve)), flush=True)
            del m; torch.cuda.empty_cache()
    print('E2E21_DONE CF', t, flush=True)


if __name__ == '__main__':
    main()
