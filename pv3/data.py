"""Dataset tensors for the cached-feature pipeline (ICBHI, SPRSound, CirCor).

Design rules (each one answers a defect found in the earlier pipeline):
  * Only cycles that END inside the cached audio window are used. The system never hears
    anything after the window, so later cycles are excluded from training, labels and metrics.
  * `gt_*` are ANNOTATED cycles (what steps 1/3/4 classify, per the standard protocol).
    `seg_*` are the rule-based DETECTOR's cycles (the step-2 output). They are separate
    tensors and are never mixed: step-2 verifier inputs may use only `F` and `seg_*`.
  * Step labels with no defined answer (no annotated cycle in the window, ignored class)
    are masked out rather than counted as wrong.
"""
from __future__ import annotations
import hashlib
import json
import os

import numpy as np
import torch

ROOT = r'C:\Projects\PhaseChainV3'
REPO = r'C:\Users\viraa\OneDrive\Documents\phasechain'
FPS = 101 / 10.24            # encoder frames per second (101 time patches per 10.24 s window)
IGN = -100
IOU_TAU = 0.5                # step-2 label threshold (as in the accepted paper)
FIND_TAU = 0.7               # step-3 label threshold (as in the accepted paper)

DS = {
    'icbhi':    dict(window=20.0, n_find=4, n_diag=8, max_gt=24, max_seg=16, n_phase=8,
                     find_w=[0.70, 0.85, 1.10, 1.35]),
    'sprsound': dict(window=20.0, n_find=7, n_diag=4, max_gt=24, max_seg=16, n_phase=8,
                     find_w=[0.5, 4.0, 1.2, 5.0, 3.5, 1.1, 4.5]),
    'circor':   dict(window=30.0, n_find=9, n_diag=3, max_gt=60, max_seg=64, n_phase=4,
                     find_w=None),
}
FIT, VAL, TEST = 0, 1, 2


def in_val(patient_id: int, frac: float = 0.20, seed: int = 42) -> bool:
    """Same deterministic patient hash the original repo uses for its validation carve."""
    h = int(hashlib.md5(f'val_split_{seed}_{patient_id}'.encode()).hexdigest(), 16)
    return (h % 1000) / 1000.0 < frac


def boundary_iou(ps, pe, pm, gs, ge, gm):
    """Symmetric cycle-boundary agreement between a predicted and an annotated segmentation.

    IoU of two cycles = overlap / (max(end) - min(start)). For every PREDICTED cycle take the best
    IoU against any annotated cycle and average (precision side); for every ANNOTATED cycle take
    the best IoU against any predicted cycle and average (recall side, which penalises missed
    cycles); return the mean of the two sides. 0 if either side is empty. The repo's original
    metric was the precision side alone, which never penalised a detector for missing cycles.
    Inputs [B, P] / [B, G] tensors with bool masks. Returns [B].
    """
    inter = (torch.minimum(pe[:, :, None], ge[:, None, :]) - torch.maximum(ps[:, :, None], gs[:, None, :])).clamp(min=0)
    union = torch.maximum(pe[:, :, None], ge[:, None, :]) - torch.minimum(ps[:, :, None], gs[:, None, :])
    iou = torch.where(union > 0, inter / union.clamp(min=1e-9), torch.zeros_like(inter))
    iou = iou.masked_fill(~gm[:, None, :], 0.0).masked_fill(~pm[:, :, None], 0.0)      # [B, P, G]
    n_p, n_g = pm.float().sum(1), gm.float().sum(1)
    prec = (iou.max(dim=2).values * pm.float()).sum(1) / n_p.clamp(min=1)
    rec = (iou.max(dim=1).values * gm.float()).sum(1) / n_g.clamp(min=1)
    out = 0.5 * (prec + rec)
    return torch.where((n_p > 0) & (n_g > 0), out, torch.zeros_like(out))


def frame_span(s, e, T):
    """Seconds -> [start_frame, end_frame) exactly as the repo's pooling, but never empty."""
    sf = (s * FPS).clamp(min=0, max=T - 1).long()
    ef = (e * FPS).clamp(min=1, max=T).long()
    ef = torch.maximum(ef, sf + 1)
    return sf, ef


class Data:
    def __init__(self, ds: str, backbone: str = 'audioset', device: str = 'cuda'):
        self.ds, self.backbone, self.dev = ds, backbone, device
        # A backbone tag may carry a training variant after '-': 'audioset-unw' = same features,
        # finding head trained WITHOUT class weights (ablation of the class-weighting effect).
        feat_tag, _, variant = backbone.partition('-')
        self.cfg = c = dict(DS[ds])
        if variant == 'unw':
            c['find_w'] = None
        elif variant:
            raise ValueError('unknown variant ' + variant)
        rows = [json.loads(l) for l in open(os.path.join(REPO, 'step_labels', f'{ds}_labels.jsonl'))]
        ids = json.load(open(os.path.join(ROOT, 'feats', f'{ds}_ids.json')))
        assert ids == [r['recording_id'] for r in rows], 'feature cache order does not match labels'
        self.ids = ids
        N = len(rows)
        self.F = torch.from_numpy(np.load(os.path.join(ROOT, 'feats', f'{ds}_{feat_tag}.npy'))).to(device)
        self.N, self.T = N, self.F.shape[1]
        W, G, P = c['window'], c['max_gt'], c['max_seg']

        split = np.zeros(N, dtype=np.int64)
        patient = np.zeros(N, dtype=np.int64)
        gt_s = np.full((N, G), -1.0, np.float32); gt_e = np.full((N, G), -1.0, np.float32)
        gt_m = np.zeros((N, G), bool); find = np.full((N, G), IGN, np.int64)
        phase = np.zeros((N, G), np.int64)
        sg_s = np.full((N, P), -1.0, np.float32); sg_e = np.full((N, P), -1.0, np.float32)
        sg_m = np.zeros((N, P), bool)
        diag = np.zeros(N, np.int64); qual = np.zeros(N, np.int64)
        n_drop_win = n_drop_cap = 0
        for i, r in enumerate(rows):
            pid = int(r['patient_id']); patient[i] = pid
            split[i] = TEST if r['split'] == 'test' else (VAL if in_val(pid) else FIT)
            keep = [(s, e, f) for (s, e), f in zip(r['gt_cycles'], r['step3_findings']) if e <= W + 1e-6]
            n_drop_win += len(r['gt_cycles']) - len(keep)
            n_drop_cap += max(0, len(keep) - G)
            keep = keep[:G]
            for j, (s, e, f) in enumerate(keep):
                gt_s[i, j], gt_e[i, j], gt_m[i, j], find[i, j] = s, e, True, int(f)
                phase[i, j] = 0 if len(keep) <= 1 else min(int(j * c['n_phase'] / len(keep)), c['n_phase'] - 1)
            pc = [(s, e) for (s, e) in r.get('pred_cycles', []) if e <= W + 1e-6][:P]
            for j, (s, e) in enumerate(pc):
                sg_s[i, j], sg_e[i, j], sg_m[i, j] = s, e, True
            diag[i] = int(r['step4_diagnosis']); qual[i] = int(r['step1_quality'])
        self.dropped_out_of_window, self.dropped_by_cap = n_drop_win, n_drop_cap

        t = lambda a: torch.from_numpy(a).to(device)
        self.split, self.patient = split, patient
        self.gt_s, self.gt_e, self.gt_m = t(gt_s), t(gt_e), t(gt_m)
        self.find, self.phase = t(find), t(phase)
        self.seg_s, self.seg_e, self.seg_m = t(sg_s), t(sg_e), t(sg_m)
        self.diag, self.qual = t(diag), t(qual)
        self.find_valid = self.gt_m & (self.find != IGN)

        # step-2 ground truth: detector cycles vs annotated cycles (label source ONLY)
        self.iou = boundary_iou(self.seg_s, self.seg_e, self.seg_m, self.gt_s, self.gt_e, self.gt_m)
        self.y2 = (self.iou >= IOU_TAU)
        self.y2_def = self.gt_m.any(1)

        self._pool_gt()
        self._pool_seg()

    @torch.no_grad()
    def _pool_seg(self):
        """The classifier's inputs when the DETECTOR's cycles are fed to it (the executed cascade):
        mean-pooled frames over detector cycles, capped at the aggregator's max_cycles, with the
        same positional phase bins the classifier was trained with."""
        N, G, T, K = self.N, self.cfg['max_gt'], self.T, self.cfg['n_phase']
        s, e, m = self.seg_s[:, :G], self.seg_e[:, :G], self.seg_m[:, :G]
        if s.shape[1] < G:
            pad = G - s.shape[1]
            s = torch.nn.functional.pad(s, (0, pad), value=-1.0); e = torch.nn.functional.pad(e, (0, pad), value=-1.0)
            m = torch.nn.functional.pad(m, (0, pad), value=False)
        n = m.sum(1)
        j = torch.arange(G, device=self.dev)[None, :].expand(N, -1)
        phase = torch.where(n[:, None] <= 1, torch.zeros_like(j), (j * K // n.clamp(min=1)[:, None]).clamp(max=K - 1))
        sf, ef = frame_span(s, e, T)
        ar = torch.arange(T, device=self.dev)
        Sm = torch.zeros(N, G, 768, dtype=torch.float16, device=self.dev)
        B = 32
        for i in range(0, N, B):
            f = self.F[i:i + B].float()
            mm = (ar[None, None, :] >= sf[i:i + B, :, None]) & (ar[None, None, :] < ef[i:i + B, :, None]) & m[i:i + B, :, None]
            mf = mm.float()
            Sm[i:i + B] = (torch.einsum('bgt,btd->bgd', mf, f) / mf.sum(-1, keepdim=True).clamp(min=1)).half()
        self.Smean, self.seg_phase, self.seg_mg = Sm, phase * m.long(), m

    @torch.no_grad()
    def _pool_gt(self):
        """Mean (classifier input, as in the repo) and max pooling of frames over annotated cycles."""
        N, G, T = self.N, self.cfg['max_gt'], self.T
        sf, ef = frame_span(self.gt_s, self.gt_e, T)
        ar = torch.arange(T, device=self.dev)
        Cm = torch.zeros(N, G, 768, dtype=torch.float16, device=self.dev)
        Cx = torch.zeros(N, G, 768, dtype=torch.float16, device=self.dev)
        B = 32
        for i in range(0, N, B):
            f = self.F[i:i + B].float()                                         # [b, T, D]
            m = (ar[None, None, :] >= sf[i:i + B, :, None]) & (ar[None, None, :] < ef[i:i + B, :, None])
            m = m & self.gt_m[i:i + B, :, None]                                  # [b, G, T]
            mf = m.float()
            mean = torch.einsum('bgt,btd->bgd', mf, f) / mf.sum(-1, keepdim=True).clamp(min=1)
            mx = torch.zeros_like(mean)
            for g in range(G):                                                   # keep peak memory small
                mg = m[:, g, :]
                if not mg.any():
                    continue
                v = f.masked_fill(~mg[:, :, None], float('-inf')).amax(dim=1)
                mx[:, g] = torch.where(mg.any(1, keepdim=True), v, torch.zeros_like(v))
            Cm[i:i + B] = mean.half(); Cx[i:i + B] = mx.half()
        self.Cmean, self.Cmax = Cm, Cx

    def idx(self, which: int) -> np.ndarray:
        return np.flatnonzero(self.split == which)

    def summary(self) -> str:
        s = self.split
        return ('%s/%s  N=%d T=%d | fit %d val %d test %d | patients fit %d val %d test %d | '
                'cycles used %d (dropped: out-of-window %d, cap %d) | step2 pos rate %.3f'
                % (self.ds, self.backbone, self.N, self.T, (s == FIT).sum(), (s == VAL).sum(), (s == TEST).sum(),
                   len(set(self.patient[s == FIT])), len(set(self.patient[s == VAL])), len(set(self.patient[s == TEST])),
                   int(self.gt_m.sum()), self.dropped_out_of_window, self.dropped_by_cap,
                   float(self.y2[self.y2_def].float().mean())))
