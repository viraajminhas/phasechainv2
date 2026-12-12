"""Part 15 ECG pipeline: beat detector (segmentation), beat classifier (labelling), presence features for the consumer.
Torch, small 1-D CNNs on 128-Hz single-lead 30-s windows (3840 samples). Deterministic given the seed.

Detector: per-frame (4 samples, 32 Hz) R-peak probability; trained with BCE on frames within +-1 frame (31 ms) of an
annotated R peak; decoded by local maxima above 0.5 at least 0.25 s apart. A detected beat matches an annotated one
within 150 ms (the usual QRS-detection tolerance), greedily by distance.
Classifier: 1-s waveform segment centred on the beat plus five RR features (previous and next RR, window mean RR, and
the two ratios), computed from whichever beat list is used (detected or annotated); 3 classes, class-weighted CE.
Presence (common space): [max P(S), max P(V), product] over the window's beats (0 if none)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FS = 128
HOP = 4                      # samples per detector frame
SEG = 128                    # classifier segment length (1 s)
TOL = int(0.15 * FS)         # matching tolerance, samples
MAXB = 96
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, 9, padding=4), nn.ReLU(), nn.Conv1d(16, 32, 9, padding=4, stride=2), nn.ReLU(),
            nn.Conv1d(32, 32, 9, padding=4, stride=2), nn.ReLU(), nn.Conv1d(32, 64, 9, padding=8, dilation=2), nn.ReLU(),
            nn.Conv1d(64, 64, 9, padding=16, dilation=4), nn.ReLU(), nn.Conv1d(64, 1, 1))

    def forward(self, x):                   # x [B, T] -> logits [B, T // HOP]
        return self.net(x[:, None])[:, 0]


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, 16, 7, padding=3), nn.ReLU(), nn.MaxPool1d(2), nn.Conv1d(16, 32, 7, padding=3), nn.ReLU(),
                                  nn.MaxPool1d(2), nn.Conv1d(32, 32, 5, padding=2), nn.ReLU(), nn.AdaptiveAvgPool1d(4))
        self.head = nn.Sequential(nn.Linear(32 * 4 + 5, 64), nn.ReLU(), nn.Linear(64, 3))

    def forward(self, seg, rr):
        return self.head(torch.cat([self.conv(seg[:, None]).flatten(1), rr], 1))


def frame_targets(r_peaks, T):
    nF = T // HOP
    tgt = np.zeros((len(r_peaks), nF), np.float32)
    for i, rp in enumerate(r_peaks):
        for s in rp[rp >= 0]:
            f = s // HOP
            tgt[i, max(0, f - 1):min(nF, f + 2)] = 1.0
    return tgt


def train_detector(x, r_peaks, seed, epochs=12, batch=64):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = Detector().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
    X = torch.as_tensor(x, device=DEV); Y = torch.as_tensor(frame_targets(r_peaks, x.shape[1]), device=DEV)
    pos = float(Y.mean().clamp(min=1e-3))
    for _ in range(epochs):
        m.train()
        for i in range(0, len(X), batch):
            idx = torch.as_tensor(rng.permutation(len(X))[:batch], device=DEV) if len(X) <= batch else torch.as_tensor(rng.permutation(len(X))[i:i + batch], device=DEV)
            out = m(X[idx])
            loss = F.binary_cross_entropy_with_logits(out, Y[idx], pos_weight=torch.tensor((1 - pos) / pos, device=DEV))
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return m


@torch.no_grad()
def detect(m, x, batch=128):
    """-> list of int arrays of detected R-peak sample positions per window."""
    out = []
    for i in range(0, len(x), batch):
        p = torch.sigmoid(m(torch.as_tensor(x[i:i + batch], device=DEV)))
        mx = F.max_pool1d(p[:, None], kernel_size=9, stride=1, padding=4)[:, 0]
        pk = (p == mx) & (p > 0.5)
        for row in pk.cpu().numpy():
            fr = np.flatnonzero(row)
            keep = []
            for f in fr:                                   # at least 0.25 s apart
                if not keep or (f - keep[-1]) * HOP >= int(0.25 * FS):
                    keep.append(f)
            out.append((np.array(keep, np.int64) * HOP + HOP // 2)[:MAXB])
    return out


def rr_features(peaks, T):
    if len(peaks) == 0:
        return np.zeros((0, 5), np.float32)
    rr = np.diff(peaks) / FS
    mean = float(rr.mean()) if len(rr) else 0.8
    prev = np.concatenate([[mean], rr]); nxt = np.concatenate([rr, [mean]])
    return np.stack([prev, nxt, np.full(len(peaks), mean), prev / max(mean, 1e-3), nxt / max(mean, 1e-3)], 1).astype(np.float32)


def segments(x_row, peaks):
    pad = np.pad(x_row, SEG)
    return np.stack([pad[p + SEG - SEG // 2: p + SEG + SEG // 2] for p in peaks]).astype(np.float32) if len(peaks) else np.zeros((0, SEG), np.float32)


def beat_inputs(x, peak_lists):
    S, R, owner = [], [], []
    for i, pk in enumerate(peak_lists):
        if len(pk):
            S.append(segments(x[i], pk)); R.append(rr_features(pk, x.shape[1])); owner.append(np.full(len(pk), i))
    if not S:
        return np.zeros((0, SEG), np.float32), np.zeros((0, 5), np.float32), np.zeros(0, np.int64)
    return np.concatenate(S), np.concatenate(R), np.concatenate(owner)


def train_classifier(x, r_peaks, beat_cls, seed, epochs=10, batch=256):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    peaks = [rp[rp >= 0] for rp in r_peaks]
    S, R, _ = beat_inputs(x, peaks)
    y = np.concatenate([bc[bc >= 0] for bc in beat_cls]).astype(np.int64)
    w = np.bincount(y, minlength=3).astype(np.float64); w = np.where(w > 0, w.sum() / np.maximum(w, 1) / 3, 0.0); w = np.clip(w, 0, 20)
    m = Classifier().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
    St, Rt, Yt = (torch.as_tensor(a, device=DEV) for a in (S, R, y))
    wt = torch.as_tensor(w, dtype=torch.float32, device=DEV)
    for _ in range(epochs):
        m.train()
        perm = rng.permutation(len(y))
        for i in range(0, len(y), batch):
            idx = torch.as_tensor(perm[i:i + batch], device=DEV)
            loss = F.cross_entropy(m(St[idx], Rt[idx]), Yt[idx], weight=wt)
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return m


@torch.no_grad()
def classify(m, x, peak_lists, batch=2048):
    """-> list of [n_beats, 3] probability arrays per window."""
    S, R, owner = beat_inputs(x, peak_lists)
    P = np.zeros((len(S), 3), np.float32)
    for i in range(0, len(S), batch):
        P[i:i + batch] = torch.softmax(m(torch.as_tensor(S[i:i + batch], device=DEV), torch.as_tensor(R[i:i + batch], device=DEV)), -1).cpu().numpy()
    out = [np.zeros((0, 3), np.float32) for _ in range(len(x))]
    for i in range(len(x)):
        out[i] = P[owner == i]
    return out


def presence(prob_lists):
    """[n, 3]: max P(S), max P(V) over the window's beats, and their product."""
    o = np.zeros((len(prob_lists), 3), np.float32)
    for i, p in enumerate(prob_lists):
        if len(p):
            o[i, 0] = p[:, 1].max(); o[i, 1] = p[:, 2].max(); o[i, 2] = o[i, 0] * o[i, 1]
    return o


def gold_presence_on(peak_lists, r_peaks, beat_cls):
    """findings substitution: each detected beat takes the class of the annotated beat it matches (within 150 ms), else
    normal; -> binary presence [n, 3]."""
    o = np.zeros((len(peak_lists), 3), np.float32)
    for i, pk in enumerate(peak_lists):
        rp, bc = r_peaks[i], beat_cls[i]
        rp, bc = rp[rp >= 0], bc[: (rp >= 0).sum()]
        s = v = 0.0
        for p in pk:
            if len(rp):
                j = int(np.argmin(np.abs(rp - p)))
                if abs(int(rp[j]) - int(p)) <= TOL:
                    s = max(s, float(bc[j] == 1)); v = max(v, float(bc[j] == 2))
        o[i] = (s, v, s * v)
    return o


def annotated_presence(beat_cls):
    o = np.zeros((len(beat_cls), 3), np.float32)
    for i, bc in enumerate(beat_cls):
        bc = bc[bc >= 0]
        o[i, 0] = float((bc == 1).any()); o[i, 1] = float((bc == 2).any()); o[i, 2] = o[i, 0] * o[i, 1]
    return o


def detection_f1(peak_lists, r_peaks):
    tp = npred = nann = 0
    for pk, rp in zip(peak_lists, r_peaks):
        rp = rp[rp >= 0]; npred += len(pk); nann += len(rp)
        used = set()
        for p in pk:
            if len(rp) == 0:
                break
            d = np.abs(rp - p); j = int(np.argmin(d))
            if d[j] <= TOL and j not in used:
                used.add(j); tp += 1
    return 2 * tp / max(1, npred + nann)


class E2E(nn.Module):
    """end-to-end baseline: 1-D CNN from the 30-s window to the window label (record labels only)."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(1, 16, 9, padding=4, stride=2), nn.ReLU(), nn.Conv1d(16, 32, 9, padding=4, stride=2), nn.ReLU(),
                                 nn.Conv1d(32, 64, 9, padding=4, stride=2), nn.ReLU(), nn.Conv1d(64, 64, 9, padding=4, stride=2), nn.ReLU(),
                                 nn.Conv1d(64, 64, 9, padding=4), nn.ReLU())
        self.head = nn.Linear(128, 4)

    def forward(self, x):
        h = self.net(x[:, None])
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1))


def train_e2e(x, y, seed, epochs=25, batch=64):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = E2E().to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
    w = np.bincount(y, minlength=4).astype(np.float64); w = np.where(w > 0, w.sum() / np.maximum(w, 1) / 4, 0.0); w = np.clip(w, 0, 20)
    X = torch.as_tensor(x, device=DEV); Y = torch.as_tensor(y, device=DEV); wt = torch.as_tensor(w, dtype=torch.float32, device=DEV)
    for _ in range(epochs):
        m.train()
        perm = rng.permutation(len(y))
        for i in range(0, len(y), batch):
            idx = torch.as_tensor(perm[i:i + batch], device=DEV)
            loss = F.cross_entropy(m(X[idx]), Y[idx], weight=wt)
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return m


@torch.no_grad()
def predict_e2e(m, x, batch=256):
    return np.concatenate([m(torch.as_tensor(x[i:i + batch], device=DEV)).argmax(-1).cpu().numpy() for i in range(0, len(x), batch)])
