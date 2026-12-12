"""Part 8 data build: HF_Lung_V1 (Hsu et al., PLOS ONE 2021; CC BY 4.0) through the IDENTICAL preprocessing, rule-based
lung cycle detector and frozen AST encoder as the other datasets (the phasechain repo's own _process_one_record).

Definitions (fixed before any model is run on HF_Lung):
  units (gold "cycles")  : full breath cycles, one per labelled inhalation: [I_k.start, end_k], end_k = the next
                           inhalation's start if it begins within CAP = 4.0 s after I_k ends, else the end of the exhalation
                           joined to I_k (one starting between I_k.end - 0.1 s and I_k.end + 0.5 s), else I_k's end.
                           (Exhalations are labelled less completely than inhalations, 15,601 vs 27,223 in train; the cap
                           was chosen from train label coverage only: events in no unit 0.103, files whose unit findings
                           do not reproduce the record label 0.055, unit median 2.15 s; probe_hf_cycles.py.)
  unit finding (4 class) : 0 none, 1 crackle (DAS: label D), 2 wheeze-type (CAS: Wheeze, Rhonchi, Stridor), 3 both;
                           an event belongs to a unit if they overlap by >= min(0.1 s, half the event's duration).
  record label (4 class) : 0 Normal, 1 CAS, 2 DAS, 3 CAS & DAS, from ALL events of the file (as SPRSound defines it).
  quality                : 1 for every file (HF_Lung has no quality label).
  cluster ("patient")    : recording date x device (steth_yyyymmdd / trunc_yyyy-mm-dd); the README says files with the
                           same date are very likely from one subject. patient_id = a stable integer of that string.
Outputs (nothing existing is touched): audio cache {cache}/hflung/, labels C:/Projects/PhaseChainV3/hf/step_labels/
hflung_labels.jsonl (+ per-file events), features feats/hflung_audioset.npy + hflung_ids.json.
The TEST archive is not part of this build until Part 8 is frozen (mode 'test' then appends it as dataset hflung_test).

usage (desktop):  python build_hflung.py labels train | feats train | labels test | feats test
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

REPO = r'C:\Users\viraa\OneDrive\Documents\phasechain'
HF = r'C:\Users\viraa\datasets\HF_Lung_V1'
V3 = r'C:\Projects\PhaseChainV3'
OUT = os.path.join(V3, 'hf')
HF_ID = 'MIT/ast-finetuned-audioset-10-10-0.4593'
CAS = ('Wheeze', 'Rhonchi', 'Stridor')
KNOWN = {'I', 'E', 'D'} | set(CAS)
JOIN_GAP, JOIN_EARLY, MIN_OVERLAP, CAP = 0.5, 0.1, 0.1, 4.0

os.chdir(REPO)
sys.path.insert(0, REPO)


def t2s(t):
    h, m, s = t.split(':')
    return int(h) * 3600 + int(m) * 60 + float(s)


def cluster_of(stem):
    m = re.match(r'steth_(\d{8})_', stem)
    if m:
        return 'steth_' + m.group(1)
    m = re.match(r'trunc_(\d{4}-\d{2}-\d{2})-', stem)
    return 'trunc_' + m.group(1) if m else 'unknown_' + stem


def pid_of(cluster):
    return int(hashlib.md5(cluster.encode()).hexdigest()[:8], 16)


def parse(label_path, counter=None):
    ev = []
    for line in open(label_path, encoding='utf-8', errors='replace'):
        p = line.split()
        if not p:
            continue
        if len(p) != 3:
            raise ValueError('malformed label line in %s: %r' % (label_path, line))
        if p[0] not in KNOWN:
            raise ValueError('unknown label type %r in %s' % (p[0], label_path))
        if counter is not None:
            counter[p[0]] = counter.get(p[0], 0) + 1
        s, e = t2s(p[1]), t2s(p[2])
        if e > s:
            ev.append((p[0], s, e))
    return ev


def units_and_findings(ev):
    inh = sorted((s, e) for t, s, e in ev if t == 'I')
    exh = sorted((s, e) for t, s, e in ev if t == 'E')
    units = []
    for k, (s, e) in enumerate(inh):
        nxt = inh[k + 1][0] if k + 1 < len(inh) else None
        if nxt is not None and nxt - e <= CAP:
            end = nxt
        else:
            j = [x for x in exh if e - JOIN_EARLY <= x[0] <= e + JOIN_GAP]
            end = j[0][1] if j else e
        units.append((s, max(end, e)))
    adv = [(t, s, e) for t, s, e in ev if t == 'D' or t in CAS]
    finds = []
    for us, ue in units:
        hit = lambda kinds: any(t in kinds and min(ue, e) - max(us, s) >= min(MIN_OVERLAP, 0.5 * (e - s)) for t, s, e in adv)
        c, w = hit(('D',)), hit(CAS)
        finds.append(3 if c and w else 1 if c else 2 if w else 0)
    cas = any(t in CAS for t, _, _ in ev); das = any(t == 'D' for t, _, _ in ev)
    diag = 3 if cas and das else 1 if cas else 2 if das else 0
    return units, finds, diag


class Rec:
    pass


def records(split):
    root = os.path.join(HF, split)
    wavs, labels = {}, {}
    for dp, _, fs in os.walk(root):                 # the archive may unpack into a nested folder
        for f in fs:
            if f.endswith('_label.txt'):
                labels[f[:-10]] = os.path.join(dp, f)
            elif f.endswith('.wav'):
                wavs[f[:-4]] = os.path.join(dp, f)
    if set(wavs) != set(labels):
        raise ValueError('%s: %d wav files without labels, %d label files without wav' % (
            split, len(set(wavs) - set(labels)), len(set(labels) - set(wavs))))
    counter, out = {}, []
    for stem in sorted(wavs):
        ev = parse(labels[stem], counter)
        units, finds, diag = units_and_findings(ev)
        r = Rec()
        r.recording_id, r.wav_path, r.split = 'hf_' + stem, wavs[stem], split
        r.cluster = cluster_of(stem); r.patient_id = pid_of(r.cluster)
        r.cycles, r.cycle_findings, r.diagnosis_id, r.quality = units, finds, diag, 1
        r.events = ev
        out.append(r)
    print('%s: %d recordings; label type counts %s' % (split, len(out), dict(sorted(counter.items()))), flush=True)
    return out


def build_labels(split):
    from concurrent.futures import ProcessPoolExecutor
    from omegaconf import OmegaConf
    from data.build_step_labels import _process_one_record
    from data.audio_cache import DEFAULT_AUDIO_CACHE_ROOT
    cfg = OmegaConf.merge(OmegaConf.load('configs/base.yaml'), OmegaConf.load('configs/spr.yaml'))
    recs = records(split)
    meta = {r.recording_id: r for r in recs}
    if split != 'train':
        tr = {json.loads(l)['recording_id'] for l in open(os.path.join(OUT, 'hflung_train_rows.jsonl'))}
        clash = tr & set(meta)
        if clash:
            raise ValueError('%d %s recording ids collide with train (e.g. %s)' % (len(clash), split, sorted(clash)[:3]))
    adir = os.path.join(DEFAULT_AUDIO_CACHE_ROOT, 'hflung'); os.makedirs(adir, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    args = [(r, 'lung', cfg.audio.sample_rate, cfg.audio.window_sec, cfg.quality_gate.min_snr_db,
             cfg.quality_gate.min_cycles_detected, 'sprsound') for r in recs]          # 'sprsound' path: gt from rec.cycles, native quality
    out = os.path.join(OUT, f'hflung_{split}_rows.jsonl')
    t0, n, bad = time.time(), 0, []
    with open(out + '.tmp', 'w') as f, ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 4) - 2)) as ex:
        for rid, label, payload in ex.map(_process_one_record, args, chunksize=8):
            if label is None:
                bad.append((rid, payload)); continue
            np.save(os.path.join(adir, rid + '.npy'), payload)
            r = meta[rid]
            label.update(cluster=r.cluster, device=r.cluster.split('_')[0], events=r.events)
            f.write(json.dumps(label) + '\n'); n += 1
            if n % 1000 == 0:
                print('%d/%d %.0fs' % (n, len(args), time.time() - t0), flush=True)
    if bad:
        raise RuntimeError('%d %s recordings failed preprocessing: %s' % (len(bad), split, bad[:5]))
    os.replace(out + '.tmp', out)
    print('%s: %d rows -> %s' % (split, n, out), flush=True)


def extract(ids, adir, T_expected=None):
    import torch
    from models.encoder import ASTEncoder
    enc = ASTEncoder(HF_ID, cache_dir=os.path.join(REPO, 'checkpoints', 'encoder_cache'), freeze=True).to('cuda').eval()
    a0 = np.load(os.path.join(adir, ids[0] + '.npy'))
    n_win = max(1, (len(a0) + enc.window_samples - 1) // enc.window_samples)
    T = n_win * enc.n_time_patches
    assert T_expected is None or T == T_expected
    F = np.zeros((len(ids), T, enc.d_model), dtype=np.float16)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(ids), 24):
            audio = np.stack([np.load(os.path.join(adir, r + '.npy')).astype(np.float32) for r in ids[i:i + 24]])
            assert audio.shape[1] == len(a0), 'variable audio length'
            pad = n_win * enc.window_samples - audio.shape[1]
            if pad > 0:
                audio = np.pad(audio, ((0, 0), (0, pad)))
            iv = enc.feature_extractor(list(audio.reshape(-1, enc.window_samples)), sampling_rate=16000,
                                       return_tensors='pt')['input_values'].to('cuda')
            h = enc.model(input_values=iv).last_hidden_state[:, 2:, :]
            h = h.view(-1, enc.n_freq_patches, enc.n_time_patches, enc.d_model).mean(dim=1).reshape(len(audio), T, enc.d_model)
            F[i:i + len(audio)] = h.float().cpu().numpy().astype(np.float16)
            if (i // 24) % 80 == 0:
                print('feats %d/%d %.0fs' % (i + len(audio), len(ids), time.time() - t0), flush=True)
    return F


def build_feats(split):
    from data.audio_cache import DEFAULT_AUDIO_CACHE_ROOT
    adir = os.path.join(DEFAULT_AUDIO_CACHE_ROOT, 'hflung')
    rows = [json.loads(l) for l in open(os.path.join(OUT, f'hflung_{split}_rows.jsonl'))]
    os.makedirs(os.path.join(OUT, 'step_labels'), exist_ok=True)
    if split == 'train':
        F = extract([r['recording_id'] for r in rows], adir)
        name, all_rows = 'hflung', rows
    else:                      # combined dataset: train rows verbatim (same order, same features) + test rows
        tr = [json.loads(l) for l in open(os.path.join(OUT, 'step_labels', 'hflung_labels.jsonl'))]
        Ftr = np.load(os.path.join(V3, 'feats', 'hflung_audioset.npy'))
        F = np.concatenate([Ftr, extract([r['recording_id'] for r in rows], adir, Ftr.shape[1])])
        name, all_rows = 'hflung_test', tr + rows
    with open(os.path.join(OUT, 'step_labels', f'{name}_labels.jsonl'), 'w') as f:
        for r in all_rows:
            f.write(json.dumps(r) + '\n')
    json.dump([r['recording_id'] for r in all_rows], open(os.path.join(V3, 'feats', f'{name}_ids.json'), 'w'))
    np.save(os.path.join(V3, 'feats', f'{name}_audioset.npy'), F)
    print('%s: %d rows, features %s, finite %s' % (name, len(all_rows), F.shape, bool(np.isfinite(F.astype(np.float32)).all())), flush=True)
    print('BUILD_HF_DONE', flush=True)


if __name__ == '__main__':
    {'labels': build_labels, 'feats': build_feats}[sys.argv[1]](sys.argv[2])
