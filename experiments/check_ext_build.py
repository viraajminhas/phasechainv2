"""Sanity checks of the Part-7 external build, run BEFORE the Part-7 freeze; reads no model output on external data.
(1) Re-extract 48 BioCAS-2022 TRAIN recordings with build_spr_ext's encoder path and compare with the stored features.
(2) Load the combined dataset (asserts identical FIT/VAL recordings and features) and print per-set counts:
    recordings, patients, recordings with valid findings, record-labelled recordings, detector-cycle coverage.
usage (desktop): python check_ext_build.py"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = r'.'
V3 = r'C:\Projects\PhaseChainV3'


def check_features():
    import torch
    sys.path.insert(0, REPO); cwd = os.getcwd(); os.chdir(REPO)
    from models.encoder import ASTEncoder
    from data.audio_cache import DEFAULT_AUDIO_CACHE_ROOT
    os.chdir(cwd)
    ids = json.load(open(os.path.join(V3, 'feats', 'sprsound_ids.json')))
    rows = [json.loads(l) for l in open(os.path.join(REPO, 'step_labels', 'sprsound_labels.jsonl'))]
    pick = [i for i, r in enumerate(rows) if r['split'] == 'train'][:48]
    F = np.load(os.path.join(V3, 'feats', 'sprsound_audioset.npy'), mmap_mode='r')
    enc = ASTEncoder('MIT/ast-finetuned-audioset-10-10-0.4593', cache_dir=os.path.join(REPO, 'checkpoints', 'encoder_cache'),
                     freeze=True).to('cuda').eval()
    adir = os.path.join(DEFAULT_AUDIO_CACHE_ROOT, 'sprsound')
    T = F.shape[1]
    err = []
    with torch.no_grad():
        for i in range(0, len(pick), 24):
            idx = pick[i:i + 24]
            audio = np.stack([np.load(os.path.join(adir, ids[j] + '.npy')).astype(np.float32) for j in idx])
            n_win = T // enc.n_time_patches
            pad = n_win * enc.window_samples - audio.shape[1]
            if pad > 0:
                audio = np.pad(audio, ((0, 0), (0, pad)))
            iv = enc.feature_extractor(list(audio.reshape(-1, enc.window_samples)), sampling_rate=16000, return_tensors='pt')['input_values'].to('cuda')
            h = enc.model(input_values=iv).last_hidden_state[:, 2:, :]
            h = h.view(-1, enc.n_freq_patches, enc.n_time_patches, enc.d_model).mean(dim=1).reshape(len(audio), T, enc.d_model)
            new = h.float().cpu().numpy().astype(np.float16).astype(np.float32)
            old = np.asarray(F[idx]).astype(np.float32)
            err.append(np.abs(new - old).max(axis=(1, 2)) / (np.abs(old).max(axis=(1, 2)) + 1e-6))
    err = np.concatenate(err)
    print('(1) re-extracted 48 train recordings: max relative abs error %.2e, median %.2e' % (err.max(), np.median(err)))


def check_dataset():
    sys.path.insert(0, HERE)
    import run_external as RX
    from pv3.data import FIT, VAL, TEST, IGN
    data, ext_set = RX.load_ext_data()
    print('(2) FIT/VAL identical to Part 6: asserted OK; FIT %d, VAL %d, external %d' % (
        len(data.idx(FIT)), len(data.idx(VAL)), len(data.idx(TEST))))
    ev = data.idx(TEST)
    hf = (data.find_valid.sum(1) > 0).cpu().numpy(); diag = data.diag.cpu().numpy()
    nseg = data.seg_m.sum(1).cpu().numpy(); ngt = data.gt_m.sum(1).cpu().numpy()
    for yr in ('2023', '2024', '2025'):
        s = ev[ext_set[ev] == yr]
        print('   BioCAS %s: recordings %d, patients %d, with findings %d, record-labelled %d (classes %s), '
              'median detector cycles %.0f, median annotated units %.0f, zero detector cycles %d'
              % (yr, len(s), len(np.unique(data.patient[s])), hf[s].sum(), (diag[s] != IGN).sum(),
                 np.bincount(diag[s][diag[s] != IGN], minlength=4).tolist(), np.median(nseg[s]), np.median(ngt[s]), (nseg[s] == 0).sum()))
    print('   dropped annotated units outside the 20 s window: %d; by the cap: %d' % (data.dropped_out_of_window, data.dropped_by_cap))


if __name__ == '__main__':
    check_features()
    check_dataset()
