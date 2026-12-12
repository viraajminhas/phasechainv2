"""One-time frozen-encoder feature extraction on the desktop GPU, for all three datasets.

The encoder is frozen and the training recipe applies no audio-level augmentation, so
encoder(audio) can be computed once and reused by every classifier and verifier run.

Two backbones are extracted from the same mel inputs:
  audioset : plain MIT/ast-finetuned-audioset-10-10-0.4593. Never saw ICBHI, SPRSound or CirCor.
  sam      : the same model overlaid with the ICBHI-AST-SAM checkpoint (pretrained on the ICBHI
             training split, so contaminated for ICBHI; clean for SPRSound and CirCor).

Uses the repo's own ASTEncoder so windowing and frequency pooling are identical to the paper's
pipeline: non-overlapping 10.24 s windows, 101 time patches each, mean over 12 frequency patches.

Output (C:/Projects/PhaseChainV3/feats): {ds}_{tag}.npy float16 [N, T, 768], {ds}_ids.json
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys
import time

import numpy as np
import torch

REPO = r'.'
OUT = r'C:\Projects\PhaseChainV3\feats'
HF_ID = 'MIT/ast-finetuned-audioset-10-10-0.4593'
SAM = os.path.join(REPO, 'checkpoints', 'sam_backbone', 'best_sota_model.pth')

os.chdir(REPO)
sys.path.insert(0, REPO)
from models.encoder import ASTEncoder          # noqa: E402
from data.audio_cache import DEFAULT_AUDIO_CACHE_ROOT  # noqa: E402


def verify_sam_loaded(enc_sam, enc_base):
    """Fail loudly unless the SAM transformer blocks really replaced the AudioSet ones."""
    sd, bd = enc_sam.model.state_dict(), enc_base.model.state_dict()
    ck = torch.load(SAM, map_location='cpu', weights_only=False)
    for k in ('state_dict', 'model', 'model_state_dict'):
        if isinstance(ck, dict) and k in ck and isinstance(ck[k], dict):
            ck = ck[k]
    ck = {(k[4:] if k.startswith('ast.') else k): v for k, v in ck.items()}
    shared = [k for k in sd if k in ck]
    n_match = sum(torch.equal(sd[k].cpu(), ck[k]) for k in shared)
    n_diff_from_base = sum(not torch.equal(sd[k], bd[k]) for k in sd)
    print('[verify] model keys %d | keys also in SAM ckpt %d | identical to ckpt %d | differ from AudioSet %d'
          % (len(sd), len(shared), n_match, n_diff_from_base), flush=True)
    assert len(shared) == len(sd) and n_match == len(sd), 'SAM overlay did not load every backbone tensor'
    assert n_diff_from_base > 150, 'SAM model is suspiciously close to the AudioSet model'


@torch.no_grad()
def main():
    os.makedirs(OUT, exist_ok=True)
    dev = 'cuda'
    cache = os.path.join(REPO, 'checkpoints', 'encoder_cache')
    encs = {
        'audioset': ASTEncoder(HF_ID, cache_dir=cache, freeze=True).to(dev).eval(),
        'sam': ASTEncoder(HF_ID, cache_dir=cache, freeze=True, backbone_pth=SAM).to(dev).eval(),
    }
    verify_sam_loaded(encs['sam'], encs['audioset'])
    e0 = encs['audioset']
    print('frames_per_sec %.6f  n_time %d  n_freq %d  window_samples %d'
          % (e0.frames_per_sec, e0.n_time_patches, e0.n_freq_patches, e0.window_samples), flush=True)

    for ds in ('icbhi', 'sprsound', 'circor'):
        if all(os.path.exists(os.path.join(OUT, '%s_%s.npy' % (ds, t))) for t in encs):
            print('skip', ds, '(done)', flush=True)
            continue
        rows = [json.loads(l) for l in open(os.path.join(REPO, 'step_labels', '%s_labels.jsonl' % ds))]
        ids = [r['recording_id'] for r in rows]
        json.dump(ids, open(os.path.join(OUT, '%s_ids.json' % ds), 'w'))
        adir = os.path.join(DEFAULT_AUDIO_CACHE_ROOT, ds)
        a0 = np.load(os.path.join(adir, ids[0] + '.npy'))
        n_win = max(1, (len(a0) + e0.window_samples - 1) // e0.window_samples)
        T = n_win * e0.n_time_patches
        out = {t: np.zeros((len(ids), T, e0.d_model), dtype=np.float16) for t in encs}
        t0 = time.time()
        B = 24
        for i in range(0, len(ids), B):
            audio = np.stack([np.load(os.path.join(adir, r + '.npy')).astype(np.float32) for r in ids[i:i + B]])
            assert audio.shape[1] == len(a0), 'variable audio length in ' + ds
            pad = n_win * e0.window_samples - audio.shape[1]
            if pad > 0:
                audio = np.pad(audio, ((0, 0), (0, pad)))
            windows = audio.reshape(-1, e0.window_samples)
            iv = e0.feature_extractor(list(windows), sampling_rate=16000, return_tensors='pt')['input_values'].to(dev)
            for tag, enc in encs.items():
                h = enc.model(input_values=iv).last_hidden_state[:, 2:, :]
                h = h.view(-1, enc.n_freq_patches, enc.n_time_patches, enc.d_model).mean(dim=1)
                h = h.reshape(len(audio), T, enc.d_model)
                out[tag][i:i + len(audio)] = h.float().cpu().numpy().astype(np.float16)
            if (i // B) % 20 == 0:
                el = time.time() - t0
                print('[%s] %d/%d  %.0fs' % (ds, i + len(audio), len(ids), el), flush=True)
        for tag in encs:
            dst = os.path.join(OUT, '%s_%s.npy' % (ds, tag))
            np.save(dst + '.tmp.npy', out[tag])
            os.replace(dst + '.tmp.npy', dst)
            f = out[tag].astype(np.float32)
            print('[%s/%s] saved %s finite=%s mean|x|=%.4f' % (ds, tag, f.shape, bool(np.isfinite(f).all()),
                                                               float(np.abs(f[:50]).mean())), flush=True)
    print('EXTRACT_DONE', flush=True)


if __name__ == '__main__':
    main()
