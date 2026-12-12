"""One-time frozen-encoder feature cache (CPU).

The encoder is frozen and deterministic, and the training recipe applies no audio-level
augmentation (SpecAugment/mixup/Patch-Mix all disabled in configs/lung.yaml), so caching
encoder(audio) once reproduces exactly what the classifier and verifier see.

Uses the repo's own ASTEncoder class, so windowing and frequency pooling are identical:
20 s @ 16 kHz -> 2 non-overlapping 10.24 s windows -> 202 frames x 768-d (~9.86 Hz).

Outputs (C:/Projects/PhaseChainV3/feats/):
  ids.json                      recording ids, in order
  {tag}.npy   float32 [920, 202, 768]
where tag = 'sam'      : AudioSet AST overlaid with the ICBHI-AST-SAM checkpoint (paper backbone;
                         pretrained on the ICBHI training split, i.e. contaminated)
            'audioset' : plain MIT/ast-finetuned-audioset-10-10-0.4593 (never saw ICBHI)
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys
import time

import numpy as np
import torch

REPO = r'.'
OUT = r'C:/Projects/PhaseChainV3/feats'
HF_CACHE = r'C:/Projects/PhaseChainV3/hf_cache'
HF_ID = 'MIT/ast-finetuned-audioset-10-10-0.4593'
SAM = os.path.join(REPO, 'checkpoints', 'sam_backbone', 'best_sota_model.pth')

sys.path.insert(0, REPO)
from models.encoder import ASTEncoder  # noqa: E402


def main(tags):
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(HF_CACHE, exist_ok=True)
    z = np.load(os.path.join(REPO, 'step_labels', 'icbhi_audio.npz'))
    ids = sorted(z.keys())
    json.dump(ids, open(os.path.join(OUT, 'ids.json'), 'w'))
    print('recordings:', len(ids), flush=True)
    torch.set_grad_enabled(False)
    for tag in tags:
        dst = os.path.join(OUT, tag + '.npy')
        if os.path.exists(dst):
            print('exists, skipping', dst, flush=True)
            continue
        enc = ASTEncoder(HF_ID, cache_dir=HF_CACHE, freeze=True,
                         backbone_pth=SAM if tag == 'sam' else None).eval()
        print('[%s] frames_per_sec=%.4f n_time=%d n_freq=%d'
              % (tag, enc.frames_per_sec, enc.n_time_patches, enc.n_freq_patches), flush=True)
        feats = np.zeros((len(ids), 2 * enc.n_time_patches, enc.d_model), dtype=np.float32)
        t0 = time.time()
        B = 6
        for i in range(0, len(ids), B):
            a = np.stack([z[k].astype(np.float32) for k in ids[i:i + B]])
            f = enc(torch.from_numpy(a))
            assert f.shape[1:] == feats.shape[1:], f.shape
            feats[i:i + B] = f.numpy()
            if (i // B) % 10 == 0:
                el = time.time() - t0
                done = i + len(a)
                print('[%s] %d/%d  %.0fs elapsed, ~%.0f min left'
                      % (tag, done, len(ids), el, el / done * (len(ids) - done) / 60), flush=True)
        np.save(dst + '.tmp.npy', feats)
        os.replace(dst + '.tmp.npy', dst)
        print('[%s] saved %s %s  finite=%s' % (tag, dst, feats.shape, bool(np.isfinite(feats).all())),
              flush=True)
        del enc
    print('CACHE_DONE', flush=True)


if __name__ == '__main__':
    main(sys.argv[1:] or ['sam', 'audioset'])
