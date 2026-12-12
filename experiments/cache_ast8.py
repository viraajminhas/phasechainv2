"""Part 21 cache build (no label, no outcome): the AST hidden states after its eighth transformer block for every window
of every recording of a dataset, from the cached 16-kHz audio, as float16 memmaps. Part 21 fine-tunes the top four
blocks and the final layer norm; the lower eight are frozen and have no dropout or augmentation, so their outputs are a
deterministic function of the audio and can be computed once. The same model, feature extractor, windowing and token
layout as cache_features.py (the frozen features of Parts 1-16 are these states after the remaining blocks, freq-pooled).

  python cache_ast8.py <dataset> [...]     dataset in icbhi, sprsound, hflung
Outputs {ROOT}/ast8/<ds>.npy  float16 [N, n_win, 1214, 768] (2 special tokens + 12 x 101 patches), <ds>_meta.json
(ids in order, shape, a sha256 over 64 evenly spaced recordings' states, model id, block index).
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
from transformers import ASTModel, AutoFeatureExtractor

ROOT = r'C:\Projects\PhaseChainV3'
AUDIO = os.environ.get('PHASECHAIN_AUDIO_CACHE', os.path.join(os.path.expanduser('~'), '.cache', 'phasechain', 'audio'))
HF_ID = 'MIT/ast-finetuned-audioset-10-10-0.4593'
N_FROZEN = 8                       # blocks 0..7 frozen and cached; 8..11 fine-tuned
WINDOW = 163840                    # 10.24 s at 16 kHz
N_TOK = 2 + 12 * 101
OUT = os.path.join(ROOT, 'ast8')


AUDIO_DIRS = {'sprsound_intra': ('sprsound_intra', 'sprsound')}      # the intra-patient build holds the 2022 train rows (audio
                                                                      # cached under sprsound) plus the intra-patient test rows


def ids_of(ds):
    return json.load(open(os.path.join(ROOT, 'feats', '%s_ids.json' % ds)))


def audio_path(ds, rid):
    for d in AUDIO_DIRS.get(ds, (ds,)):
        p = os.path.join(AUDIO, d, rid + '.npy')
        if os.path.exists(p):
            return p
    raise FileNotFoundError('%s: no cached audio for %s' % (ds, rid))


def main():
    os.makedirs(OUT, exist_ok=True)
    dev = 'cuda'
    fe = AutoFeatureExtractor.from_pretrained(HF_ID)
    model = ASTModel.from_pretrained(HF_ID).to(dev).eval()
    for ds in sys.argv[1:]:
        ids = ids_of(ds)
        path = os.path.join(OUT, '%s.npy' % ds); meta_path = os.path.join(OUT, '%s_meta.json' % ds)
        if os.path.exists(meta_path):
            print('skip', ds, '(done)', flush=True); continue
        a0 = np.load(audio_path(ds, ids[0]))
        n_win = max(1, (len(a0) + WINDOW - 1) // WINDOW)
        mm = np.lib.format.open_memmap(path + '.tmp.npy', mode='w+', dtype=np.float16, shape=(len(ids), n_win, N_TOK, 768))
        t0 = time.time(); B = 16
        with torch.no_grad():
            for i in range(0, len(ids), B):
                audio = np.stack([np.load(audio_path(ds, r)).astype(np.float32) for r in ids[i:i + B]])
                assert audio.shape[1] == len(a0), 'variable audio length in ' + ds
                pad = n_win * WINDOW - audio.shape[1]
                if pad > 0:
                    audio = np.pad(audio, ((0, 0), (0, pad)))
                windows = audio.reshape(-1, WINDOW)
                iv = fe(list(windows), sampling_rate=16000, return_tensors='pt')['input_values'].to(dev)
                h = model.embeddings(iv)
                for blk in model.encoder.layer[:N_FROZEN]:
                    o = blk(h)
                    h = o[0] if isinstance(o, (tuple, list)) else o      # transformers 5 returns a tensor, 4 a tuple
                mm[i:i + len(audio)] = h.view(len(audio), n_win, N_TOK, 768).to(torch.float16).cpu().numpy()
                if (i // B) % 25 == 0:
                    print('[%s] %d/%d  %.0fs' % (ds, i + len(audio), len(ids), time.time() - t0), flush=True)
        mm.flush(); del mm
        os.replace(path + '.tmp.npy', path)
        mm = np.load(path, mmap_mode='r')
        pick = np.linspace(0, len(ids) - 1, min(64, len(ids))).astype(int)
        sha = hashlib.sha256()
        for j in pick:
            sha.update(np.ascontiguousarray(mm[j]).tobytes())
        json.dump(dict(ids=ids, shape=list(mm.shape), dtype='float16', n_frozen=N_FROZEN, model=HF_ID, sample_sha256=sha.hexdigest(),
                       sample_rows=pick.tolist(), audio_len=int(len(a0)), n_win=int(n_win)), open(meta_path, 'w'), indent=1)
        print('wrote', path, mm.shape, '%.0fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
