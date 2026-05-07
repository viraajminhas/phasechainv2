"""Download the Atakanisik/ICBHI-AST-SAM pretrained backbone.

This is the AST checkpoint from arXiv 2512.22564 (Dec 2025), trained with
Sharpness-Aware Minimization on ICBHI 2017. Reported ICBHI score: 0.6810
(Se 0.6831 / Sp 0.6789) -- higher than Patch-Mix CL (0.624) and every other
published baseline as of May 2026.

We use it as a frozen encoder backbone. Our cycle aggregator + PRM go on top.
This is standard pretrained-backbone usage; we cite the original paper.

Usage:
    python -m scripts.download_sam_backbone
    # Saves to checkpoints/sam_backbone/best_sota_model.pth (~344 MB)
"""

from __future__ import annotations
import os
import sys
import urllib.request
from pathlib import Path

URL = 'https://huggingface.co/Atakanisik/ICBHI-AST-SAM/resolve/main/best_sota_model.pth'
TARGET_DIR = Path('checkpoints/sam_backbone')
TARGET_PATH = TARGET_DIR / 'best_sota_model.pth'


def download():
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    if TARGET_PATH.exists() and TARGET_PATH.stat().st_size > 100_000_000:
        print(f'Already downloaded: {TARGET_PATH} ({TARGET_PATH.stat().st_size / 1e6:.0f} MB)')
        return

    print(f'Downloading {URL} -> {TARGET_PATH}')

    def hook(blocks, block_size, total):
        downloaded = blocks * block_size
        if total > 0:
            pct = 100 * downloaded / total
            sys.stdout.write(f'\r  {downloaded/1e6:.0f} / {total/1e6:.0f} MB ({pct:.1f}%)')
            sys.stdout.flush()

    urllib.request.urlretrieve(URL, TARGET_PATH, reporthook=hook)
    print(f'\n  Saved to {TARGET_PATH} ({TARGET_PATH.stat().st_size / 1e6:.0f} MB)')


def inspect():
    """Print state_dict keys to understand the checkpoint structure."""
    import torch
    state = torch.load(TARGET_PATH, map_location='cpu', weights_only=False)
    if isinstance(state, dict) and 'state_dict' in state:
        sd = state['state_dict']
    elif isinstance(state, dict) and 'model' in state:
        sd = state['model']
    else:
        sd = state

    print(f'\nState dict has {len(sd)} keys.')
    print('First 20 keys:')
    for k in list(sd.keys())[:20]:
        v = sd[k]
        shape = tuple(v.shape) if hasattr(v, 'shape') else type(v)
        print(f'  {k}: {shape}')
    print('...')
    print('Last 5 keys:')
    for k in list(sd.keys())[-5:]:
        v = sd[k]
        shape = tuple(v.shape) if hasattr(v, 'shape') else type(v)
        print(f'  {k}: {shape}')


if __name__ == '__main__':
    download()
    inspect()
