"""Generate Figure 4: backbone-pretraining contamination ablation (3-bar version).

Bars (val/test ICBHI gap):
  - v7 (frozen encoder + aggregator, ICBHI-AST-SAM overlay):  0.133
  - v10 (full FT, ICBHI-AST-SAM overlay):                     0.295
  - v10 (full FT, AudioSet-only, no overlay):                 0.010

The collapse from 0.295 -> 0.010 when the contaminated overlay is removed
isolates the contamination effect (~0.285 ICBHI) from full-FT capacity.
"""
from __future__ import annotations
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

REPO = Path(__file__).resolve().parents[1]
AUDIOSET_GAP_JSON = REPO / 'results_2026-05-10_verified' / 'icbhi_v10_audioset_only_gap.json'
OUT = REPO / 'figures' / 'fig4_contamination.pdf'

# v7 and v10-with-overlay gaps are the canonical paper values (A100 era).
v7_gap = 0.133
v10_overlay_gap = 0.295

# AudioSet-only gap from verified ablation JSON.
if AUDIOSET_GAP_JSON.exists():
    with open(AUDIOSET_GAP_JSON) as f:
        audioset_gap = float(json.load(f)['val_test_gap'])
else:
    audioset_gap = 0.010

labels = ['v7\n(frozen + agg.)\nICBHI-AST-SAM',
          'v10\n(full FT)\nICBHI-AST-SAM',
          'v10\n(full FT)\nAudioSet-only']
gaps = [v7_gap, v10_overlay_gap, audioset_gap]
colors = ['#3a7d44', '#c1272d', '#3b6cb7']

fig, ax = plt.subplots(figsize=(5.0, 3.4))
bars = ax.bar(labels, gaps, color=colors, edgecolor='black', linewidth=0.7, width=0.65)

ax.set_ylabel('Val/Test ICBHI score gap', fontsize=11)
ax.axhline(0, color='black', linewidth=0.5)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

for bar, g in zip(bars, gaps):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.008,
            f'{g:.3f}',
            ha='center', va='bottom', fontsize=10, fontweight='bold')

# Annotate the contamination delta with a U-shaped bracket above bars 2 and 3,
# clearly separated from the "0.295" value label (which extends ~0.015 above bar top).
contam = v10_overlay_gap - audioset_gap
y_bracket = 0.42
ax.plot([1, 1, 2, 2],
        [v10_overlay_gap + 0.045, y_bracket, y_bracket, audioset_gap + 0.045],
        color='#c1272d', lw=1.2)
ax.text(1.5, y_bracket + 0.008,
        f'$\\sim${contam:.3f} contamination effect',
        ha='center', va='bottom', color='#c1272d',
        fontsize=9, fontweight='bold')

# Extend y-limit to fit the raised bracket and label.
ax.set_ylim(0, 0.48)

ax.tick_params(axis='x', labelsize=9)
plt.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUT, bbox_inches='tight', dpi=300)
plt.savefig(OUT.with_suffix('.png'), bbox_inches='tight', dpi=200)
print(f'wrote {OUT}')
print(f'wrote {OUT.with_suffix(".png")}')
