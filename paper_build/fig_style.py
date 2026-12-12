"""Shared publication style for the paper's figures: Times (matches IEEEtran text), 8 pt, thin uniform lines, no
chart junk. Colours are the validated categorical pair (blue, orange); every series also differs in marker or line style
so the figures read in greyscale."""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt     # noqa: E402

BLUE, ORANGE, INK, GREY, LIGHT = '#1c5cab', '#c8322f', '#111111', '#6b6a66', '#c9c8c3'   # real output (blue) / annotation (red; the name ORANGE is historical) / ink / labels / grid
TRUE, VIOLET, GREEN, SHADE = '#3b3a37', '#6250d6', '#008300', '#ecebe7'          # true value (neutral) / detection step / findings step / would-fail shade


def apply():
    k = float(os.environ.get('FIG_SCALE', '1'))        # FIG_SCALE=1.8 for the poster versions
    plt.rcParams.update({
        'pdf.fonttype': 42, 'ps.fonttype': 42,
        'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'font.size': 8 * k, 'axes.labelsize': 8 * k, 'axes.titlesize': 8 * k,
        'xtick.labelsize': 7 * k, 'ytick.labelsize': 7 * k, 'legend.fontsize': 7 * k,
        'axes.linewidth': 0.6 * k, 'axes.edgecolor': INK, 'axes.labelcolor': INK,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'xtick.direction': 'out', 'ytick.direction': 'out', 'xtick.color': INK, 'ytick.color': INK,
        'axes.spines.top': False, 'axes.spines.right': False,
        'legend.frameon': False, 'legend.handlelength': 1.8, 'legend.borderaxespad': 0.2,
        'lines.linewidth': 1.0 * k, 'lines.markersize': 4 * k,
        'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    })
