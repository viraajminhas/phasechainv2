"""Forest table of the pre-registered tests behind the paper's claims that passed (Fig. 2; it replaced the former Table I): estimate
(dot) with 95% interval, grouped as in the table, with the exact estimate, interval and p printed at the right. Values are
read from the same LaTeX number files the text uses (paper_v17/numbers_*.tex), so figure and text cannot disagree. Three
panels because the units differ: log-loss (nats), the dilution statistics (unitless), and accuracy or net benefit. On every
row the shaded side is where the test would NOT pass (left of 0, or left of the non-inferiority margin; right of 0 for
the one test whose hypothesis is "below 0"), so a dot and interval on the white side is a pass at a glance.

  python make_fig_results.py <out.pdf>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import os
import re
import sys

import fig_style as FS

FS.apply()
import matplotlib.pyplot as plt     # noqa: E402
from matplotlib.patches import Rectangle    # noqa: E402

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(R, 'paper_v17')
BLUE, ORANGE, INK, GREY, LIGHT = FS.BLUE, FS.ORANGE, FS.INK, FS.GREY, FS.LIGHT
SHADE = '#e4e3de'


def macros():
    M = {}
    for f in glob.glob(os.path.join(PAPER, 'numbers*.tex')):
        for m in re.finditer(r'\\newcommand\{\\([A-Za-z]+)\}\{((?:[^{}]|\{[^{}]*\})*)\}', open(f, encoding='utf-8').read()):
            M[m.group(1)] = m.group(2)
    return M


def num(s):
    s = s.replace(r'\textminus{}', '-').replace('$<$', '<').replace('$', '').strip()
    return float(s.replace('<', ''))


# (block title, unit panel, rows); each row: code, label, macro base, pass direction ('>' above threshold, '<' below), threshold.
# B3's macro already includes its 0.01 non-inferiority margin, so its threshold is 0.
BLOCKS = [
    ('Textbook credit $\\leq$ matched credit (log-loss)', 'll', [
        ('T1', 'ICBHI, logistic consumer', 'PeQLo', '>', -0.02), ('T3', 'ICBHI, tree consumer', 'PeGQLo', '>', -0.02),
        ('Y1', 'ECG, beat classification', 'PhQLo', '>', -0.02), ('KL', 'ECG, beat detection', 'PkKL', '>', -0.02),
        ('GL', 'ECG, INCART, four directions', 'PwQLo', '>', -0.02)]),
    ('Annotation-trained credit $\\geq$ matched credit (log-loss)', 'll', [
        ('T2', 'ICBHI, logistic consumer', 'PeQHi', '>', -0.02), ('T4', 'ICBHI, tree consumer', 'PeGQHi', '>', -0.02),
        ('Y2', 'ECG, beat classification', 'PhQHi', '>', -0.02), ('KH', 'ECG, beat detection', 'PkKH', '>', -0.02),
        ('GH', 'ECG, INCART, four directions', 'PwQHi', '>', -0.02)]),
    ('Dilution result at a set reliability (statistic)', 'dl', [
        ('L0', 'Least squares: ratios within 0.10 of $\\lambda$', 'PqVZero', '>', 0.0),
        ('L1', 'Logistic: textbook-share slope minus 0.5', 'PqVOne', '>', 0.0),
        ('L4', 'Logistic: geometric mean within 1.25$\\times$', 'PqVFour', '>', 0.0),
        ('J1', 'Logistic: $C$ moves the upper bound only', 'PjJOne', '>', 0.0),
        ('J2', 'Logistic, noisy label: slopes nearer 1', 'PjJTwo', '>', 0.0)]),
    ('Consumer training: gain over the status quo (accuracy)', 'ac', [
        ('Y3', 'ECG, real-output consumer', 'PhEOne', '>', 0.0), ('G1', 'ECG, INCART, real-output consumer', 'PwEOne', '>', 0.0),
        ('KS', 'ECG, weak detector, safe selection', 'PkSOne', '>', -0.02), ('GS', 'ECG, INCART, safe selection', 'PwSOne', '>', -0.02),
        ('B3', 'ECG, safe choice in net benefit', 'PnNThree', '>', 0.0)]),
    ('Attribution, adults to children (accuracy)', 'ac', [
        ('R2', 'Realized gain minus textbook credit', 'PcRTwo', '>', 0.0), ('R4', 'Matched minus textbook credit', 'PcRFour', '>', 0.0),
        ('R3', 'Textbook choice minus findings ($<0$)', 'PcRThree', '<', 0.0)]),
    ('Choosing the step to re-annotate (accuracy)', 'ac', [
        ('R1', 'Lungs, findings minus boundaries', 'PcROne', '>', 0.0), ('R5', 'Lungs, the same by matched credit', 'PcRFive', '>', 0.0),
        ('KA', 'ECG, weak detector, vs always findings', 'PkKOne', '>', 0.0)]),
    ('Pipeline vs an end-to-end model (accuracy)', 'ac', [
        ('Z2', 'Lungs, findings re-annotated', 'PgWTwo', '>', -0.02)]),
]
PANELS = [('ll', 'nats', (-0.1, 1.4)), ('dl', 'statistic', (-0.05, 0.9)), ('ac', 'accuracy or net benefit', (-0.06, 0.5))]
LEFT, WIDTH = 0.49, 0.235         # plot strip in figure coordinates
X_CODE, X_LABEL, X_EST, X_INT = 0.005, 0.052, 0.815, 0.825


def main():
    M = macros()
    rows = []
    for title, panel, rs in BLOCKS:
        rows.append((panel, 'head', title))
        for code, label, base, d, thr in rs:
            rows.append((panel, 'row', code, label, num(M[base]), num(M[base + 'Lo']), num(M[base + 'Hi']), M[base + 'P'], d, thr))
    # vertical layout in row units: header rows, test rows, a larger gap where the unit panel changes (room for an axis)
    y, ys, prev = 0.0, [], None
    for r in rows:
        if r[1] == 'head' and ys:
            y -= 2.0 if r[0] != prev else 0.45
        prev = r[0]
        ys.append(y); y -= 1.0
    total = -y + 1.1
    H = 0.096 * total + 0.42
    fig = plt.figure(figsize=(3.45, H))
    top_pad, bot_pad = 0.045, 0.065
    fy = lambda yy: bot_pad + (1 - top_pad - bot_pad) * (total - 0.5 + yy) / total
    txt = fig.add_axes([0, 0, 1, 1]); txt.axis('off'); txt.set_xlim(0, 1); txt.set_ylim(0, 1)
    txt.set_zorder(10); txt.patch.set_alpha(0)   # labels and block titles draw over the plot strips
    # column headers and a rule
    yh = fy(1.35)
    txt.text(X_CODE, yh, 'test', fontsize=5.6, color=GREY, va='center', ha='left', style='italic')
    txt.text(X_EST, yh, 'estimate', fontsize=5.6, color=GREY, va='center', ha='right', style='italic')
    txt.text(X_INT, yh, '[95% interval]', fontsize=5.6, color=GREY, va='center', ha='left', style='italic')
    txt.plot([0, 1], [fy(0.78)] * 2, color=GREY, lw=0.5)
    for panel, unit, xlim in PANELS:
        idx = [i for i, r in enumerate(rows) if r[0] == panel]
        top, bot = ys[idx[0]] + 0.5, ys[idx[-1]] - 0.5
        ax = fig.add_axes([LEFT, fy(bot), WIDTH, fy(top) - fy(bot)])
        ax.set_ylim(bot, top); ax.set_xlim(*xlim)
        for s in ('top', 'right', 'left'):
            ax.spines[s].set_visible(False)
        ax.spines['bottom'].set_color(GREY); ax.spines['bottom'].set_linewidth(0.5)
        ax.set_yticks([]); ax.tick_params(axis='x', labelsize=5.2, pad=1.2, length=1.8, color=GREY, labelcolor=INK)
        ax.set_xlabel(unit, fontsize=5.4, labelpad=1.0, color=GREY)
        for i in idx:
            r = rows[i]; yy = ys[i]
            if r[1] == 'head':
                continue
            _, _, code, label, est, lo, hi, p, d, thr = r
            col = BLUE if d == '>' else FS.TRUE
            # the side where the test would not pass, per row
            if d == '>':
                ax.add_patch(Rectangle((xlim[0], yy - 0.5), thr - xlim[0], 1.0, facecolor=SHADE, edgecolor='none', zorder=0))
            else:
                ax.add_patch(Rectangle((thr, yy - 0.5), xlim[1] - thr, 1.0, facecolor=SHADE, edgecolor='none', zorder=0))
            ax.plot([0, 0], [yy - 0.5, yy + 0.5], color=INK, lw=0.5, zorder=1)
            ax.plot([lo, hi], [yy, yy], color=col, lw=1.2, zorder=3, solid_capstyle='butt')
            ax.plot([est], [yy], marker='o', ms=3.2, color=col, zorder=4)
    for i, r in enumerate(rows):
        yy = fy(ys[i])
        if r[1] == 'head':
            txt.text(X_CODE, yy, r[2], fontsize=5.9, style='italic', color=INK, va='center', ha='left')
            continue
        _, _, code, label, est, lo, hi, p, d, thr = r
        txt.text(X_CODE, yy, code, fontsize=5.9, color=INK, va='center', ha='left')
        txt.text(X_LABEL, yy, label, fontsize=5.9, color=INK, va='center', ha='left')
        txt.text(X_EST, yy, '%+.3f' % est, fontsize=5.5, color=INK, va='center', ha='right')
        txt.text(X_INT, yy, '[%+.3f, %+.3f]' % (lo, hi), fontsize=5.5, color=GREY, va='center', ha='left')
    fig.savefig(sys.argv[1])
    print('p values:', '; '.join('%s %s' % (r[2], r[7].replace('$<$', '<')) for r in rows if r[1] == 'row'))
    print('wrote', sys.argv[1], len([r for r in rows if r[1] == 'row']), 'tests; height %.2f in' % H)


if __name__ == '__main__':
    main()
