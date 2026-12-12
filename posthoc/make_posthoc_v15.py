"""POST HOC readings for paper_v15 (after every part's single read; no new model was run; saved dev/out files and scored
summaries only). Writes LaTeX macros so each number in the text traces to this script.

  python posthoc/make_posthoc_v15.py <out.tex>

Pv macros:
  AccPerfRealHS   adults to children, transferred state: accuracy of the consumer fitted on annotated findings, read on
                  the pipeline's real output (v01r_own at (0, 0))
  MajPredHS       share (%) of records on which the matched consumer (v00 at (0, 0)) predicted the majority label
  TextbookSegHS   share (%) of adult-to-child files in which the textbook rule (consumer fit on own output) named
                  boundaries at the transferred state (DEV choice)
  MatchedRightHS, TextbookRightHS, AlwaysFindRightHS   share (%) of those files in which the rule's choice was the better
                  corner on OUT (definition of posthoc_part12_rules.py: ties count as boundaries)
  GapWithinR      Pearson r of the development over-credit gap and the held-out gain after centring each direction
  GapPooledR      the same without centring (150 runs)
  GapLungFire, GapLungFired, GapLungNoFire   lungs (Parts 12-13): runs where the development gap exceeded 0.02, mean
                  held-out gain there, mean held-out gain where it did not
  GapNoFireECG    ECG (Part 15): mean held-out gain in runs where the 0.02 rule did not fire
  RatioOwn{AC,CA,SM,MS}, RatioPerf{...}   C_own / D* and D* / C_perf (accuracy) per direction: the two ratios the
                  linear-Gaussian proposition equates with the step's reliability
"""
import glob
import json
import os
import re
import sys

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IGN = -100


def acc(z, k, i=0, j=0):
    ok = z['y'] != IGN
    return float((z[k][i, j][ok] == z['y'][ok]).mean())


def gap(z):
    return acc(z, 'v00') - acc(z, 'v01r_own')


def main():
    out = sys.argv[1]
    M = {}
    # adults to children (Part 12, hf2spr)
    fo = sorted(glob.glob(os.path.join(R, 'artifacts/part12/crosspop/cf/crosspop_hf2spr_s*_g*_out.npz')))
    perf_real, maj, tb_seg, right = [], [], [], {'matched': [], 'textbook': [], 'find': []}
    for f in fo:
        zo, zd = np.load(f), np.load(f.replace('_out.npz', '_dev.npz'))
        y = zo['y']; ok = y != IGN
        perf_real.append(acc(zo, 'v01r_own'))
        vals, cnt = np.unique(y[ok], return_counts=True)
        maj.append(float((zo['v00'][0, 0][ok] == vals[cnt.argmax()]).mean()))
        a0 = acc(zd, 'v00')
        ch = {'textbook': 'seg' if acc(zd, 'v10') - a0 > acc(zd, 'v01') - a0 else 'lab',
              'matched': 'seg' if acc(zd, 'v10r') - a0 > acc(zd, 'v01r') - a0 else 'lab', 'find': 'lab'}
        tb_seg.append(ch['textbook'] == 'seg')
        last = zo['v00'].shape[0] - 1                                   # full target annotation of the step
        go = {'seg': acc(zo, 'v00', last, 0), 'lab': acc(zo, 'v00', 0, last)}
        better = max(go, key=go.get)            # as posthoc_part12_rules.py (logged 2026-10-11): ties go to 'seg'
        for k in right:
            right[k].append(ch[k] == better)
    M['AccPerfRealHS'] = '%.3f' % np.mean(perf_real)
    M['MajPredHS'] = '%.0f' % (100 * np.mean(maj))
    M['TextbookSegHS'] = '%.0f' % (100 * np.mean(tb_seg))
    M['MatchedRightHS'] = '%.0f' % (100 * np.mean(right['matched']))
    M['TextbookRightHS'] = '%.0f' % (100 * np.mean(right['textbook']))
    M['AlwaysFindRightHS'] = '%.0f' % (100 * np.mean(right['find']))

    # development gap against held-out gain
    pts = []
    for base, pat, rx in (('artifacts/part12/crosspop/cf', 'crosspop_*_s*_g*_out.npz', r'crosspop_(\w+?)_s\d'),
                          ('artifacts/part13/mca/cf', 'mca_*_s*_g*_out.npz', r'mca_(\w+?)_s\d'),
                          ('artifacts/part15/ecg15/cf', 'ecg15_*_s*_g*_out.npz', r'ecg15_(\w+?)_s\d')):
        for f in sorted(glob.glob(os.path.join(R, base, pat))):
            d = re.search(rx, os.path.basename(f)).group(1)
            if d in ('hf2spr', 'spr2hf', 'hf2icbhi', 'spr2icbhi', 'mit2sv', 'sv2mit'):
                pts.append((d, gap(np.load(f.replace('_out.npz', '_dev.npz'))), gap(np.load(f))))
    d = np.array([p[0] for p in pts]); x = np.array([p[1] for p in pts]); y = np.array([p[2] for p in pts])
    M['GapPooledR'] = '%.2f' % np.corrcoef(x, y)[0, 1]
    xc = np.concatenate([x[d == k] - x[d == k].mean() for k in np.unique(d)])
    yc = np.concatenate([y[d == k] - y[d == k].mean() for k in np.unique(d)])
    M['GapWithinR'] = '%.2f' % np.corrcoef(xc, yc)[0, 1]
    lung = ~np.isin(d, ['mit2sv', 'sv2mit']); fire = x > 0.02
    M['GapLungFire'] = '%d' % (lung & fire).sum()
    M['GapLungRuns'] = '%d' % lung.sum()
    M['GapLungFired'] = '%+.3f' % y[lung & fire].mean()
    M['GapLungNoFire'] = '%+.3f' % y[lung & ~fire].mean()
    M['GapNoFireECG'] = '%+.3f' % y[~lung & ~fire].mean()

    # the safe training rule: on DEV keep the matched consumer if its accuracy is at least the annotation-trained one's
    # (development gap >= 0), else the annotation-trained one; read on OUT against the status quo (annotation-trained)
    sel = []
    for base, pat, rx in (('artifacts/part12/crosspop/cf', 'crosspop_*_s*_g*_out.npz', r'crosspop_(\w+?)_s\d'),
                          ('artifacts/part13/mca/cf', 'mca_*_s*_g*_out.npz', r'mca_(\w+?)_s\d'),
                          ('artifacts/part15/ecg15/cf', 'ecg15_*_s*_g*_out.npz', r'ecg15_(\w+?)_s\d')):
        for f in sorted(glob.glob(os.path.join(R, base, pat))):
            dd = re.search(rx, os.path.basename(f)).group(1)
            if dd not in ('hf2spr', 'spr2hf', 'hf2icbhi', 'spr2icbhi', 'mit2sv', 'sv2mit'):
                continue
            zo, zd = np.load(f), np.load(f.replace('_out.npz', '_dev.npz'))
            m_, a_ = acc(zo, 'v00'), acc(zo, 'v01r_own')
            s_ = m_ if acc(zd, 'v00') - acc(zd, 'v01r_own') >= 0 else a_
            sel.append((dd, s_ - a_, s_ - m_, max(m_, a_) - s_))
    sd = np.array([q[0] for q in sel]); sv = np.array([q[1:] for q in sel], float)
    M['SafeMinusSq'] = '%+.3f' % sv[:, 0].mean()
    M['SafeMinusMatched'] = '%+.3f' % sv[:, 1].mean()
    M['SafeRegret'] = '%.3f' % sv[:, 2].mean()
    M['SafeWorstDir'] = '%+.3f' % min(sv[sd == k, 0].mean() for k in np.unique(sd))
    M['SafeWorstLoss'] = '%.3f' % max(0.0, -min(sv[sd == k, 0].mean() for k in np.unique(sd)))
    M['SafeBestDir'] = '%+.3f' % max(sv[sd == k, 0].mean() for k in np.unique(sd))
    M['SafeRuns'] = '%d' % len(sv)

    # Part 17: share of runs (both directions) in which the matched credit, on development patients, chose detection
    s17 = os.path.join(R, 'artifacts/part17/out/part17_summary.json')
    if os.path.exists(s17):
        D17 = json.load(open(s17))['decisions']
        for keep, name in (('50', 'Fifty'), ('30', 'Thirty'), ('20', 'Twenty'), ('10', 'Ten')):
            v = [x['detection'] for k, x in D17[keep].items() if k.endswith('|matched')]
            M['DetShare' + name] = '%.0f' % (100 * sum(v) / len(v))

    # the two ratios of the proposition, per direction (accuracy readings of the scored summaries)
    def ratios(summ, dr, own='credit_lab', dst='credit_lab_refit', perf='cperf_lab'):
        Rd = json.load(open(os.path.join(R, summ)))['readings']
        co, ds, cp = (Rd[k]['per_dir'][dr] for k in (own, dst, perf))
        return co / ds, ds / cp
    for tag, summ, dr in (('AC', 'artifacts/part12/out/part12_summary.json', 'hf2spr'),
                          ('CA', 'artifacts/part12/out/part12_summary.json', 'spr2hf'),
                          ('SM', 'artifacts/part15/out/part15_summary.json', 'sv2mit'),
                          ('MS', 'artifacts/part15/out/part15_summary.json', 'mit2sv')):
        a, b = ratios(summ, dr)
        M['RatioOwn' + tag] = '%.2f' % a; M['RatioPerf' + tag] = '%.2f' % b

    with open(out, 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('% POST HOC (posthoc/make_posthoc_v15.py), after every read; saved output only\n')
        for k, v in M.items():
            fh.write('\\newcommand{\\Pv%s}{%s}\n' % (k, v.replace('-', '\\textminus{}')))
    for k, v in M.items():
        print('%-18s %s' % (k, v))


if __name__ == '__main__':
    main()
