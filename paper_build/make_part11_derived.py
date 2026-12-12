"""Part 11 derived point values pre-declared in the frozen text (Disclosures 2-3), computed from part11_summary.json after
the single read: the exact split of M2 (lrn's gain on S_1/16 cycles = M4 + Y; its loss on annotated cycles = M2 - M4 - Y),
the same matched-consumer contrast at S_1 (sq jump at S_1 minus lrn jump at S_1), and the draft's M3 contrast at ratio 0.25.
Point values only (no intervals), as the frozen text says. Macros prefix Pd.
  python make_part11_derived.py <part11_summary.json> <out_tex>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import sys


def main():
    S = json.load(open(sys.argv[1]))
    T = {k: v['T'] for k, v in S['tests'].items()}
    C = {k: v['T'] for k, v in S['contrasts'].items()}
    gain_lo = T['M4'] + C['sq_curve']                       # acc(lrn|S_1/16) - acc(sq|S_1/16)
    loss_orc = T['M2'] - gain_lo                            # acc(sq|ann) - acc(lrn|ann)
    lrn_jump_hi = C['lrn_jump_lo'] - C['lrn_curve']         # acc(lrn|ann) - acc(lrn|S_1)
    m2_hi = C['sq_jump_hi'] - lrn_jump_hi
    m3_draft = C['sq_curve'] - 0.25 * C['sq_jump_hi']
    share_lo = C['sq_curve'] / C['sq_jump_lo']              # learning-curve gain as a share of the S_1/16 credit
    R = S['readings']
    chk_gain = R['lrn_lo'] - R['sq_curve'][0]
    chk_loss = R['sq_orc'] - R['lrn_orc']
    assert abs(chk_gain - gain_lo) < 1e-9 and abs(chk_loss - loss_orc) < 1e-9, (chk_gain, gain_lo, chk_loss, loss_orc)
    f3 = lambda x: '%+.3f' % x
    M = [('PdGainLo', f3(gain_lo)), ('PdLossOrc', f3(loss_orc)), ('PdLrnJumpHi', f3(lrn_jump_hi)), ('PdMTwoHi', f3(m2_hi)),
         ('PdMThreeDraft', f3(m3_draft)), ('PdShareLo', '%d' % round(100 * share_lo)),
         ('PdLrnOverConst', f3(R['lrn_lo'] - R['const'])), ('PdSqHiOverConst', f3(R['sq_curve'][-1] - R['const']))]
    open(sys.argv[2], 'w').write('\n'.join('\\newcommand{\\%s}{%s}' % kv for kv in M) + '\n')
    print('\n'.join('%s = %s' % kv for kv in M))


if __name__ == '__main__':
    main()
