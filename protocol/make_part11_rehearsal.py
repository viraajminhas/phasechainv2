"""Part 11 rehearsal analysis, VALIDATION only: M1-M4 estimates with the frozen scorer's statistics (seed then patient
bootstrap on validation), the contrasts and readings, discordance rates for the power rule of thumb, and the constants
file (seed list).   python make_part11_rehearsal.py <rehearsal_dir> <out.json>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import score_part11 as SC      # noqa: E402


def main():
    d, out = sys.argv[1], sys.argv[2]
    Z = {(int(os.path.basename(f)[len('misled_seed'):-4]), 0): dict(np.load(f))
         for f in sorted(glob.glob(os.path.join(d, 'misled_seed*.npz')))}
    assert Z, 'no rehearsal files in %s' % d
    h = SC.GATE.part11_hash()
    for k, z in Z.items():
        assert str(z.get('part11_hash')) == h, 'rehearsal file for seed %d carries hash %s, current code %s' % (k[0], z.get('part11_hash'), h)
    rng = np.random.default_rng(11)
    est, con = {}, {}
    for k, side in (('M1', 'greater'), ('M2', 'greater'), ('M3', 'less'), ('M4', 'greater')):
        est[k] = SC.T_stat(SC.rows_for(Z, k), 4000, rng, side)
        print('%s: %+.4f [%+.4f, %+.4f] p %.4f' % (k, est[k]['T'], est[k]['lo'], est[k]['hi'], est[k]['p']))
    for k in SC.CONTRASTS:
        con[k] = SC.T_stat(SC.rows_for(Z, k), 4000, rng)
        print('  %s: %+.4f [%+.4f, %+.4f]' % (k, con[k]['T'], con[k]['lo'], con[k]['hi']))
    z0 = next(iter(Z.values()))
    ok = z0['y'] != SC.IGN
    acc = lambda key, i=None: float(np.mean([SC.correct(z, key, i)[z['y'] != SC.IGN].mean() for z in Z.values()]))
    R = dict(sq_curve=[acc('sq_seg', i) for i in range(SC.FR)], sq_orc=acc('sq_orc'), sq_det=acc('sq_det'),
             lrn_lo=acc('lrn_seg_lo'), lrn_hi=acc('lrn_seg_hi'), lrn_orc=acc('lrn_orc'), lrn1_hi=acc('lrn1_seg_hi'),
             lrn1_orc=acc('lrn1_orc'), geo_orc=acc('geo_orc'), geo_det=acc('geo_det'),
             const=float(np.mean([(z['y'][z['y'] != SC.IGN] == z['const']).mean() for z in Z.values()])),
             seg_f1=np.mean([z['seg_f1'] for z in Z.values()], 0).tolist())
    disc = lambda a, b: float(np.mean([np.mean((SC.correct(z, *a) != SC.correct(z, *b))[z['y'] != SC.IGN]) for z in Z.values()]))
    R['q_curve'] = disc(('sq_seg', -1), ('sq_seg', 0)); R['q_m4'] = disc(('lrn_seg_lo',), ('sq_seg', -1))
    print('sq on S_f %s | sq annotated %.3f | sq detector %.3f | lrn S_1/16 %.3f, S_1 %.3f, annotated %.3f | lrn1 S_1 %.3f, '
          'annotated %.3f | geometry-only annotated %.3f, detector %.3f | majority %.3f | seg F1 %s | discordance curve %.2f, M4 %.2f' % (
              ' '.join('%.3f' % v for v in R['sq_curve']), R['sq_orc'], R['sq_det'], R['lrn_lo'], R['lrn_hi'], R['lrn_orc'],
              R['lrn1_hi'], R['lrn1_orc'], R['geo_orc'], R['geo_det'], R['const'], ' '.join('%.2f' % v for v in R['seg_f1']),
              R['q_curve'], R['q_m4']))
    json.dump(dict(run_seeds={'cf': [42, 123, 456, 789, 1234]}, rehearsal=est, contrasts=con, readings=R, part11_hash=h,
                   seeds=sorted(s for s, _ in Z), n_records=int(ok.sum()), n_patients=int(len(np.unique(z0['patient'][ok])))),
              open(out, 'w'), indent=1)
    print('wrote', out)


if __name__ == '__main__':
    main()
