"""Paper table and extra macros for Parts 6 and 7 from compose_summary.json and external_summary.json (written by the
frozen scoring scripts; this script only formats, so neither scoring hash is touched).
usage: python make_tab_compose.py <final_dir> <out_dir>   -> tab_compose.tex, numbers_compose_extra.tex"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import os
import sys

DIGITS = dict(zip('0123456789', ['Zero', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine']))


def mname(*parts):
    s = 'Cc' + ''.join(p[:1].upper() + p[1:] for p in parts)
    return ''.join(DIGITS.get(ch, ch) for ch in s)


def main():
    src, out = sys.argv[1], sys.argv[2]
    S = json.load(open(os.path.join(src, 'compose_summary.json')))
    xp = os.path.join(src, 'external_summary.json')
    X = json.load(open(xp)) if os.path.exists(xp) else None
    names = [('icbhi', 'ICBHI', 'Icbhi'), ('sprsound', 'SPRSound', 'Sprsound'), ('circor', 'CirCor', 'Circor')]
    L = [r'\begin{tabular}{@{}lcccc@{}}', r'\toprule',
         r'findings F1 & status quo & guarded repair & PhaseChain & annotated \\', r'\midrule']
    for ds, nice, _ in [names[0], names[2], names[1]]:          # SPRSound last, so its later releases sit under it
        m = S[ds]['mean']
        L.append(r'%s & %.3f & %.3f & \textbf{%.3f} & %.3f \\' % (nice, m['sq_det_f1'], m['sc_f1'], m['cc_f1'], m['sq_orc_f1']))
    if X:
        for yr in ('2023', '2024', '2025'):
            m = X[yr]['mean']
            b = m['cc_f1'] > m['sq_det_f1']                      # bold = best arm without annotated cycles
            L.append(r'\quad %s$^{*}$ & %s & -- & %s & %.3f \\' % (
                yr, ('%.3f' if b else r'\textbf{%.3f}') % m['sq_det_f1'], (r'\textbf{%.3f}' if b else '%.3f') % m['cc_f1'],
                m['sq_orc_f1']))

    hp = os.path.join(src, 'hf_summary.json')
    HFS = json.load(open(hp)) if os.path.exists(hp) else None
    if HFS:                                                   # Part 8, fresh test: HF_Lung (dagger)
        m = HFS['mean']
        L.append(r'HF\_Lung$^{\dagger}$ & %.3f & -- & \textbf{%.3f} & %.3f \\' % (m['det_f1'], m['cc_f1'], m['orc_f1']))

    def rowd(nm, m, k):
        return r'%s & %.3f & %.3f & \textbf{%.3f} & %.3f \\' % (
            nm, m['const_' + k], m['sq_det_diag_' + k], m['cc_diag_' + k], m['sq_orc_diag_' + k])
    diag_sets = [('SPRSound', S['sprsound']['mean'])] + ([(r'\quad 2023$^{*}$', X['2023']['mean'])] if X else [])
    L += [r'\midrule', r'record label & constant & status quo & PhaseChain & annotated \\', r'\midrule']
    L += [rowd(nm + (' acc.' if nm == 'SPRSound' else ''), m, 'acc') for nm, m in diag_sets]
    if HFS:
        m = HFS['mean']
        L.append(r'HF\_Lung$^{\dagger}$ acc. & %.3f & %.3f & \textbf{%.3f} & %.3f \\' % (m['const_acc'], m['det_acc'], m['cc_acc'], m['orc_acc']))
    L += [rowd(nm + (' macro rec.' if nm == 'SPRSound' else ''), m, 'macro') for nm, m in diag_sets]
    if HFS:
        m = HFS['mean']
        L.append(r'HF\_Lung$^{\dagger}$ macro rec. & %.3f & %.3f & \textbf{%.3f} & %.3f \\' % (m['const_macro'], m['det_macro'], m['cc_macro'], m['orc_macro']))
    L += [r'\bottomrule', r'\end{tabular}']
    open(os.path.join(out, 'tab_compose.tex'), 'w').write('\n'.join(L) + '\n')
    mac = []
    for ds, _, D in names:
        d = S[ds]['diff']
        if 'C3' in d and 'guard' in d['C3']:
            g = d['C3']['guard']
            mac += [(mname(D, 'CThreeGuardLo'), '%+.3f' % g['lo']), (mname(D, 'CThreeGuardHi'), '%+.3f' % g['hi'])]
        b = S[ds]['reading'].get('blame')
        if b:
            mac += [(mname(D, 'BlameErrors'), str(b['errors'])),
                    (mname(D, 'BlameLabellingAnnotationRule'), '%.0f' % (100 * b['labelling_annotation_rule'])),
                    (mname(D, 'BlameRuleAnnotationRule'), '%.0f' % (100 * b['rule_annotation_rule']))]
    if X:
        npat = sum(X[yr]['n_patients'] for yr in ('2023', '2024', '2025'))
        nrec = sum(X[yr]['n'] for yr in ('2023', '2024', '2025'))
        mac += [('ExtTotalPatients', str(npat)), ('ExtTotalRecordings', str(nrec))]
    open(os.path.join(out, 'numbers_compose_extra.tex'), 'w').write(''.join('\\newcommand{\\%s}{%s}\n' % m for m in mac))
    print(open(os.path.join(out, 'tab_compose.tex')).read()); print(''.join('%s=%s\n' % m for m in mac))


if __name__ == '__main__':
    main()
