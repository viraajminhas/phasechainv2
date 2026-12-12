import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
p = 'C:/Projects/PhaseChainCameraReady/paper_v4/results_draft.tex'
raw = open(p, 'rb').read().decode('utf-8').replace('\r\n', '\n').replace('\r', '\n')
out = []
for l in raw.split('\n'):
    if l.strip() == '\\begin{figure}[t]':
        l = '\\begin{figure*}[t]'
    if 'fig_ladder.pdf' in l and 'includegraphics' in l:
        l = '\\includegraphics[width=0.92\\textwidth]{fig_ladder.pdf}'
    if l.strip() == '\\end{figure}':
        l = '\\end{figure*}'
    out.append(l)
open(p, 'wb').write('\n'.join(out).encode('utf-8'))
print([l for l in out if 'figure' in l or 'fig_ladder' in l])
