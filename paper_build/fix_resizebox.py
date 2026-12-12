import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
p = 'C:/Projects/PhaseChainCameraReady/paper_v4/results_draft.tex'
raw = open(p, 'rb').read().decode('utf-8')
raw = raw.replace('\r\n', '\n')
lines = raw.split('\n')
out = []
for l in lines:
    if 'esizebox' in l or l.strip() == '\\input{tab_ladder}':
        out.append('\\resizebox{\\columnwidth}{!}{\\input{tab_ladder}}')
    elif '\r' in l:
        out.append(l.replace('\r', ''))
    else:
        out.append(l)
# collapse a possible duplicate
txt = '\n'.join(out).replace('\\resizebox{\\columnwidth}{!}{\\input{tab_ladder}}\n\\resizebox{\\columnwidth}{!}{\\input{tab_ladder}}',
                             '\\resizebox{\\columnwidth}{!}{\\input{tab_ladder}}')
open(p, 'wb').write(txt.encode('utf-8'))
for i, l in enumerate(txt.split('\n')):
    if 'tab_ladder' in l:
        print(i, repr(l))
