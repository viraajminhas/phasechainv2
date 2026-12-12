import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
p = 'C:/Projects/PhaseChainCameraReady/paper_v4/results_draft.tex'
s = open(p, 'rb').read().decode('utf-8').replace('\r\n', '\n')
start = s.find('\\begin{figure*}[t]')
end = s.find('\\end{figure*}')
if start >= 0 and end >= 0:
    s = s[:start] + s[end + len('\\end{figure*}'):]
s = s.replace('Table~\\ref{tab:subst} the substitution census and Fig.~\\ref{fig:ladder} the picture; bracketed',
              'Table~\\ref{tab:subst} the substitution census; bracketed')
while '\n\n\n' in s:
    s = s.replace('\n\n\n', '\n\n')
open(p, 'wb').write(s.encode('utf-8'))
print('figure present:', 'fig:ladder' in s)
