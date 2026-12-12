"""Include the method section and its macros in paper_v4/main.tex (idempotent)."""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
p = 'C:/Projects/PhaseChainCameraReady/paper_v4/main.tex'
s = open(p, 'rb').read().decode('utf-8').replace('\r\n', '\n')
if '\\input{numbers_repair}' not in s:
    s = s.replace('\\input{numbers}\n', '\\input{numbers}\n\\input{numbers_repair}\n')
if '\\input{method_draft}' not in s:
    s = s.replace('\\input{results_draft}\n', '\\input{results_draft}\n\\input{method_draft}\n')
open(p, 'wb').write(s.encode('utf-8'))
print([l for l in s.split('\n') if 'input{' in l])
