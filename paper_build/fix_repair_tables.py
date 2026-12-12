import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
p = 'C:/Projects/PhaseChainV3/make_repair_tables.py'
s = open(p, encoding='utf-8').read()
old = "return float(np.mean([(z[f'{a}_{met}'][ix][m[ix]] - z[f'{b}_{met}'][ix][m[ix]]).mean() for z in Z]))"
new = "return float(np.mean([(z[f'{a}_{met}'][ix][m[ix]].astype(float) - z[f'{b}_{met}'][ix][m[ix]].astype(float)).mean() for z in Z]))"
assert old in s
s = s.replace(old, new)
old2 = "v = float(np.mean([z[f'{arm}_{met}'][m].mean() for z in Z]))"
new2 = "v = float(np.mean([z[f'{arm}_{met}'][m].astype(float).mean() for z in Z]))"
assert old2 in s
s = s.replace(old2, new2)
open(p, 'w', encoding='utf-8').write(s)
print('patched')
