"""Check paper/numbers*.tex for duplicate macro names and list which macros the .tex sources use but nobody defines.
usage: python check_macros.py <paper_dir>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import collections
import glob
import os
import re
import sys

d = sys.argv[1] if len(sys.argv) > 1 else 'paper'
defs = collections.defaultdict(list)
for f in glob.glob(os.path.join(d, 'numbers*.tex')):
    for m in re.finditer(r'\\newcommand\{\\(\w+)\}', open(f, encoding='utf-8').read()):
        defs[m.group(1)].append(os.path.basename(f))
dups = {k: v for k, v in defs.items() if len(v) > 1}
print('macro files:', sorted({x for v in defs.values() for x in v}))
print('defined macros: %d, duplicates: %d' % (len(defs), len(dups)))
for k, v in list(dups.items())[:20]:
    print('  DUP', k, v)
srcs = [f for f in glob.glob(os.path.join(d, '*.tex')) if not os.path.basename(f).startswith(('numbers', 'tab_'))]
used = set()
for f in srcs:
    used |= set(re.findall(r'\\([A-Z][A-Za-z]{5,})', open(f, encoding='utf-8').read()))
builtin = {'IEEEauthorblockN', 'IEEEauthorblockA', 'IEEEkeywords', 'IEEEexample', 'bstctlcite'}
undef = sorted(u for u in used if u not in defs and u not in builtin)
print('used but undefined: %d' % len(undef), undef[:40])
