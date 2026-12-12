"""Check that every macro named in a text file (e.g. docs/RESULTS_BRIEF.md or a .tex draft) is defined in paper/numbers*.tex.
usage: python check_brief_macros.py <file> [paper_dir]"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import os
import re
import sys

f = sys.argv[1]
d = sys.argv[2] if len(sys.argv) > 2 else 'paper'
defs = set()
for nf in glob.glob(os.path.join(d, 'numbers*.tex')):
    defs |= set(re.findall(r'newcommand\{\\(\w+)\}', open(nf, encoding='utf-8').read()))
text = open(f, encoding='utf-8').read()
names = set(re.findall(r'\\([A-Z][A-Za-z]{4,})', text))
skip = {'IEEEauthorblockN', 'IEEEauthorblockA', 'IEEEkeywords'}
missing = sorted(n for n in names if n not in defs and n not in skip)
print('referenced %d, missing %d' % (len(names), len(missing)))
for m in missing:
    stem = m[:13]
    print('  %s -> candidates %s' % (m, sorted(x for x in defs if x.startswith(stem))[:10]))
