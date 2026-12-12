"""Append TBD definitions for macros used in the paper but missing from numbers.tex (layout tests only)."""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import re
import sys

numbers = sys.argv[1]
tex_files = sys.argv[2:]
import glob
import os
defined = set()
# macros defined in any sibling numbers*.tex file count as defined (numbers_repair.tex etc.)
for other in glob.glob(os.path.join(os.path.dirname(os.path.abspath(numbers)), 'numbers*.tex')):
    if os.path.abspath(other) == os.path.abspath(numbers):
        continue
    for l in open(other, encoding='utf-8').read().split('\n'):
        m = re.match(r'\\newcommand\{\\(\w+)\}', l)
        if m:
            defined.add(m.group(1))
lines = []
for l in open(numbers, encoding='utf-8').read().split('\n'):
    if not l.strip() or '$m' in l:
        continue
    m = re.match(r'\\newcommand\{\\(\w+)\}', l)
    if m:
        if m.group(1) in defined:          # drop stale placeholders now defined elsewhere
            continue
        defined.add(m.group(1))
    lines.append(l)
used = set()
for f in tex_files:
    used |= set(re.findall(r'\\([A-Z][A-Za-z]+)(?:\{\}|\b)', open(f, encoding='utf-8').read()))
latex_builtin = {'IEEEauthorblockN', 'IEEEauthorblockA', 'IEEEkeywords'}
missing = sorted(u for u in used - defined - latex_builtin if len(u) > 6)
for m in missing:
    lines.append('\\newcommand{\\%s}{TBD}' % m)
open(numbers, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
print('added placeholders:', missing)
