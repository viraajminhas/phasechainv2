"""Typeset negative numbers in generated macro files with a true minus sign (\\textminus) instead of a hyphen, so that
LaTeX neither prints a hyphen nor breaks a line after it. Applied to the paper directory's numbers*.tex only (the generated
originals in artifacts/final are unchanged). A leading '-' directly before a digit, preceded by '{', ' ', ',', '[' or '(',
is replaced; ranges like '2023--25' are untouched. Idempotent; also repairs an earlier run whose replacement string
turned the backslash-t into a tab character.
usage: python fix_minus.py <paper_dir>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import glob
import os
import re
import sys

MINUS = chr(92) + 'textminus{}'
PAT = re.compile(r'(?<=[{ ,\[(])-(?=\d)')
d = sys.argv[1]
n = 0
for f in sorted(glob.glob(os.path.join(d, 'numbers*.tex'))):
    s = open(f, encoding='utf-8').read()
    s = s.replace(chr(9) + 'extminus{}', '-')                      # undo the tab-corrupted earlier run
    t, k = PAT.subn(lambda m: MINUS, s)                             # function replacement: no escape processing
    open(f, 'w', encoding='utf-8').write(t)
    n += k
    if k:
        print('%s: %d minus signs' % (os.path.basename(f), k))
print('total', n)
