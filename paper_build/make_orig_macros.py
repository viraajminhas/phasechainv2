"""Rename the frozen (pre-correction) Part-2 repair macros with an Orig prefix so the paper can cite them
next to the corrected values. usage: python make_orig_macros.py <in numbers_repair.tex> <out .tex>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding='utf-8').read()
s = s.replace('\\newcommand{\\', '\\newcommand{\\Orig')
open(dst, 'w', encoding='utf-8').write(s)
print(s.count('newcommand'), 'macros ->', dst)
