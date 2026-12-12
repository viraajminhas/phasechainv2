"""Rename the frozen (pre-correction) Part-2 repair macros with an Orig prefix so the paper can cite them
next to the corrected values. usage: python make_orig_macros.py <in numbers_repair.tex> <out .tex>"""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding='utf-8').read()
s = s.replace('\\newcommand{\\', '\\newcommand{\\Orig')
open(dst, 'w', encoding='utf-8').write(s)
print(s.count('newcommand'), 'macros ->', dst)
