"""Replace the text between an anchor start string and an anchor end string in a tex file with the
contents of another file. usage: python splice.py <target> <start_anchor> <end_anchor> <insert_file>"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import sys

target, start, end, ins = sys.argv[1:5]
s = open(target, encoding='utf-8').read()
a = s.index(start)
b = s.index(end, a)
new = open(ins, encoding='utf-8').read().rstrip('\n')
s = s[:a] + new + s[b:]
open(target, 'w', encoding='utf-8').write(s)
print('spliced', len(new), 'chars')
