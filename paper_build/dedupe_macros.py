"""Keep the first definition of each macro in a numbers file (the frozen make_part20_tables.py writes PwAgree<dir> once per
decision rule, so each appears twice with the same value)."""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import re
import sys

p = sys.argv[1]
seen, out, dropped = set(), [], 0
for line in open(p, encoding='utf-8'):
    m = re.match(r'\\newcommand\{(\\[A-Za-z]+)\}', line)
    if m:
        if m.group(1) in seen:
            dropped += 1
            continue
        seen.add(m.group(1))
    out.append(line)
open(p, 'w', encoding='utf-8', newline='\n').write(''.join(out))
print('dropped', dropped, 'duplicate macro definitions from', p)
