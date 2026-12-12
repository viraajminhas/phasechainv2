"""Freeze PREREGISTRATION.md Part 3: splice the revised hypotheses (docs/prereg_part3_hyp_v2.txt), fill the M5
values mechanically from paper_out/method_thresholds.json, mark the header FROZEN with a local timestamp and
UTC offset, and append a log line.

usage: python freeze_part3.py <method_thresholds.json> "<YYYY-MM-DD HH:MM>" "<+hhmm|-hhmm>"
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import json
import sys

thr_path, stamp, offset = sys.argv[1], sys.argv[2], sys.argv[3]
P = 'docs/PREREGISTRATION.md'
text = open(P, encoding='utf-8').read()
new = open('docs/prereg_part3_hyp_v2.txt', encoding='utf-8').read()
thr = json.load(open(thr_path))
NAMES = [('icbhi', 'ICBHI'), ('sprsound', 'SPRSound'), ('circor', 'CirCor')]
vals = []
for ds, name in NAMES:
    e = thr[ds]
    if e.get('qualifies'):
        vals.append('%s t = %.2f (CI required: %s) [validation %+.3f, CI %+.3f to %+.3f]'
                    % (name, e['t'], 'yes' if e['ci_required'] else 'no', e['val_point'], e['val_lo'], e['val_hi']))
    else:
        vals.append('%s M5: reported [validation %+.3f, CI %+.3f to %+.3f; below +0.02]'
                    % (name, e['val_point'], e['val_lo'], e['val_hi']))
new = new.replace('__M5_VALUES__', '; '.join(vals))

start_marker = '# Part 3 (DRAFT'
assert text.count(start_marker) == 1, 'Part 3 is not DRAFT (already frozen?)'
p3 = text.index(start_marker)
p4 = text.index('# Part 4 (')
part3 = text[p3:p4]
a = part3.index('## Confirmatory hypotheses')
b = part3.index('## Exploratory')
part3 = part3[:a] + new.rstrip('\n') + '\n\n' + part3[b:]
hdr_end = part3.index('\n')
part3 = '# Part 3 (FROZEN %s %s): guarded repair with a search-consistent scorer' % (stamp, offset) + part3[hdr_end:]
part3 = part3.rstrip('\n') + ('\n%s %s (local session): Part 3 FROZEN after the final dev run (F1, amendments A1-A4); '
                              'M5 values copied mechanically from method_thresholds.json.\n\n' % (stamp, offset))
text = text[:p3] + part3 + text[p4:]
open(P, 'w', encoding='utf-8').write(text)
print('Part 3 frozen:', stamp, offset)
print('M5:', '; '.join(vals))
