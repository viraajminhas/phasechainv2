"""Freeze PREREGISTRATION.md Part 4: splice docs/prereg_part4_hyp_v2.txt into Part 4 (replacing the draft hypotheses),
fill the E8 status and the scoring hash, add the amended analysis plan, mark the header FROZEN with local time and
UTC offset, and append a log line.

usage: python freeze_part4.py "<YYYY-MM-DD HH:MM>" "<+hhmm|-hhmm>" "<scoring hash>" "<E8 status sentence>"
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import sys

stamp, offset, h, e8 = sys.argv[1:5]
P = 'docs/PREREGISTRATION.md'
text = open(P, encoding='utf-8').read()
new = open('docs/prereg_part4_hyp_v2.txt', encoding='utf-8').read()
new = new.replace('__HASH__', h).replace('__E8_STATUS__', e8)
assert '__' not in new.replace('__init__', ''), 'unfilled placeholder in the Part-4 text'

start = text.index('# Part 4 (DRAFT')
end = text.index('# Part 5 (')
part4 = text[start:end]
a = part4.index('## Confirmatory hypotheses (test splits)')
b = part4.index('## Exploratory (reported with CIs, not claimed)')
part4 = part4[:a] + new.rstrip('\n') + '\n\n' + part4[b:]
plan = """## Analysis plan (amended at the freeze; supersedes the order above where they differ)
Dev runs used: edt_train.bat (E*, finals), run_edt.py eval on VALIDATION for all five seeds (descriptive; the
seed-42 run sets edt_thresholds.json), the SAM-encoder heads (sam_clf.bat, sam_edt.bat) and their validation
eval (sam_dev5.bat). The test splits are read ONCE, by one launcher, test_final.bat, run after this freeze:
method_test.bat (Part 3), edt_test.bat (Part 4, E1-E5 and readings), the SAM eval in test mode scored by
score_e8.py (E8), then p2corr.bat (the logged Part-2 correction; writes test_p2corr/, never test/).
make_edt_tables.py test refuses unless this Part reads FROZEN and quotes the scoring hash below. Part 5
(crossfit) uses no validation or test recording and runs independently.
"""
part4 = part4.rstrip('\n') + '\n\n' + plan
part4 = part4.rstrip('\n') + ('\n%s %s (local session): Part 4 FROZEN (amendments P1-P5; scoring hash %s); test_final.bat '
                              'launched after this commit.\n\n' % (stamp, offset, h))
hdr_end = part4.index('\n')
part4 = '# Part 4 (FROZEN %s %s): heads trained for their own repair' % (stamp, offset) + part4[hdr_end:]
text = text[:start] + part4 + text[end:]
open(P, 'w', encoding='utf-8').write(text)
print('Part 4 frozen:', stamp, offset, 'hash', h)
