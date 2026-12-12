"""Append PREREGISTRATION.md Part 5 (internal replication CF1-CF3), frozen at the given local time, with text taken
verbatim from docs/prereg_part4_hyp_v2.txt (written before any five-seed validation output was read), and
remove that block from the Part-4 draft so it is stated once.

usage: python freeze_part5.py "<YYYY-MM-DD HH:MM>" "<+hhmm|-hhmm>"
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
import sys

stamp, offset = sys.argv[1], sys.argv[2]
P = 'docs/PREREGISTRATION.md'
draft_p = 'docs/prereg_part4_hyp_v2.txt'
draft = open(draft_p, encoding='utf-8').read()
a = draft.index('CF1-CF3 (internal replication on the training pool; secondary).')
b = draft.index('## Reported, not scored')
cf = draft[a:b].rstrip('\n')
draft = draft[:a] + draft[b:]
draft = draft.replace('E8 and CF1-CF3\nare secondary', 'and E8\nare secondary').replace(
    'P3. Two secondary replications are added (E8, CF1-CF3), specified here before either is run on the\n    data it is scored on.',
    'P3. A secondary encoder replication (E8) is added, specified here before it is run on the test split; the\n    internal replication CF1-CF3 is frozen separately as Part 5.')
open(draft_p, 'w', encoding='utf-8').write(draft)
text = open(P, encoding='utf-8').read()
assert '# Part 5' not in text
part5 = ('\n# Part 5 (FROZEN %s %s): internal replication of Part 4 on the training pool\n\n' % (stamp, offset)
         + 'Text written 2026-10-06 about 23:00 -0400, before any Part-4 validation output existed. The seed-42\n'
         + 'validation rows of the head variants were read afterwards (about 23:35); this text was not changed.\n'
         + 'Frozen before run_crossfit.py was run on any data.\n'
         + 'Scored mechanically by make_crossfit_tables.py (prereg_crossfit_rows.tex). Run once: crossfit.bat.\n\n'
         + cf + '\n\n## Log\n%s %s (local session): Part 5 FROZEN; crossfit.bat launched immediately after.\n' % (stamp, offset))
open(P, 'a', encoding='utf-8').write(part5)
print('Part 5 frozen:', stamp, offset)
print(cf)
