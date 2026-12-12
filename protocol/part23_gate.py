"""Part 23 (the training half in a clinical currency: net benefit) freeze gate and code hash. Conventions as part22_gate.py:
a 12-hex sha256 over the hashed files (CRLF normalised), the constants file's sha256, and an artifact fingerprint, here the
sha256 of the SCORED markers of Parts 15 and 20 (each holds the sha256 manifest of every saved run file Part 23 reads), all
of which must appear in the frozen Part-23 text of docs/PREREGISTRATION.md."""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
from layout import locate  # noqa: E402
import datetime
import hashlib
import json
import os
import re
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HASHED = ('part23_gate.py', 'score_part23.py', 'make_part23_rehearsal.py', 'freeze_part23.py', 'make_part23_tables.py', 'p23_score.sh')
ARTIFACTS = [os.path.join(HERE, 'artifacts', 'part15', 'ecg15', 'cf', 'SCORED.marker'), os.path.join(HERE, 'artifacts', 'part20', 'ecg20', 'cf', 'SCORED.marker')]
FROZEN_RE = r'# Part 23 \(FROZEN\s+(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}) ([+-]\d{4})'
CONSTANTS = os.path.join(HERE, 'artifacts', 'part23', 'part23_constants.json')


def part23_hash(base=HERE):
    h = hashlib.sha256()
    for f in HASHED:
        h.update(f.encode()); h.update(open(locate(base, f), 'rb').read().replace(b'\r\n', b'\n'))
    return h.hexdigest()[:12]


def sha256(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def artifact_fingerprint():
    h = hashlib.sha256()
    for f in ARTIFACTS:
        h.update(os.path.basename(os.path.dirname(os.path.dirname(f))).encode()); h.update(open(f, 'rb').read())
    return h.hexdigest()[:12]


def manifests():
    """{basename: sha256} of every run file Parts 15 and 20 scored, from their one-read markers"""
    m = {}
    for f in ARTIFACTS:
        for line in open(f, encoding='utf-8'):
            line = line.strip()
            if line:
                m.update(json.loads(line)['manifest'])
    return m


def find_prereg(base=HERE):
    cands = [os.environ.get('PV3_PREREG', ''), os.path.join(base, 'docs', 'PREREGISTRATION.md')]
    return next((p for p in cands if p and os.path.exists(p)), None)


def part23_section(prereg=None):
    prereg = prereg or find_prereg()
    if prereg is None:
        raise SystemExit('refused: PREREGISTRATION.md not found (set PV3_PREREG).')
    text = open(prereg, encoding='utf-8').read()
    m = re.search(FROZEN_RE, text)
    if m is None:
        raise SystemExit('refused: Part 23 is not marked "# Part 23 (FROZEN YYYY-MM-DD HH:MM +-hhmm".')
    stamp = datetime.datetime.strptime('%s %s %s' % m.groups(), '%Y-%m-%d %H:%M %z').timestamp()
    return text[m.start():], stamp, prereg


def freeze_gate(constants_path=None, base=HERE, check_artifacts=True):
    section, stamp, prereg = part23_section()
    if stamp > time.time():
        raise SystemExit('refused: the Part-23 freeze stamp lies in the future.')
    h = part23_hash(base)
    if 'Part-23 hash: %s' % h not in section:
        raise SystemExit('refused: code hash %s is not in the frozen Part-23 text.' % h)
    cp = constants_path or CONSTANTS
    if not os.path.exists(cp):
        raise SystemExit('refused: constants file %s missing.' % cp)
    cs = sha256(cp)
    if 'Constants sha256: %s' % cs not in section:
        raise SystemExit('refused: constants sha256 %s is not in the frozen Part-23 text.' % cs)
    if check_artifacts:
        fp = artifact_fingerprint()
        if 'Artifact fingerprint: %s' % fp not in section:
            raise SystemExit('refused: artifact fingerprint %s is not in the frozen Part-23 text.' % fp)
    print('Part-23 freeze gate passed (%s; hash %s; constants %s)' % (prereg, h, cs[:12]), flush=True)
    return json.load(open(cp))
