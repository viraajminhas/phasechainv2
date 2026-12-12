"""Part 19 (the proposition at known reliability) freeze gate and code hash (torch-free; runs on the local machine, where
Part 19 is executed). Conventions as part13_gate.py: a 12-hex sha256 over the hashed files (CRLF normalised), the
constants file's sha256, and a fingerprint of the five annotation files, all of which must appear in the frozen
Part-19 text of docs/PREREGISTRATION.md."""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
from layout import locate  # noqa: E402
import datetime
import hashlib
import json
import os
import re
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get('P19_DATA', os.path.join(HERE, 'artifacts', 'part19', 'data'))
HASHED = ('part19_gate.py', 'run_p19.py', 'score_part19.py', 'make_part19_rehearsal.py', 'freeze_part19.py', 'make_part19_tables.py',
          'extract_part19_data.py', 'run_crosspop.py', 'run_mca.py', 'hf_common.py', 'build_icbhi_rec.py', 'pv3/__init__.py', 'pv3/data.py',
          'ecg/__init__.py', 'ecg/models.py', 'ecg/prep.py', 'p19_reh.sh', 'p19_run.sh')
POPS = ('icbhi', 'hflung', 'sprsound', 'mitdb', 'svdb')
ARTIFACTS = [os.path.join(DATA, 'annot_%s.npz' % p) for p in POPS]
FROZEN_RE = r'# Part 19 \(FROZEN\s+(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}) ([+-]\d{4})'
CONSTANTS = os.path.join(HERE, 'artifacts', 'part19', 'part19_constants.json')


def part19_hash(base=HERE):
    h = hashlib.sha256()
    for f in HASHED:
        h.update(f.encode()); h.update(open(locate(base, f), 'rb').read().replace(b'\r\n', b'\n'))
    return h.hexdigest()[:12]


def sha256(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def artifact_fingerprint():
    h = hashlib.sha256()
    for f in ARTIFACTS:
        h.update(os.path.basename(f).encode())
        with open(f, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b''):
                h.update(chunk)
    return h.hexdigest()[:12]


def find_prereg(base=HERE):
    cands = [os.environ.get('PV3_PREREG', ''), os.path.join(base, 'docs', 'PREREGISTRATION.md')]
    return next((p for p in cands if p and os.path.exists(p)), None)


def part19_section(prereg=None):
    prereg = prereg or find_prereg()
    if prereg is None:
        raise SystemExit('refused: PREREGISTRATION.md not found (set PV3_PREREG).')
    text = open(prereg, encoding='utf-8').read()
    m = re.search(FROZEN_RE, text)
    if m is None:
        raise SystemExit('refused: Part 19 is not marked "# Part 19 (FROZEN YYYY-MM-DD HH:MM +-hhmm".')
    stamp = datetime.datetime.strptime('%s %s %s' % m.groups(), '%Y-%m-%d %H:%M %z').timestamp()
    return text[m.start():], stamp, prereg


def freeze_gate(constants_path=None, base=HERE, check_artifacts=True):
    section, stamp, prereg = part19_section()
    if stamp > time.time():
        raise SystemExit('refused: the Part-19 freeze stamp lies in the future.')
    h = part19_hash(base)
    if 'Part-19 hash: %s' % h not in section:
        raise SystemExit('refused: code hash %s is not in the frozen Part-19 text.' % h)
    cp = constants_path or CONSTANTS
    if not os.path.exists(cp):
        raise SystemExit('refused: constants file %s missing.' % cp)
    cs = sha256(cp)
    if 'Constants sha256: %s' % cs not in section:
        raise SystemExit('refused: constants sha256 %s is not in the frozen Part-19 text.' % cs)
    if check_artifacts:
        fp = artifact_fingerprint()
        if 'Artifact fingerprint: %s' % fp not in section:
            raise SystemExit('refused: artifact fingerprint %s is not in the frozen Part-19 text.' % fp)
    print('Part-19 freeze gate passed (%s; hash %s; constants %s)' % (prereg, h, cs[:12]), flush=True)
    return json.load(open(cp))
