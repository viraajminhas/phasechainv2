"""Part 20 (a third ECG population: INCART) freeze gate and code hash (torch-free). Conventions as part15_gate.py; the
artifact fingerprint covers the three built data files (mitdb, svdb, incart)."""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), _d) for _d in ('', 'experiments', 'protocol', 'scoring', 'paper_build')]  # repo folders on the import path
from layout import locate  # noqa: E402
import datetime
import hashlib
import json
import os
import re
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = r'C:\Projects\PhaseChainV3'
HASHED = ('part20_gate.py', 'run_ecg20.py', 'run_ecg15.py', 'ecg/__init__.py', 'ecg/models.py', 'ecg/prep.py', 'ecg/prep_incart.py', 'score_part20.py',
          'score_part15.py', 'part15_gate.py', 'make_part20_rehearsal.py', 'freeze_part20.py', 'make_part20_tables.py', 'run_alloc.py',
          'part10_gate.py', 'part10_common.py', 'hf_common.py', 'pv3/__init__.py', 'pv3/lseg.py', 'pv3/data.py', 'pv3/clf.py', 'pv3/edt.py',
          'pv3/repair.py', 'pv3/verifier.py', 'pv3/method.py', 'pv3/outputs.py', 'pv3/metrics.py', 'p20_run.bat')
ARTIFACTS = [os.path.join(ROOT, q) for q in ('ecg/ecg_mitdb.npz', 'ecg/ecg_svdb.npz', 'ecg/ecg_incart.npz')]
FROZEN_RE = r'# Part 20 \(FROZEN\s+(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}) ([+-]\d{4})'
CONSTANTS = os.path.join(ROOT, 'ecg20', 'part20_constants.json')


def part20_hash(base=HERE):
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
    cands = [os.environ.get('PV3_PREREG', ''), os.path.join(base, 'docs', 'PREREGISTRATION.md'),
             os.path.join(ROOT, 'docs', 'PREREGISTRATION.md')]
    return next((p for p in cands if p and os.path.exists(p)), None)


def part20_section(prereg=None):
    prereg = prereg or find_prereg()
    if prereg is None:
        raise SystemExit('refused: PREREGISTRATION.md not found (set PV3_PREREG).')
    text = open(prereg, encoding='utf-8').read()
    m = re.search(FROZEN_RE, text)
    if m is None:
        raise SystemExit('refused: Part 20 is not marked "# Part 20 (FROZEN YYYY-MM-DD HH:MM +-hhmm".')
    stamp = datetime.datetime.strptime('%s %s %s' % m.groups(), '%Y-%m-%d %H:%M %z').timestamp()
    return text[m.start():], stamp, prereg


def freeze_gate(constants_path=None, base=HERE, check_artifacts=True):
    section, stamp, prereg = part20_section()
    if stamp > time.time():
        raise SystemExit('refused: the Part-20 freeze stamp lies in the future.')
    h = part20_hash(base)
    if 'Part-20 hash: %s' % h not in section:
        raise SystemExit('refused: code hash %s is not in the frozen Part-20 text.' % h)
    cp = constants_path or CONSTANTS
    if not os.path.exists(cp):
        raise SystemExit('refused: constants file %s missing.' % cp)
    cs = sha256(cp)
    if 'Constants sha256: %s' % cs not in section:
        raise SystemExit('refused: constants sha256 %s is not in the frozen Part-20 text.' % cs)
    if check_artifacts:
        fp = artifact_fingerprint()
        if 'Artifact fingerprint: %s' % fp not in section:
            raise SystemExit('refused: artifact fingerprint %s is not in the frozen Part-20 text.' % fp)
    print('Part-20 freeze gate passed (%s; hash %s; constants %s)' % (prereg, h, cs[:12]), flush=True)
    return json.load(open(cp))
