"""Part 13 (matched-consumer ceiling analysis on a fresh population) freeze gate and code hash (torch-free). Conventions as
part12_gate.py: CRLF-normalised hash over every repository file in the runner's and scorer's import closure (checked by
tests/test_part13.py), and an artifact fingerprint of the external inputs (the original repository's aggregator, heads and
ICBHI / SPRSound labels; the SPRSound, HF_Lung and ICBHI features; the HF_Lung labels; the icbhi_rec build)."""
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
REPO = r'C:\Users\viraa\OneDrive\Documents\phasechain'
HASHED = ('part13_gate.py', 'run_mca.py', 'score_part13.py', 'make_part13_tables.py', 'freeze_part13.py', 'make_part13_rehearsal.py',
          'build_icbhi_rec.py', 'run_crosspop.py', 'run_alloc.py', 'make_compose_tables.py', 'run_external.py', 'part10_gate.py',
          'part10_common.py', 'hf_common.py', 'run_compose.py', 'part12_gate.py',
          'pv3/__init__.py', 'pv3/lseg.py', 'pv3/data.py', 'pv3/clf.py', 'pv3/edt.py', 'pv3/repair.py', 'pv3/verifier.py',
          'pv3/method.py', 'pv3/outputs.py', 'pv3/metrics.py', 'p13_run.bat')
ARTIFACTS = [os.path.join(REPO, q) for q in ('models/cycle_aggregator.py', 'models/heads.py', 'step_labels/sprsound_labels.jsonl',
                                             'step_labels/icbhi_labels.jsonl')] + \
    [os.path.join(ROOT, q) for q in ('feats/sprsound_audioset.npy', 'feats/sprsound_ids.json', 'hf/step_labels/hflung_labels.jsonl',
                                     'feats/hflung_audioset.npy', 'feats/hflung_ids.json', 'feats/icbhi_audioset.npy', 'feats/icbhi_ids.json',
                                     'icbhi_rec/step_labels/icbhi_rec_labels.jsonl', 'feats/icbhi_rec_audioset.npy',
                                     'feats/icbhi_rec_ids.json')]
FROZEN_RE = r'# Part 13 \(FROZEN\s+(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}) ([+-]\d{4})'
CONSTANTS = os.path.join(ROOT, 'mca', 'part13_constants.json')


def part13_hash(base=HERE):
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
                h.update(chunk.replace(b'\r\n', b'\n') if f.endswith(('.py', '.json', '.jsonl')) else chunk)
    return h.hexdigest()[:12]


def find_prereg(base=HERE):
    cands = [os.environ.get('PV3_PREREG', ''), os.path.join(base, 'docs', 'PREREGISTRATION.md'),
             os.path.join(ROOT, 'docs', 'PREREGISTRATION.md')]
    return next((p for p in cands if p and os.path.exists(p)), None)


def part13_section(prereg=None):
    prereg = prereg or find_prereg()
    if prereg is None:
        raise SystemExit('refused: PREREGISTRATION.md not found (set PV3_PREREG).')
    text = open(prereg, encoding='utf-8').read()
    m = re.search(FROZEN_RE, text)
    if m is None:
        raise SystemExit('refused: Part 13 is not marked "# Part 13 (FROZEN YYYY-MM-DD HH:MM +-hhmm".')
    stamp = datetime.datetime.strptime('%s %s %s' % m.groups(), '%Y-%m-%d %H:%M %z').timestamp()
    return text[m.start():], stamp, prereg


def freeze_gate(constants_path=None, base=HERE, check_artifacts=True):
    section, stamp, prereg = part13_section()
    if stamp > time.time():
        raise SystemExit('refused: the Part-13 freeze stamp lies in the future.')
    h = part13_hash(base)
    if 'Part-13 hash: %s' % h not in section:
        raise SystemExit('refused: code hash %s is not in the frozen Part-13 text.' % h)
    cp = constants_path or CONSTANTS
    if not os.path.exists(cp):
        raise SystemExit('refused: constants file %s missing.' % cp)
    cs = sha256(cp)
    if 'Constants sha256: %s' % cs not in section:
        raise SystemExit('refused: constants sha256 %s is not in the frozen Part-13 text.' % cs)
    if check_artifacts:
        fp = artifact_fingerprint()
        if 'Artifact fingerprint: %s' % fp not in section:
            raise SystemExit('refused: artifact fingerprint %s is not in the frozen Part-13 text.' % fp)
    print('Part-13 freeze gate passed (%s; hash %s; constants %s)' % (prereg, h, cs[:12]), flush=True)
    return json.load(open(cp))
