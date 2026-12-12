"""Part 10 freeze gate and code hash (torch-free, so the scorer can use it on any machine).

The hash covers every file whose content can change a Part-10 model, decision, outcome or reported number, including
the local import closure of the runners (checked by tests/test_part10.py). Line endings are normalised (CRLF -> LF).
"""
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
HASHED = ('part10_gate.py', 'part10_common.py', 'part10_rules.py', 'run_alloc.py', 'run_triage.py', 'build_spr_intra.py',
          'score_part10.py', 'make_part10_rehearsal.py', 'make_part10_tables.py', 'make_fig_part10.py', 'freeze_part10.py',
          'hf_common.py', 'pv3/__init__.py', 'pv3/lseg.py', 'pv3/data.py',
          'p10_runA.bat', 'p10_runB.bat', 'p10_runC.bat')
REPO = r'C:\Users\viraa\OneDrive\Documents\phasechain'
# external inputs that change Part-10 results but live outside this repository: the original repository's
# preprocessing, detector, label builder, SPRSound parser and encoder (used by build_spr_intra.py, as in Part 7), and the
# development datasets' labels and cached features (used by every runner)
ARTIFACTS = [os.path.join(REPO, q) for q in ('data/build_step_labels.py', 'data/preprocess.py', 'data/cycle_segment.py',
                                             'data/audio_cache.py', 'data/sprsound.py', 'models/encoder.py',
                                             'configs/base.yaml', 'configs/spr.yaml', 'step_labels/sprsound_labels.jsonl')] + \
    [os.path.join(ROOT, q) for q in ('feats/sprsound_audioset.npy', 'feats/sprsound_ids.json', 'hf/step_labels/hflung_labels.jsonl',
                                     'hf/step_labels/hflung_test_labels.jsonl', 'feats/hflung_audioset.npy', 'feats/hflung_ids.json',
                                     'feats/hflung_test_audioset.npy', 'feats/hflung_test_ids.json')]
FROZEN_RE = r'# Part 10 \(FROZEN\s+(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}) ([+-]\d{4})'


def part10_hash(base=HERE):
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
                h.update(chunk.replace(b'\r\n', b'\n') if f.endswith(('.py', '.yaml', '.json', '.jsonl')) else chunk)
    return h.hexdigest()[:12]


def find_prereg(base=HERE):
    cands = [os.environ.get('PV3_PREREG', ''), os.path.join(base, 'docs', 'PREREGISTRATION.md'),
             os.path.join(ROOT, 'docs', 'PREREGISTRATION.md')]
    return next((p for p in cands if p and os.path.exists(p)), None)


def part10_section(prereg=None):
    prereg = prereg or find_prereg()
    if prereg is None:
        raise SystemExit('refused: PREREGISTRATION.md not found (set PV3_PREREG).')
    text = open(prereg, encoding='utf-8').read()
    m = re.search(FROZEN_RE, text)
    if m is None:
        raise SystemExit('refused: Part 10 is not marked "# Part 10 (FROZEN YYYY-MM-DD HH:MM +-hhmm".')
    stamp = datetime.datetime.strptime('%s %s %s' % m.groups(), '%Y-%m-%d %H:%M %z').timestamp()
    return text[m.start():], stamp, prereg


def freeze_gate(constants_path=None, base=HERE, check_artifacts=True):
    """Refuse unless the Part-10 section of PREREGISTRATION.md is FROZEN with a stamp in the past and carries the lines
    'Part-10 hash: <this code's hash>', 'Constants sha256: <sha256 of the constants file>' and (on the machine that
    holds the data; skipped by the scorer) 'Artifact fingerprint: <artifact_fingerprint()>'. Returns the constants."""
    section, stamp, prereg = part10_section()
    if stamp > time.time():
        raise SystemExit('refused: the Part-10 freeze stamp lies in the future.')
    h = part10_hash(base)
    if 'Part-10 hash: %s' % h not in section:
        raise SystemExit('refused: code hash %s is not in the frozen Part-10 text.' % h)
    cp = constants_path or os.path.join(ROOT, 'alloc', 'part10_constants.json')
    if not os.path.exists(cp):
        raise SystemExit('refused: constants file %s missing.' % cp)
    cs = sha256(cp)
    if 'Constants sha256: %s' % cs not in section:
        raise SystemExit('refused: constants sha256 %s is not in the frozen Part-10 text.' % cs)
    if check_artifacts:
        fp = artifact_fingerprint()
        if 'Artifact fingerprint: %s' % fp not in section:
            raise SystemExit('refused: artifact fingerprint %s is not in the frozen Part-10 text.' % fp)
    print('Part-10 freeze gate passed (%s; hash %s; constants %s)' % (prereg, h, cs[:12]), flush=True)
    return json.load(open(cp))
