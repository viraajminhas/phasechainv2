"""Where the scripts live. Importing this puts every script folder on the import path.

The pre-registration code hashes were computed on the flat layout of the tag camera-ready-frozen; check them there.
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
FOLDERS = ('experiments', 'protocol', 'scoring', 'paper_build', 'scripts')
for _d in reversed(('',) + FOLDERS[:-1]):
    if os.path.join(ROOT, _d) not in sys.path:
        sys.path.insert(0, os.path.join(ROOT, _d))


def locate(base, *parts):
    """os.path.join(base, *parts), except that a bare script name is looked up in the script folders."""
    full = os.path.join(base, *parts)
    if len(parts) == 1 and not os.path.exists(full) and not re_sep(parts[0]):
        for d in FOLDERS:
            cand = os.path.join(base, d, parts[0])
            if os.path.exists(cand):
                return cand
    return full


def re_sep(name):
    return '/' in name or '\\' in name
