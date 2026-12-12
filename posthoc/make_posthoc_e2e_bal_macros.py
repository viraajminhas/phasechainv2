"""Macros for the paper from artifacts/posthoc_e2e_balanced.json (posthoc/posthoc_e2e_balanced.py); generated, not typed."""
import json
import os

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = json.load(open(os.path.join(R, 'artifacts', 'posthoc_e2e_balanced.json')))
res = J['results']


def fmt(x):
    return ('%+.3f' % x).replace('-', '\\textminus{}')


M = []


def put(name, key, per=None):
    r = res[key]
    if per is None:
        M.extend([(name, fmt(r['T'])), (name + 'Lo', fmt(r['lo'])), (name + 'Hi', fmt(r['hi']))])
    else:
        M.append((name, fmt(r['per_dir'][per])))


put('PyAccWThreePriorMinusEtoEBal', 'pipeW3-prior-e2e-bal|acc')
put('PyMacroWThreePriorMinusEtoEBal', 'pipeW3-prior-e2e-bal|macroR')
put('PyAccWThreePriorMinusEtoEBalHS', 'pipeW3-prior-e2e-bal|acc', 'hf2spr')
put('PyAccWThreePriorMinusEtoEBalSH', 'pipeW3-prior-e2e-bal|acc', 'spr2hf')
put('PyMacroWThreePriorMinusEtoEBalSH', 'pipeW3-prior-e2e-bal|macroR', 'spr2hf')
put('PyAccWThreePriorMinusEtoEPrior', 'pipeW3-prior-e2e-prior|acc')
put('PyMacroWThreePriorMinusEtoEPrior', 'pipeW3-prior-e2e-prior|macroR')
put('PyMacroWThreeMinusEtoEBal', 'pipeW3-e2e-bal|macroR')
put('PyMacroWThreeMinusEtoEPrior', 'pipeW3-e2e-prior|macroR')
put('PyAccWThreeMinusEtoEBal', 'pipeW3-e2e-bal|acc')
put('PyMacroEtoEBalMinusEtoE', 'e2e-bal-e2e|macroR')
put('PyAccEtoEBalMinusEtoE', 'e2e-bal-e2e|acc')
put('PyAccEtoEBalMinusEtoEHS', 'e2e-bal-e2e|acc', 'hf2spr')
put('PyAccWThreePriorMinusWThreeHS', 'pipeW3-prior-pipeW3|acc', 'hf2spr')
put('PyAccWThreePriorMinusWThree', 'pipeW3-prior-pipeW3|acc')
put('PyMacroWThreePriorMinusWThree', 'pipeW3-prior-pipeW3|macroR')
put('PyMacroEtoEBalMinusEtoEHS', 'e2e-bal-e2e|macroR', 'hf2spr')
put('PyAccWTwoPriorMinusEtoEPrior', 'pipeW2-prior-e2e-prior|acc')
put('PyMacroWTwoPriorMinusEtoEPrior', 'pipeW2-prior-e2e-prior|macroR')
M.append(('PyAccEtoEBalMinusEtoEHSAbs', '%.3f' % abs(res['e2e-bal-e2e|acc']['per_dir']['hf2spr'])))
M.append(('PyAccWThreePriorMinusWThreeHSAbs', '%.3f' % abs(res['pipeW3-prior-pipeW3|acc']['per_dir']['hf2spr'])))
M.append(('PyBoot', '{:,}'.format(J['B'])))
M.append(('PyReplication', '%.3f' % min(J['replication'].values())))
out = os.path.join(R, 'paper_v17', 'numbers_posthoc_e2e_bal.tex')
open(out, 'w', encoding='utf-8', newline='\n').write('% POST HOC readings of posthoc/posthoc_e2e_balanced.py (2026-10-25), generated; not pre-registered\n'
                                                  + '\n'.join('\\newcommand{\\%s}{%s}' % m for m in M) + '\n')
print('wrote', out, len(M), 'macros')
