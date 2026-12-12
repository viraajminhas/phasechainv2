@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_TEST=
set PY=python
%PY% -u experiments\run_clf.py sprsound sam 42 123 456 789 1234 > sam_clf_spr.log 2>&1
echo SAM_CLF_DONE > sam_clf.done
