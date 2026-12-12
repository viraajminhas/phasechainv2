@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_TEST=
set PY=python
%PY% -u experiments\run_edt.py train sprsound sam 42 123 456 789 1234 > sam_edt_train_spr.log 2>&1
echo SAM_EDT_DONE > sam_edt.done
