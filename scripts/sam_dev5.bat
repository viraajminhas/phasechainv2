@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_TEST=
set PY=python
%PY% -u experiments\run_edt.py eval sprsound sam 42 123 456 789 1234 > sam_dev5_spr.log 2>&1
echo SAM_DEV5_DONE > sam_dev5.done
