@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_TEST=
set PY=python
%PY% -u experiments\run_edt.py eval sprsound audioset 42 123 456 789 1234 > edt_dev5_spr.log 2>&1
%PY% -u experiments\run_edt.py eval icbhi audioset 42 123 456 789 1234 > edt_dev5_icbhi.log 2>&1
echo EDT_DEV5_A_DONE > edt_dev5_a.done
