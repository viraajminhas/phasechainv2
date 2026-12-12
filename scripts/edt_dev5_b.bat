@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_TEST=
set PY=python
%PY% -u experiments\run_edt.py eval circor audioset 42 123 456 789 1234 > edt_dev5_circor.log 2>&1
echo EDT_DEV5_B_DONE > edt_dev5_b.done
