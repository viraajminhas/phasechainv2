@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_TEST=
rem dev/train modes never read a test split; clear a stale PV3_TEST from an aborted test run
set PY=python
%PY% -u experiments\run_edt.py train icbhi audioset 42 123 456 789 1234 > edt_train_icbhi.log 2>&1
%PY% -u experiments\run_edt.py train sprsound audioset 42 123 456 789 1234 > edt_train_spr.log 2>&1
%PY% -u experiments\run_edt.py train circor audioset 42 123 456 789 1234 > edt_train_circor.log 2>&1
echo EDT_TRAIN_DONE > edt_train.done
