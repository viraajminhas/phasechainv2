@echo off
cd /d C:\Projects\PhaseChainV3
set PY=python
set PV3_TEST=1
%PY% -u experiments\run_repair.py icbhi audioset 42 123 456 789 1234 > repair_test_icbhi.log 2>&1
%PY% -u experiments\run_repair.py sprsound audioset 42 123 456 789 1234 > repair_test_spr.log 2>&1
%PY% -u experiments\run_repair.py circor audioset 42 123 456 789 1234 > repair_test_circor.log 2>&1
echo REPAIR_TEST_DONE > repair_test.done
