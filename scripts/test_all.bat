@echo off
cd /d C:\Projects\PhaseChainV3
set PY=python
%PY% -u experiments\run_test.py icbhi audioset 42 123 456 789 1234 > test_icbhi.log 2>&1
%PY% -u experiments\report_test.py icbhi audioset > report_icbhi.log 2>&1
%PY% -u experiments\run_test.py sprsound audioset 42 123 456 789 1234 > test_spr.log 2>&1
%PY% -u experiments\report_test.py sprsound audioset > report_spr.log 2>&1
%PY% -u experiments\run_test.py circor audioset 42 123 456 789 1234 > test_circor.log 2>&1
%PY% -u experiments\report_test.py circor audioset > report_circor.log 2>&1
echo TEST_ALL_DONE > test_all.done
