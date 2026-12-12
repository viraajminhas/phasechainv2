@echo off
cd /d C:\Projects\PhaseChainV3
set PY=python
%PY% -u experiments\run_test.py sprsound audioset 42 123 456 789 1234 > test_spr.log 2>&1
%PY% -u experiments\report_test.py sprsound audioset > report_spr.log 2>&1
%PY% -u experiments\run_test.py sprsound audioset-unw 42 123 456 789 1234 > test_spr_unw.log 2>&1
%PY% -u experiments\report_test.py sprsound audioset-unw > report_spr_unw.log 2>&1
echo TEST_B_DONE > test_B.done
