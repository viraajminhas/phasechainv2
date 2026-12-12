@echo off
rem Logged correction of Part 2 (R1-R4): identical protocol, corrected delivered() and findings F1 recorded.
rem Writes to test_p2corr\ so the frozen Part-2 files in test\ are never overwritten. Run only after test_p3p4.bat.
cd /d C:\Projects\PhaseChainV3
set PY=python
set PV3_TEST=1
set PV3_OUT_SUB=test_p2corr
%PY% -u experiments\run_repair.py icbhi audioset 42 123 456 789 1234 > p2corr_icbhi.log 2>&1
%PY% -u experiments\run_repair.py sprsound audioset 42 123 456 789 1234 > p2corr_spr.log 2>&1
%PY% -u experiments\run_repair.py circor audioset 42 123 456 789 1234 > p2corr_circor.log 2>&1
set PV3_TEST=
set PV3_OUT_SUB=
echo P2CORR_DONE > p2corr.done
