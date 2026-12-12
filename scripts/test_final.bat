@echo off
rem THE single read of the test splits for Parts 3 and 4 (and E8), then the logged Part-2 correction.
rem Run only after PREREGISTRATION.md Parts 3 and 4 read FROZEN (both are checked by the runners).
cd /d C:\Projects\PhaseChainV3
set PY=python
call scripts\method_test.bat
call scripts\edt_test.bat
set PV3_TEST=1
%PY% -u experiments\run_edt.py eval sprsound sam 42 123 456 789 1234 > sam_test_spr.log 2>&1
set PV3_TEST=
%PY% -u scoring\score_e8.py paper_out test > e8_test.log 2>&1
call scripts\p2corr.bat
%PY% -u paper_build\make_repair_tables.py paper_out_p2corr test_p2corr > p2corr_tables.log 2>&1
echo TEST_FINAL_DONE > test_final.done
