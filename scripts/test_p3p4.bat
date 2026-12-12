@echo off
rem One launcher for the single read of the test splits by Parts 3 and 4: run after BOTH parts are FROZEN.
cd /d C:\Projects\PhaseChainV3
call scripts\method_test.bat
call scripts\edt_test.bat
echo TEST_P3P4_DONE > test_p3p4.done
