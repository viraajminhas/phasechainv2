@echo off
cd /d C:\Projects\PhaseChainV3
set PY=python
set PV3_TEST=1
%PY% -u experiments\run_method.py icbhi audioset 42 123 456 789 1234 > method_test_icbhi.log 2>&1
%PY% -u experiments\run_method.py sprsound audioset 42 123 456 789 1234 > method_test_spr.log 2>&1
%PY% -u experiments\run_method.py circor audioset 42 123 456 789 1234 > method_test_circor.log 2>&1
set PV3_TEST=
%PY% -u paper_build\make_method_tables.py paper_out test > method_test_tables.log 2>&1
%PY% -u protocol\check_prereg.py paper_out > method_test_prereg.log 2>&1
echo METHOD_TEST_DONE > method_test.done
