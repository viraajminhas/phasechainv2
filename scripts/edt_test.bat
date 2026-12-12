@echo off
cd /d C:\Projects\PhaseChainV3
set PY=python
set PV3_TEST=1
%PY% -u experiments\run_edt.py eval icbhi audioset 42 123 456 789 1234 > edt_test_icbhi.log 2>&1
%PY% -u experiments\run_edt.py eval sprsound audioset 42 123 456 789 1234 > edt_test_spr.log 2>&1
%PY% -u experiments\run_edt.py eval circor audioset 42 123 456 789 1234 > edt_test_circor.log 2>&1
set PV3_TEST=
%PY% -u paper_build\make_edt_tables.py paper_out test > edt_test_tables.log 2>&1
%PY% -u protocol\check_prereg.py paper_out > edt_test_prereg.log 2>&1
echo EDT_TEST_DONE > edt_test.done
