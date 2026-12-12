@echo off
cd /d C:\Projects\PhaseChainV3
set PY=python
set PYTHONUNBUFFERED=1
set PV3_TEST=1
%PY% experiments\run_compose.py icbhi 42 123 456 789 1234 > logs\compose_test_icbhi.log 2>&1
%PY% experiments\run_compose.py sprsound 42 123 456 789 1234 > logs\compose_test_sprsound.log 2>&1
%PY% experiments\run_compose.py circor 42 123 456 789 1234 > logs\compose_test_circor.log 2>&1
set PV3_TEST=
%PY% paper_build\make_compose_tables.py paper_out test > logs\compose_test_tables.log 2>&1
echo done > compose_test.done
