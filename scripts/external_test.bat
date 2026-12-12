@echo off
cd /d C:\Projects\PhaseChainV3
set PY=python
set PYTHONUNBUFFERED=1
%PY% experiments\run_external.py 42 123 456 789 1234 > logs\external_test.log 2>&1
%PY% paper_build\make_external_tables.py paper_out > logs\external_tables.log 2>&1
echo done > external_test.done
