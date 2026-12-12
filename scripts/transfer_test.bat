@echo off
cd /d C:\Projects\PhaseChainV3
set PY=C:\Users\viraa\phaseverify-env\Scripts\python.exe
set PYTHONUNBUFFERED=1
set PV3_TEST=1
%PY% experiments\run_transfer.py 42 123 456 789 1234 > logs\tr_test.log 2>&1
set PV3_TEST=
%PY% paper_build\make_transfer_tables.py test > logs\tr_tables_test.log 2>&1
echo done > tr_test.done
