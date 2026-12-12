@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_TEST=
rem dev/train modes never read a test split; clear a stale PV3_TEST from an aborted test run
set PY=python
%PY% -u experiments\run_edt.py eval icbhi audioset 42 > edt_dev_icbhi.log 2>&1
%PY% -u experiments\run_edt.py eval sprsound audioset 42 > edt_dev_spr.log 2>&1
%PY% -u experiments\run_edt.py eval circor audioset 42 > edt_dev_circor.log 2>&1
%PY% -u paper_build\make_edt_tables.py paper_out dev > edt_dev_tables.log 2>&1
echo EDT_DEV_DONE > edt_dev.done
