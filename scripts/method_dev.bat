@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_TEST=
rem dev/train modes never read a test split; clear a stale PV3_TEST from an aborted test run
set PY=python
%PY% -u experiments\run_method.py icbhi audioset 42 > method_dev_icbhi.log 2>&1
%PY% -u experiments\run_method.py sprsound audioset 42 > method_dev_spr.log 2>&1
%PY% -u experiments\run_method.py circor audioset 42 > method_dev_circor.log 2>&1
%PY% -u paper_build\make_method_tables.py paper_out dev > method_dev_tables.log 2>&1
echo METHOD_DEV_DONE > method_dev.done
