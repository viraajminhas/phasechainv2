@echo off
rem Part 5 internal replication (frozen before this run): SPRSound FIT, 5 seeds x 5 patient folds, heads sq det edt jit.
cd /d C:\Projects\PhaseChainV3
set PV3_TEST=
set PY=python
set PV3_CF_VARIANTS=sq,det,edt,jit
%PY% -u experiments\run_crossfit.py sprsound audioset 42 123 456 789 1234 > crossfit_spr.log 2>&1
%PY% -u paper_build\make_crossfit_tables.py paper_out sprsound > crossfit_tables.log 2>&1
echo CROSSFIT_DONE > crossfit.done
