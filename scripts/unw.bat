@echo off
cd /d C:\Projects\PhaseChainV3
set PY=python
%PY% -u experiments\run_clf.py sprsound audioset-unw 42 123 456 789 1234 > dev_spr_unw_clf.log 2>&1
%PY% -u experiments\run_ladder.py sprsound audioset-unw 42 > dev_spr_unw_ladder.log 2>&1
echo UNW_DONE > unw.done
