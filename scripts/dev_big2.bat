@echo off
cd /d C:\Projects\PhaseChainV3
set PY=python
%PY% -u experiments\run_clf.py icbhi audioset 42 123 456 789 1234 > dev_icbhi_clf.log 2>&1
%PY% -u experiments\run_clf.py sprsound audioset 42 123 456 789 1234 > dev_spr_clf.log 2>&1
%PY% -u experiments\run_clf.py circor audioset 42 123 456 789 1234 > dev_circor_clf.log 2>&1
%PY% -u experiments\run_ladder.py icbhi audioset 42 > dev_icbhi_ladder.log 2>&1
%PY% -u experiments\run_ladder.py sprsound audioset 42 > dev_spr_ladder.log 2>&1
%PY% -u experiments\run_ladder.py circor audioset 42 > dev_circor_ladder.log 2>&1
echo DEV_BIG2_DONE > dev_big2.done
