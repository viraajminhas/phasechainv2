@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_TEST=
C:\Users\viraa\phaseverify-env\Scripts\python.exe experiments\build_spr_intra.py labels > logs\p10_build_labels.log 2>&1 || goto fail
C:\Users\viraa\phaseverify-env\Scripts\python.exe experiments\build_spr_intra.py feats > logs\p10_build_feats.log 2>&1 || goto fail
set PV3_TEST=1
C:\Users\viraa\phaseverify-env\Scripts\python.exe experiments\run_alloc.py cf sprsound 42 123 456 789 1234 2024 7 99 314 2718 > logs\p10_cf_spr.log 2>&1
C:\Users\viraa\phaseverify-env\Scripts\python.exe experiments\run_triage.py cf sprsound 42 123 456 789 1234 > logs\p10_triage_cf.log 2>&1
echo done > logs\p10_runA.done
goto end
:fail
echo failed > logs\p10_runA.failed
:end
