@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_CRASHFIX=
set PV3_TEST=1
C:\Users\viraa\phaseverify-env\Scripts\python.exe experiments\run_misled.py cf 42 123 456 789 1234 >> logs\p11_misled_cf.log 2>&1 || goto fail
echo done > logs\p11_misled.done
goto end
:fail
echo failed > logs\p11_misled.failed
:end
