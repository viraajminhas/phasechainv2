@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_CRASHFIX=
set PV3_TEST=1
C:\Users\viraa\phaseverify-env\Scripts\python.exe experiments\run_e2e16.py cf sprsound 42 123 456 789 1234 >> logs\p16_spr.log 2>&1
C:\Users\viraa\phaseverify-env\Scripts\python.exe experiments\run_e2e16.py cf hflung 42 123 456 789 1234 >> logs\p16_hf.log 2>&1
C:\Users\viraa\phaseverify-env\Scripts\python.exe experiments\run_e2e16.py cf icbhi_rec 42 123 456 789 1234 >> logs\p16_icbhi.log 2>&1
echo done > logs\p16.done
