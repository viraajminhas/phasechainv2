@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_CRASHFIX=
set PV3_TEST=1
C:\Users\viraa\phaseverify-env\Scripts\python.exe experiments\run_e2e21.py cf icbhi_rec 42 123 456 789 1234 >> logs\p21_icbhi.log 2>&1
C:\Users\viraa\phaseverify-env\Scripts\python.exe experiments\run_e2e21.py cf sprsound 42 123 456 789 1234 >> logs\p21_spr.log 2>&1
C:\Users\viraa\phaseverify-env\Scripts\python.exe experiments\run_e2e21.py cf hflung 42 123 456 789 1234 >> logs\p21_hf.log 2>&1
echo done > logs\p21.done
