@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_CRASHFIX=
set PV3_TEST=1
C:\Users\viraa\phaseverify-env\Scripts\python.exe experiments\run_heads14.py cf icbhi_rec 42 123 456 789 1234 >> logs\p14_icbhi.log 2>&1
C:\Users\viraa\phaseverify-env\Scripts\python.exe experiments\run_heads14.py cf hflung 42 123 456 >> logs\p14_hflung.log 2>&1
echo done > logs\p14.done
