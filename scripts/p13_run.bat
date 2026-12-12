@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_CRASHFIX=
set PV3_TEST=1
C:\Users\viraa\phaseverify-env\Scripts\python.exe experiments\run_mca.py cf hf2icbhi 42 123 456 789 1234 >> logs\p13_hf2icbhi.log 2>&1
C:\Users\viraa\phaseverify-env\Scripts\python.exe experiments\run_mca.py cf spr2icbhi 42 123 456 789 1234 >> logs\p13_spr2icbhi.log 2>&1
echo done > logs\p13.done
