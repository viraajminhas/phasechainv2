@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_TEST=1
C:\Users\viraa\phaseverify-env\Scripts\python.exe experiments\run_alloc.py cf hflung 42 123 456 789 1234 > logs\p10_cf_hf.log 2>&1
echo done > logs\p10_runB.done
