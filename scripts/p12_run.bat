@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_CRASHFIX=
set PV3_TEST=1
C:\Users\viraa\phaseverify-env\Scripts\python.exe experiments\run_crosspop.py cf hf2spr 42 123 456 789 1234 >> logs\p12_hf2spr.log 2>&1
C:\Users\viraa\phaseverify-env\Scripts\python.exe experiments\run_crosspop.py cf spr2hf 42 123 456 789 1234 >> logs\p12_spr2hf.log 2>&1
C:\Users\viraa\phaseverify-env\Scripts\python.exe experiments\run_crosspop.py cf spr2ext 42 123 456 >> logs\p12_spr2ext.log 2>&1
echo done > logs\p12.done
