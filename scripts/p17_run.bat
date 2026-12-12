@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_CRASHFIX=
set PV3_TEST=1
C:\Users\viraa\phaseverify-env\Scripts\python.exe experiments\run_ecg17.py cf mit2sv 42 123 456 789 1234 >> logs\p17_mit2sv.log 2>&1
C:\Users\viraa\phaseverify-env\Scripts\python.exe experiments\run_ecg17.py cf sv2mit 42 123 456 789 1234 >> logs\p17_sv2mit.log 2>&1
echo done > logs\p17.done
