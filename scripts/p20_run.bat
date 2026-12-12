@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_CRASHFIX=
set PV3_TEST=1
C:\Users\viraa\phaseverify-env\Scripts\python.exe experiments\run_ecg20.py cf mit2inc 42 123 456 789 1234 >> logs\p20_mit2inc.log 2>&1
C:\Users\viraa\phaseverify-env\Scripts\python.exe experiments\run_ecg20.py cf sv2inc 42 123 456 789 1234 >> logs\p20_sv2inc.log 2>&1
C:\Users\viraa\phaseverify-env\Scripts\python.exe experiments\run_ecg20.py cf inc2mit 42 123 456 789 1234 >> logs\p20_inc2mit.log 2>&1
C:\Users\viraa\phaseverify-env\Scripts\python.exe experiments\run_ecg20.py cf inc2sv 42 123 456 789 1234 >> logs\p20_inc2sv.log 2>&1
echo done > logs\p20.done
