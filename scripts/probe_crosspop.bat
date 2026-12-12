@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_TEST=
python experiments\probe_crosspop.py 42 123 > logs\probe_crosspop.log 2>&1
