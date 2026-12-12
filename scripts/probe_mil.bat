@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_TEST=
python experiments\probe_mil.py 42 123 > logs\probe_mil.log 2>&1
