@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_TEST=
python experiments\run_crosspop.py hf2spr 42 123 456 789 1234 > logs\p12_reh_hf2spr.log 2>&1
