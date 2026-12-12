@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_TEST=
python experiments\run_crosspop.py spr2hf 42 123 456 > logs\p12_reh_spr2hf.log 2>&1
