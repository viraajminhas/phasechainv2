@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_TEST=
python experiments\run_crosspop.py spr2ext 42 > logs\p12_reh_spr2ext.log 2>&1
