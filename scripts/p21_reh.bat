@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_TEST=
python experiments\run_e2e21.py icbhi_rec 42 123 456 > logs\p21_reh_icbhi.log 2>&1
python experiments\run_e2e21.py sprsound 42 123 456 > logs\p21_reh_spr.log 2>&1
python experiments\run_e2e21.py hflung 42 123 456 > logs\p21_reh_hf.log 2>&1
echo done > logs\p21_reh.done
