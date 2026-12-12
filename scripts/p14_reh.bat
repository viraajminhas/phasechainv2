@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_TEST=
python experiments\run_heads14.py icbhi_rec 42 123 456 > logs\p14_reh_icbhi.log 2>&1
python experiments\run_heads14.py hflung 42 123 > logs\p14_reh_hflung.log 2>&1
echo done > logs\p14_reh.done
