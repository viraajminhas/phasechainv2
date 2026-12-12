@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_TEST=
python experiments\build_icbhi_rec.py > logs\p13_build.log 2>&1
python experiments\run_mca.py hf2icbhi 42 123 456 > logs\p13_reh_hf2icbhi.log 2>&1
python experiments\run_mca.py spr2icbhi 42 123 456 > logs\p13_reh_spr2icbhi.log 2>&1
echo done > logs\p13_reh.done
