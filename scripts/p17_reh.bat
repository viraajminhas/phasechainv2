@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_TEST=
python experiments\run_ecg17.py mit2sv 42 123 456 > logs\p17_reh_mit2sv.log 2>&1
python experiments\run_ecg17.py sv2mit 42 123 456 > logs\p17_reh_sv2mit.log 2>&1
echo done > logs\p17_reh.done
