@echo off
cd /d C:\Projects\PhaseChainV3
set PV3_TEST=
python experiments\run_ecg20.py mit2inc 42 123 456 > logs\p20_reh_mit2inc.log 2>&1
python experiments\run_ecg20.py sv2inc 42 123 456 > logs\p20_reh_sv2inc.log 2>&1
python experiments\run_ecg20.py inc2mit 42 123 456 > logs\p20_reh_inc2mit.log 2>&1
python experiments\run_ecg20.py inc2sv 42 123 456 > logs\p20_reh_inc2sv.log 2>&1
echo done > logs\p20_reh.done
