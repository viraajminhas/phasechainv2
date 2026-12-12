@echo off
cd /d C:\Projects\PhaseChainV3
if not exist e2e_posthoc mkdir e2e_posthoc
python experiments\run_e2e_posthoc.py sprsound hflung icbhi_rec > e2e_posthoc\log.txt 2>&1
echo BATCH_DONE >> e2e_posthoc\log.txt
