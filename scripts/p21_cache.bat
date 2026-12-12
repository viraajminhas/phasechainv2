@echo off
cd /d C:\Projects\PhaseChainV3
python experiments\cache_ast8.py icbhi sprsound hflung > logs\p21_cache.log 2>&1
echo done > logs\p21_cache.done
