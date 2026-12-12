@echo off
set D=data\HF_Lung_V1
cd /d %D%\parts
for %%n in (001 002 003) do (
  if not exist test.7z.%%n curl -sSL --retry 5 -o test.7z.%%n "https://gitlab.com/techsupportHF/HF_Lung_V1/-/raw/master/test.7z.%%n?inline=false"
)
copy /b test.7z.001+test.7z.002+test.7z.003 %D%\test.7z > nul
certutil -hashfile %D%\test.7z SHA256 > %D%\test.7z.sha256.txt
cd /d %D%
tar -xf test.7z > %D%\extract_test.log 2>&1
dir /s /b %D%\test\*.wav | find /c ".wav" > %D%\test_wav_count.txt
dir /s /b %D%\test\*_label.txt | find /c "_label" > %D%\test_label_count.txt
cd /d C:\Projects\PhaseChainV3
set PY=python
set PYTHONUNBUFFERED=1
%PY% experiments\build_hflung.py labels test > logs\hf_test_build_labels.log 2>&1 || goto fail
%PY% experiments\build_hflung.py feats test > logs\hf_test_build_feats.log 2>&1 || goto fail
set PV3_TEST=1
%PY% experiments\run_hf.py 42 123 456 789 1234 > logs\hf_test.log 2>&1 || goto fail
%PY% experiments\anchor_hf.py 42 123 456 789 1234 > logs\hf_anchor_test.log 2>&1 || goto fail
set PV3_TEST=
%PY% paper_build\make_hf_tables.py test > logs\hf_tables_test.log 2>&1 || goto fail
echo done > hf_test.done
goto end
:fail
echo failed > hf_test.failed
:end
