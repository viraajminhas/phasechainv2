# Wait for the Part 21 cache build to finish, then run the Part 21 rehearsal (GPU box, detached).
Set-Location C:\Projects\PhaseChainV3
while (-not (Test-Path 'logs\p21_cache.done')) { Start-Sleep -Seconds 20 }
cmd.exe /c C:\Projects\PhaseChainV3\p21_reh.bat
