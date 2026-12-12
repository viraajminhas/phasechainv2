param([string]$script)
# Detached launch of a PowerShell script on the GPU box (survives the ssh session's end).
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = 'powershell.exe -NoProfile -ExecutionPolicy Bypass -File ' + $script }
"launched $script pid $($r.ProcessId) return $($r.ReturnValue)"
