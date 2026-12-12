param([string]$bat)
# Detached launch of a batch file on the GPU box (survives the ssh session's end).
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = 'cmd.exe /c ' + $bat }
"launched $bat pid $($r.ProcessId) return $($r.ReturnValue)"
