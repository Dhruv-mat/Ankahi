# Wait for a process to exit, then run a command in the worktree (overnight job chaining; survives the Claude session).
param([int]$WaitPid, [string]$Name, [string]$PyArgs)
$wt = Split-Path -Parent $PSScriptRoot
while (Get-Process -Id $WaitPid -ErrorAction SilentlyContinue) { Start-Sleep 30 }
$env:PYTHONIOENCODING = "utf-8"; $env:ANKAHI_CLOUD_RETRY = "0"
Add-Content "$wt\logs\lora_progress.log" ("{0} CHAIN start {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Name)
$argv = $PyArgs -split " "
& "$wt\.venv\Scripts\python.exe" @argv *> "$wt\logs\$Name.out"
Add-Content "$wt\logs\lora_progress.log" ("{0} CHAIN done {1} rc={2}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Name, $LASTEXITCODE)
