# Overnight auto-resume (30 Nov). Run every 30 min by the Task Scheduler job "AnkahiResumeOvernight"
# (install: scripts\resume_overnight.ps1 -Install; remove: -Uninstall). If no Claude Code session is working on this
# repo, it continues the latest session headless so the overnight plan keeps going after a usage-limit pause.
#   busy  = newest session transcript for this project modified < 15 min ago, OR a previous resume run still alive
#   stops = after 10:00 IST (local clock) it only logs and exits; -Install also sets the trigger to end at 10:00
# Every attempt is logged to logs/resume.log. -DryRun logs the decision without launching Claude.
param([switch]$Install, [switch]$Uninstall, [switch]$DryRun)

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
$Log = Join-Path $Repo "logs\resume.log"
$Lock = Join-Path $Repo "logs\resume.pid"
$Projects = Join-Path $env:USERPROFILE ".claude\projects\c--Users-admin-Documents-GitHub-Ankahi"
$TaskName = "AnkahiResumeOvernight"
$Prompt = "Continue the overnight plan. Read docs/overnight.md and docs/progress.md, pick up the next unfinished item."

function Write-ResumeLog([string]$msg) {
    $line = "{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $Log -Value $line -Encoding utf8
    Write-Output $line
}

if ($Install) {
    $action = New-ScheduledTaskAction -Execute "powershell.exe" `
        -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$PSCommandPath`"" -WorkingDirectory $Repo
    $start = (Get-Date).AddMinutes(2)
    $end = (Get-Date).Date.AddHours(10)
    if ($end -lt $start) { $end = $end.AddDays(1) }
    $trigger = New-ScheduledTaskTrigger -Once -At $start -RepetitionInterval (New-TimeSpan -Minutes 30) -RepetitionDuration ($end - $start)
    $settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -DontStopIfGoingOnBatteries -AllowStartIfOnBatteries `
        -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 5)
    Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null
    Write-ResumeLog "installed task ${TaskName}: every 30 min from $($start.ToString('HH:mm')) until $($end.ToString('yyyy-MM-dd HH:mm'))"
    exit 0
}
if ($Uninstall) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-ResumeLog "uninstalled task $TaskName"
    exit 0
}

$now = Get-Date
if ($now.Hour -ge 10 -and $now.Hour -lt 22) {
    Write-ResumeLog "skip: past 10:00 IST cut-off"
    exit 0
}
if (Select-String -Path (Join-Path $Repo "docs\overnight.md") -Pattern "STATUS: ALL ITEMS DONE" -Quiet) {
    Write-ResumeLog "skip: docs/overnight.md says all items are done"
    exit 0
}
if (Test-Path $Lock) {
    $old = (Get-Content $Lock -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($old -and (Get-Process -Id ([int]$old) -ErrorAction SilentlyContinue)) {
        Write-ResumeLog "skip: previous resume run (pid $old) still running"
        exit 0
    }
}
$newest = Get-ChildItem $Projects -Filter *.jsonl -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($newest) {
    $idle = ($now - $newest.LastWriteTime).TotalMinutes
    if ($idle -lt 15) {
        Write-ResumeLog ("skip: a session is active ({0} written {1:N0} min ago)" -f $newest.Name, $idle)
        exit 0
    }
} else {
    $idle = -1
}
if ($DryRun) {
    Write-ResumeLog ("dry-run: would resume (newest transcript idle {0:N0} min)" -f $idle)
    exit 0
}
Write-ResumeLog ("resume: launching claude -c -p (newest transcript idle {0:N0} min)" -f $idle)
$out = Join-Path $Repo ("logs\resume_{0}.out" -f $now.ToString("HHmm"))
$p = Start-Process -FilePath "powershell.exe" -WorkingDirectory $Repo -WindowStyle Hidden -PassThru `
    -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command",
    "claude -c -p `"$Prompt`" --permission-mode auto *> `"$out`""
Set-Content -Path $Lock -Value $p.Id -Encoding ascii
Write-ResumeLog "resume: started pid $($p.Id), output $out"
