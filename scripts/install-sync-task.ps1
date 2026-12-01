# Register (or remove with -Uninstall) the Task Scheduler job that keeps the index in sync every N minutes.
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\install-sync-task.ps1 [-Minutes 30] [-Uninstall]
param([int]$Minutes = 30, [switch]$Uninstall)
$name = 'LocalBrainSync'
if ($Uninstall) {
    Unregister-ScheduledTask -TaskName $name -Confirm:$false -ErrorAction SilentlyContinue
    "removed $name"
    exit 0
}
$sync = Join-Path $PSScriptRoot 'sync.ps1'
$action = New-ScheduledTaskAction -Execute 'powershell.exe' `
    -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$sync`""
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(2) `
    -RepetitionInterval (New-TimeSpan -Minutes $Minutes)
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 30) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings `
    -Description 'local-brain: incremental ingest of changed notes into seekdb' -Force | Out-Null
"registered $name every $Minutes min (current user, runs only while logged on)"
