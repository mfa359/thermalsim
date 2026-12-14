# One fresh, limited Codex CLI session after the reported account window resets.
[CmdletBinding(SupportsShouldProcess)]
param([Parameter(Mandatory)][long]$ResetEpoch)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$at = [DateTimeOffset]::FromUnixTimeSeconds($ResetEpoch).LocalDateTime.AddMinutes(2)
$at = $at.AddSeconds(-$at.Second)
if ($at -le (Get-Date)) { throw 'The requested reset has already passed.' }
$cli = (Get-Command codex.exe -CommandType Application | Select-Object -First 1).Source
$task = "ThermalSim-Resume-$ResetEpoch"
$log = Join-Path $root "checkpoints\resume-$ResetEpoch.md"
$prompt = 'Continue the authorized ThermalSim project in this fresh session. Read AGENTS.md and PROGRESS.md, inspect Git and current changes. Run the quota check if present. Resume unfinished work first, then implement the next modular CAD and thermal integration milestone and verify it. Preserve user changes. Save progress in PROGRESS.md and local checkpoints. Do not push, publish, or change permissions. Stop after one tested milestone and report remaining work.'
$argsText = 'exec --sandbox workspace-write --cd "{0}" --output-last-message "{1}" "{2}"' -f $root,$log,$prompt
if ($PSCmdlet.ShouldProcess($task, "Schedule a fresh Codex run at $at")) {
    $action = New-ScheduledTaskAction -Execute $cli -Argument $argsText -WorkingDirectory $root
    $trigger = New-ScheduledTaskTrigger -Once -At $at
    $settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew
    $principal = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
    Register-ScheduledTask -TaskName $task -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Description 'Resume ThermalSim once in a fresh Codex CLI session after the five-hour usage window.' | Out-Null
    Get-ScheduledTaskInfo -TaskName $task | Select-Object TaskName,NextRunTime
}
