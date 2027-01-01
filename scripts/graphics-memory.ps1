# Lets NPU and GPU use 80% of the memory. Without it Windows allows the memory less 16 GB, and at least half of it. Nobody has to use this script.
# It sets two values in the registry that Microsoft documents: https://learn.microsoft.com/en-us/windows-hardware/drivers/display/dxgkrnl-configuration
# usage: graphics-memory.ps1 [-Undo]      It asks first, and Windows asks for administrator rights. It counts from the next start of Windows on.
# Tests: -Reg, a program instead of Windows' reg.exe, started without administrator rights, and -Memory, GiB.
param([switch]$Undo, [string]$Reg = '', [double]$Memory = 0)
$ErrorActionPreference = 'Stop'
$key = 'HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers\MemoryManager'
$values = 'SystemPartitionCommitLimitPercentage', 'SystemPartitionCommitLimitPercentageMax' # the least and the most, if there is enough at the moment
$percent = 80 # the most that Windows allows by its own rule too, with much memory
$program = if ($Reg) { $Reg } else { "$env:SystemRoot\System32\reg.exe" }
if (-not $Memory) { $Memory = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB }

function Get-Value([string]$name) {
    $said = cmd /c "`"$program`" query $key /v $name 2>nul"
    if ("$said" -match 'REG_DWORD\s+0x([0-9a-fA-F]+)') { [Convert]::ToInt32($matches[1], 16) }
}
# all of it with one question of Windows for administrator rights. false: the user said no to that, or it failed
function Invoke-Changes([string[]]$changes) {
    $line = '/c ' + (($changes | ForEach-Object { "`"$program`" $_ /f" }) -join ' && ')
    $line = $line -replace '^/c (.*)$', '/c "$1"' # cmd takes the outer pair of quotation marks away
    $as = if ($Reg) { @{} } else { @{ Verb = 'RunAs' } }
    try { (Start-Process cmd.exe -ArgumentList $line -Wait -PassThru -WindowStyle Hidden @as).ExitCode -eq 0 } catch { $false }
}

$now = @($values | ForEach-Object { Get-Value $_ })
$ours = $now.Count -eq 2 -and $now[0] -eq $percent -and $now[1] -eq $percent
$usual = [math]::Min($Memory * 0.8, [math]::Max($Memory - 16, $Memory / 2)) # Windows' own rule
$raised = $Memory * $percent / 100

if ($Undo) {
    if (-not $now.Count) { 'There is nothing to undo: Windows follows its own rule.'; return }
    if (-not $ours) { "Somebody has set other values than this script does ($($now -join ' and ') percent). They were left as they are."; return }
    if (-not (Invoke-Changes ($values | ForEach-Object { "delete $key /v $_" })) -or @($values | ForEach-Object { Get-Value $_ }).Count) { throw 'The values could not be deleted. Nothing else was changed.' }
    'Done. From the next start of Windows on, NPU and GPU may use {0:N1} GiB again.' -f $usual
    return
}
if ($ours) { 'This is set already: {0} percent, {1:N1} GiB for NPU and GPU, from the first start of Windows after that on. -Undo takes it back.' -f $percent, $raised; return }
if ($now.Count) { "Somebody has set this already, to $($now -join ' and ') percent. It was left as it is."; return }
if ($raised - $usual -lt 1) { 'With {0:N0} GiB of memory there is nothing to gain: Windows allows {1:N1} GiB for NPU and GPU already.' -f $Memory, $usual; return }

@"
NPU and GPU may use {0:N1} of the {1:N1} GiB of memory. This script can raise that to {2:N1} GiB.

  Why                   Windows counts memory that NPU and GPU share twice, so TriDrake reaches the limit while much memory is still free
  What it is good for   more of the model fits on the NPU, so long texts are read faster
  What it does not do   it reserves nothing: it only moves the limit, and programs still take no more than they need
  What it changes       two values in Windows' registry, for all programs, not only TriDrake
  What can go wrong     Microsoft describes these values, but warns that changing them can make Windows unstable
  What you have to do   say yes when Windows asks for administrator rights, and restart Windows afterwards
  How to go back        start this script with -Undo and restart Windows

"@ -f $usual, $Memory, $raised
if ((Read-Host 'Change it? (y/n, without an answer: n)') -notmatch '^[yY]') { 'Nothing was changed.'; return }
$good = Invoke-Changes ($values | ForEach-Object { "add $key /v $_ /t REG_DWORD /d $percent" })
$now = @($values | ForEach-Object { Get-Value $_ })
if (-not $good -or $now.Count -ne 2 -or $now[0] -ne $percent -or $now[1] -ne $percent) { throw 'Windows did not accept the change, or the question for administrator rights was answered with no. TriDrake works without it too.' }
'Done. Restart Windows when it suits you. TriDrake then finds the new limit by itself.'
