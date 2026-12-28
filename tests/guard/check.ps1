# scripts/guard.ps1 with stand-ins instead of TriDrake: does it ask before it ends anything, wait, and leave alone what must not be ended? Half a minute, no model.
$ErrorActionPreference = 'Stop'
$guard = Join-Path $PSScriptRoot '..\..\scripts\guard.ps1'
$dir = Join-Path $env:TEMP "tridrake-guard-$PID"
New-Item -ItemType Directory -Force $dir | Out-Null
$shell = (Get-Process -Id $PID).Path
$failed = 0
function Check([string]$what, [bool]$good) { if (-not $good) { $script:failed++ }; "$(if ($good) { 'ok    ' } else { 'FAILED' }) $what" }
# takes part in the agreement: needs three seconds to end after it was asked to, as if a driver were at work
@'
param([string]$Note)
$asked = New-Object Threading.EventWaitHandle($false, 'ManualReset', "Local\TriDrake stop $PID")
"started" | Out-File "$Note.started"
$null = $asked.WaitOne(60000)
Start-Sleep 3
"ended by itself" | Out-File "$Note.ended"
exit 97
'@ | Out-File "$dir\careful.ps1" -Encoding utf8
# knows nothing of it, and has started one that does
@'
param([string]$Note, [string]$Shell, [string]$Dir)
$child = Start-Process $Shell -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$Dir\careful.ps1`"", '-Note', "`"$Note`"" -PassThru -WindowStyle Hidden
"$($child.Id)" | Out-File "$Note.child"
Start-Sleep 60
"not ended" | Out-File "$Note.parent"
'@ | Out-File "$dir\parent.ps1" -Encoding utf8
function Invoke-Guard([string]$script, [string[]]$more, [hashtable]$options = @{}) {
    $o = @{ Name = 'guard test'; Log = "$dir\log.txt"; Exe = $shell; MinRam = 0.1; MaxSec = 6 } + $options
    $null = & $guard @o -ArgList (@('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "$dir\$script") + $more)
    $LASTEXITCODE
}
try {
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $code = Invoke-Guard 'careful.ps1' @('-Note', "$dir\one")
    Check 'a program that was asked to end does so by itself' ((Test-Path "$dir\one.started") -and (Test-Path "$dir\one.ended") -and $code -eq 97)
    Check 'and the guard has waited for it' ($clock.Elapsed.TotalSeconds -ge 9)

    $code = Invoke-Guard 'parent.ps1' @('-Note', "$dir\two", '-Shell', $shell, '-Dir', $dir)
    $child = [int](Get-Content "$dir\two.child")
    Check 'one that does not know the agreement is ended, but not what it has started' ((Test-Path "$dir\two.ended") -and -not (Test-Path "$dir\two.parent") -and $code -eq 97)
    Check 'and that has ended before the guard opens again' (-not (Get-Process -Id $child -ErrorAction SilentlyContinue))

    $code = Invoke-Guard 'careful.ps1' @('-Note', "$dir\three") @{ MinCommit = 100000 }
    Check 'without enough commit space nothing is started' ($code -eq 99 -and -not (Test-Path "$dir\three.started"))

    $clock.Restart()
    $code = Invoke-Guard 'careful.ps1' @('-Note', "$dir\four") @{ EndSec = 1 }
    Check 'a program without the NPU that does not end in time is ended after all' (-not (Test-Path "$dir\four.ended") -and $code -eq 97)
} finally { Remove-Item -Recurse -Force $dir -ErrorAction SilentlyContinue }
"$failed failed"
exit [int]($failed -gt 0)
