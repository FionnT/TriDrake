# Runs one program and has it stopped when free RAM or commit space runs low or its time is up. Only one guarded program runs at a time.
# usage: guard.ps1 -Name <label> -Log <file> -Exe <program> [-ArgList <arguments>] [-Path <folders>] [-MinRam 27] [-MaxSec 90] [-InputFile <text for the program to read>]
# The program's output is printed and appended to the log. The floors keep Windows itself healthy: do not lower them.
#
# Stopping: a process that ends while the NPU's driver takes over memory can leave the NPU unusable until Windows restarts. So TriDrake's programs are asked to
# end (src/base/leave.h), and the guard waits until they have; the others, such as the test's Python and the small process in front of the server, are ended one
# by one. A program that does not end and has the NPU's library loaded is left alone. This takes up to some minutes, and the guard stays closed meanwhile.
param([string]$Name, [string]$Log, [string]$Exe, [string[]]$ArgList = @(), [string[]]$Path = @(), [double]$MinRam = 27, [int]$MaxSec = 90,
    [double]$FloorRam = 2.5, [double]$FloorCommit = 2, [string]$InputFile = '', [double]$MinCommit = -1, [int]$EndSec = 420)
$ErrorActionPreference = 'Stop'
if (Split-Path $Log) { New-Item -ItemType Directory -Force (Split-Path $Log) | Out-Null }
function Get-Free { $s = Get-CimInstance Win32_OperatingSystem; ($s.FreePhysicalMemory / 1MB), ($s.FreeVirtualMemory / 1MB) }
function Write-Log($t) { $t | Out-File -FilePath $Log -Append -Encoding utf8; $t }

# the process and all it has started, also through others
function Get-Family([int]$root) {
    $all = @(Get-CimInstance Win32_Process | Select-Object ProcessId, ParentProcessId, CreationDate)
    $family = @($all | Where-Object { $_.ProcessId -eq $root })
    for ($k = 0; $k -lt $family.Count; ++$k) {
        $one = $family[$k] # numbers of ended processes are used again: a child is younger than its parent
        $family += @($all | Where-Object { $_.ParentProcessId -eq $one.ProcessId -and $_.CreationDate -ge $one.CreationDate -and $_.ProcessId -ne $one.ProcessId })
    }
    $family | ForEach-Object { [int]$_.ProcessId }
}
function Stop-Family([int]$root) {
    $asked = @()
    foreach ($id in Get-Family $root) {
        $one = Get-Process -Id $id -ErrorAction SilentlyContinue
        if (-not $one) { continue }
        $event = $null
        if ([Threading.EventWaitHandle]::TryOpenExisting("Local\TriDrake stop $id", [ref]$event)) {
            $asked += $one
            $null = $event.Set(); $event.Dispose()
        } else { try { $one.Kill() } catch {} } # this one alone, not what it has started
    }
    $clock = [Diagnostics.Stopwatch]::StartNew()
    foreach ($one in $asked) {
        while (-not $one.WaitForExit(500) -and $clock.Elapsed.TotalSeconds -lt $EndSec) {}
        if ($one.HasExited) { continue }
        $npu = try { @($one.Modules | Where-Object { $_.ModuleName -match 'hexagon|cdsprpc|htp' }).Count -gt 0 } catch { $true }
        if ($npu) { Write-Log "process $($one.Id) has not ended after $EndSec s. It holds the NPU, so it is left alone: do not end it by force" }
        else { try { $one.Kill() } catch {} }
    }
}

$lock = New-Object System.Threading.Mutex($false, 'Local\TriDrakeGuard')
if (-not $lock.WaitOne(0)) { throw 'another guarded program is running' }
$oldPath = $env:PATH
$out = [IO.Path]::GetTempFileName(); $err = [IO.Path]::GetTempFileName()
$code = 98
try {
    Write-Log "`n=== $Name"
    $free = Get-Free
    # what a program will take in RAM it takes in commit space too, and the floor must be left
    if ($MinCommit -lt 0) { $MinCommit = [math]::Max($MinRam, $FloorCommit + 1) }
    if ($free[0] -lt $MinRam) { Write-Log ('skipped: {0:N1} GiB free, needs {1}' -f $free[0], $MinRam); $code = 99; return }
    if ($free[1] -lt $MinCommit) { Write-Log ('skipped: {0:N1} GiB of commit space free, needs {1}' -f $free[1], $MinCommit); $code = 99; return }
    $env:PATH = (@($Path) + $env:PATH) -join ';'
    $start = @{ FilePath = $Exe; RedirectStandardOutput = $out; RedirectStandardError = $err; NoNewWindow = $true; PassThru = $true }
    if ($InputFile) { $start.RedirectStandardInput = $InputFile }
    if ($ArgList.Count) { $start.ArgumentList = $ArgList | ForEach-Object { if ($_ -match '\s') { "`"$_`"" } else { $_ } } }
    $clock = [Diagnostics.Stopwatch]::StartNew(); $low = 999, 999; $why = ''
    $p = Start-Process @start
    $null = $p.Handle
    while (-not $p.WaitForExit(1000)) {
        $free = Get-Free
        $low = [math]::Min($low[0], $free[0]), [math]::Min($low[1], $free[1])
        if ($free[0] -lt $FloorRam) { $why = 'low RAM' } elseif ($free[1] -lt $FloorCommit) { $why = 'low commit' } elseif ($clock.Elapsed.TotalSeconds -gt $MaxSec) { $why = 'time limit' }
        if ($why) { Stop-Family $p.Id; break }
    }
    $code = if ($p.WaitForExit(2000)) { $p.ExitCode } else { 'still running' }
    Get-Content $out -Encoding UTF8 | ForEach-Object { Write-Log $_ }
    Get-Content $err -Encoding UTF8 | Select-Object -Last 1000 | ForEach-Object { Write-Log ('  [log] ' + $_.Substring(0, [math]::Min(230, $_.Length))) }
    Write-Log ('exit {0}, {1:N0} s, lowest free RAM {2:N1} / commit {3:N1} GiB {4}' -f $code, $clock.Elapsed.TotalSeconds, $low[0], $low[1], $(if ($why) { "(STOPPED BY GUARD: $why)" }))
    if ($why) { $code = 97 }
} finally {
    $env:PATH = $oldPath
    Remove-Item $out, $err -ErrorAction SilentlyContinue
    $lock.ReleaseMutex(); $lock.Dispose()
    $global:LASTEXITCODE = $code
}
