# Which files has a running TriDrake really loaded? For the test of a package: its DLLs must come from the package and not from another place on this computer.
# usage: loaded.ps1 -Id <process> -Package <folder> [-Need ggml-opencl.dll,ggml-hexagon.dll] [-WaitSec 0]      exit code 1: something is wrong
# TriDrake may be two processes (docs/ARCHITECTURE.md), so the one that it has started counts too. This only reads and neither stops nor delays them.
param([int]$Id, [string]$Package, [string]$Need = '', [int]$WaitSec = 0)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\package.ps1"
$needed = @($Need -split ',' | Where-Object { $_ })

function Get-Loaded {
    $first = Get-CimInstance Win32_Process -Filter "ProcessId=$Id"
    if (-not $first) { return }
    # numbers of ended processes are used again: a child is younger than its parent
    $second = Get-CimInstance Win32_Process -Filter "ParentProcessId=$Id" | Where-Object { $_.Name -eq $first.Name -and $_.CreationDate -ge $first.CreationDate }
    foreach ($process in @($first) + @($second | Where-Object { $_ })) {
        foreach ($m in (Get-Process -Id $process.ProcessId).Modules) { [pscustomobject]@{ Process = $process.ProcessId; Path = $m.FileName } }
    }
}

$clock = [Diagnostics.Stopwatch]::StartNew()
do {
    $files = try { @(Get-Loaded) } catch { @() } # one of them is starting or ending at this moment
    $names = @($files | ForEach-Object { [IO.Path]::GetFileName($_.Path) })
    $ready = $files -and -not ($needed | Where-Object { $_ -notin $names })
    $most = if ($files) { $WaitSec } else { [math]::Max($WaitSec, 10) }
    $again = -not $ready -and $clock.Elapsed.TotalSeconds -lt $most -and (Get-Process -Id $Id -ErrorAction SilentlyContinue)
    if ($again) { Start-Sleep 2 }
} while ($again)
if (-not $files) { "FAILED process $Id has ended, or Windows does not say what it has loaded"; exit 1 }

foreach ($process in $files | Group-Object Process) {
    $paths = @($process.Group | ForEach-Object { $_.Path })
    $windows = @($paths | Where-Object { $_.StartsWith("$env:SystemRoot\", [StringComparison]::OrdinalIgnoreCase) })
    "process $($process.Name): $($paths[0])"
    "  SHA-256 $((Get-FileHash -LiteralPath $paths[0] -Algorithm SHA256).Hash.ToLower())"
    $paths | Select-Object -Skip 1 | Where-Object { $_ -notin $windows } | ForEach-Object { "  $_" }
    "  and $($windows.Count) files in Windows' own folder: $(($windows | ForEach-Object { [IO.Path]::GetFileName($_) }) -join ', ')"
}
$wrong = @(Get-WrongFiles $Package @($files | ForEach-Object { $_.Path }) $needed)
$wrong | ForEach-Object { "FAILED $_" }
exit [int]($wrong.Count -gt 0)
