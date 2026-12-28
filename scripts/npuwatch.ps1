# Writes down every second which programs compute on the NPU, until the file <Out>.stop appears or the time is up. It only reads counters.
# Compare it with the times in the trace (TRIDRAKE_TRACE=1) when a batch takes much longer than its neighbours.
# usage: npuwatch.ps1 -Out <file> [-MaxSec 900]
param([Parameter(Mandatory)][string]$Out, [int]$MaxSec = 900)
$ErrorActionPreference = 'Stop'
# the NPU is the adapter that has compute engines only
$all = (Get-Counter '\GPU Engine(*)\Running Time').CounterSamples.InstanceName | ForEach-Object {
    if ($_ -match 'luid_(\w+?)_phys_\d+_eng_\d+_engtype_(.*)$') { [pscustomobject]@{ Adapter = $Matches[1]; Kind = $Matches[2] } }
}
$npu = $all | Group-Object Adapter | Where-Object { -not ($_.Group | Where-Object Kind -ne 'compute') } | Select-Object -First 1 -ExpandProperty Name
if (-not $npu) { throw 'no adapter with compute engines only' }
"$(Get-Date -Format HH:mm:ss) watching adapter $npu" | Out-File $Out -Encoding utf8
$before = @{}; $names = @{}; $clock = [Diagnostics.Stopwatch]::StartNew(); $first = $true
while ($clock.Elapsed.TotalSeconds -lt $MaxSec -and -not (Test-Path "$Out.stop")) {
    try { $now = (Get-Counter "\GPU Engine(*luid_$npu*)\Running Time" -ErrorAction Stop).CounterSamples } catch { Start-Sleep 1; continue }
    $line = foreach ($s in $now) {
        $null = $s.InstanceName -match '^pid_(\d+)_'; $id = $Matches[1]; $ms = $s.RawValue / 1e4
        if (-not $names.ContainsKey($id)) { $names[$id] = (Get-Process -Id $id -ErrorAction SilentlyContinue).ProcessName }
        $was = if ($before.ContainsKey($s.InstanceName)) { $before[$s.InstanceName] } else { 0 }
        $before[$s.InstanceName] = $ms
        if ($ms - $was -gt 0.5) { '{0} {1} {2:N0} ms' -f $names[$id], $id, ($ms - $was) }
    }
    if ($line -and -not $first) { "$(Get-Date -Format HH:mm:ss) $($line -join '; ')" | Out-File $Out -Append -Encoding utf8 }
    $first = $false
    Start-Sleep -Milliseconds 900
}
Remove-Item "$Out.stop" -ErrorAction SilentlyContinue
