# Runs one tridrake-lab job through the memory guard. Without arguments it lists the jobs.
# usage: lab.ps1 [-Job] <job and arguments> [-Npu | -Gpu] [-Name label] [-MaxSec 90] [-Log file] [-Exe other program] [-Model other.gguf] [-Ref its reference folder]
# example: & scripts\lab.ps1 npu, 'state=prose', 'run=edit/128/1' -Npu
param([string[]]$Job = @(), [switch]$Npu, [switch]$Gpu, [string]$Name = '', [int]$MaxSec = 90, [double]$MinRam = 27, [string]$Log = '', [string]$Exe = '', [string]$Model = '', [string]$Ref = '')
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
if (-not $Exe) { $Exe = "$TriDrakeRoot\build\tridrake-lab.exe" }
if (-not $Log) { $Log = "$TriDrakeRoot\out\lab.txt" }
$dlls = Set-TriDrake -Npu:($Npu -or ($Job.Count -and $Job[0] -in 'npu', 'both', 'split', 'npuread')) -Gpu:($Gpu -or ($Job.Count -and $Job[0] -in 'gpu', 'gpulayers', 'recurrence', 'both'))
if ($Model) { $env:TRIDRAKE_MODEL = (Resolve-Path $Model).Path }
if ($Ref) { $env:TRIDRAKE_REF = (Resolve-Path $Ref).Path }
$battery = (Get-CimInstance Win32_Battery).BatteryStatus -eq 1
# starting takes the NPU a minute and ending half of one; a program stopped in that time can leave the NPU unusable for minutes
if ($Job.Count -and $Job[0] -in 'npu', 'both', 'split') { $MaxSec = [math]::Max($MaxSec, 180) + 90 }
$need = if ($Job.Count) { $MinRam } else { 0 }
& "$PSScriptRoot\guard.ps1" -Name "lab $Name $($Job -join ' ') battery=$battery $(Get-Date -Format s)" -Log $Log -Exe $Exe -ArgList $Job -Path $dlls -MinRam $need -MaxSec $MaxSec
