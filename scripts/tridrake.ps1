# Starts the tridrake program with this machine's model and libraries (tridrake.local.json).
# usage: tridrake.ps1 [options] [question]      tridrake.ps1 --help lists the options
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
$old = $env:PATH
try {
    $cpu = $args -contains '--cpu'
    $env:PATH = ((Set-TriDrake -Npu:(-not $cpu -and $args -notcontains '--gpu') -Gpu:(-not $cpu -and $args -notcontains '--npu')) + $env:PATH) -join ';'
    & "$TriDrakeRoot\build\tridrake.exe" @args
} finally { $env:PATH = $old }
