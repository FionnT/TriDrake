# Starts check.py with the build from source and its DLLs. Needs Python. scripts/test.ps1 -Unit runs this; -Package runs check.py with the package's program.
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\..\..\scripts\config.ps1"
$dlls = Set-TriDrake
foreach ($name in 'MODEL', 'DRAFT', 'MMPROJ') { Remove-Item "Env:TRIDRAKE_$name" -ErrorAction SilentlyContinue }
$env:PATH = ($dlls -join ';') + ';' + $env:PATH
& (Get-Command python).Source -I "$PSScriptRoot\check.py" "$TriDrakeRoot\build\tridrake.exe" ($dlls -join ';')
exit $LASTEXITCODE
