# Builds everything into build/ and runs the unit tests. Needs Visual Studio with "C++ Clang tools" and its CMake and Ninja.
# usage: build.ps1 [-Clean] [-NoTests]      Paths to llama.cpp come from CMakeUserPresets.json, see docs/BUILDING.md
param([switch]$Clean, [switch]$NoTests)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -property installationPath
if (-not $vs) { throw 'Visual Studio not found' }
$cm = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake"
# take over the developer environment for Arm64
cmd /c "call `"$vs\VC\Auxiliary\Build\vcvarsall.bat`" arm64 >nul 2>nul && set" | ForEach-Object {
    if ($_ -match '^(PATH|INCLUDE|LIB|LIBPATH|WindowsSdk\w+|VCINSTALLDIR|VCToolsInstallDir)=(.*)$') { Set-Item "Env:$($matches[1])" $matches[2] }
}
$env:PATH = "$vs\VC\Tools\Llvm\ARM64\bin;$cm\CMake\bin;$cm\Ninja;$env:PATH"
if ($Clean -and (Test-Path "$root\build")) { Remove-Item -Recurse -Force "$root\build" }
Push-Location $root
try {
    if (-not (Test-Path 'CMakeUserPresets.json')) { throw 'CMakeUserPresets.json is missing: copy the example in docs/BUILDING.md and set your paths' }
    cmake --preset local | Out-Host
    if ($LASTEXITCODE) { throw 'configuring failed' }
    cmake --build --preset local -- -k 0 | Out-Host
    if ($LASTEXITCODE) { throw 'the build failed' }
    if (-not $NoTests) { & "$PSScriptRoot\test.ps1" -Unit }
    'Start TriDrake with scripts\tridrake.ps1, not with build\tridrake.exe: the script finds the DLLs and the models.'
} finally { Pop-Location }
