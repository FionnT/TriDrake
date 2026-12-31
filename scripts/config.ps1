# Reads tridrake.local.json (this machine's paths, not in git; see docs/BUILDING.md) and prepares the environment for a program.
# usage: . config.ps1; $path = Set-TriDrake [-Npu] [-Gpu]      returns the DLL folders for guard.ps1 -Path
#        Set-TriDrake -ModelsOnly      for a program that has its DLLs next to it: returns nothing
$TriDrakeRoot = Split-Path $PSScriptRoot
function Set-TriDrake([switch]$Npu, [switch]$Gpu, [switch]$ModelsOnly) {
    $file = Join-Path $TriDrakeRoot 'tridrake.local.json'
    if (-not (Test-Path $file)) { throw 'tridrake.local.json is missing: copy the example in docs/BUILDING.md and set your paths' }
    $c = Get-Content $file -Raw | ConvertFrom-Json
    $full = { param($p) if ([IO.Path]::IsPathRooted($p)) { $p } else { Join-Path $TriDrakeRoot $p } }
    $env:TRIDRAKE_MODEL = & $full $(if ($ModelsOnly -and $c.packageModel) { $c.packageModel } else { $c.model })
    $env:TRIDRAKE_DRAFT = if ($c.draft) { & $full $c.draft } else { '' }
    $env:TRIDRAKE_REF = if ($c.ref) { & $full $c.ref } else { '' }
    $env:TRIDRAKE_MMPROJ = if ($c.mmproj) { & $full $c.mmproj } else { '' } # the picture encoder; may be missing
    if ($ModelsOnly) { return }
    $name = if ($Npu) { 'npuDlls' } elseif ($Gpu) { 'gpuDlls' } else { 'cpuDlls' }
    $folders = @($c.$name | ForEach-Object { & $full $_ })
    if ($Npu -and $Gpu -and $folders -and $c.gpuDlls) { # the GPU library, then as for the NPU; without it the NPU reads alone
        $library = & $full @($c.gpuDlls)[0]
        if (Test-Path $library) { $folders = @($library) + $folders }
    }
    if (-not $folders) { throw "tridrake.local.json has no $name" }
    $missing = @($folders | Where-Object { -not (Test-Path $_) })
    if ($missing) { throw "tridrake.local.json: these folders in $name do not exist: $($missing -join ', ')" }
    $folders
}
