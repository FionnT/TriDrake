# Tests. -Unit: about a minute, no model, and with stand-ins the memory guard, the installer, the checks for a package and updates; needs Python. -Model: about 2 minutes on the CPU,
# needs 27 GB of free RAM. -Npu: about 3 minutes more.
# -Gpu, -Both, -Split: the same as -Npu with the GPU as reader, NPU and GPU together, or NPU and CPU, which is for computers with 32 GB.
# -Write: about 30 minutes. The GPU writes: against the CPU from the same state, in passes of every width, back to the CPU, and a failure in the middle. Then the same with the
# NPU reading its share in the GPU's memory, and with a cache that begins small and grows.
# At last conversations that wait while the cache moves, texts with the same beginning, a draft model that fails on the GPU, an SSD that fails, and layers
# that change hands for a long text.
# -Server: about 3 minutes, asks the server questions the way chat programs and coding tools do; needs Python. The server runs on the CPU alone and
# with NPU and GPU together; with -Npu also as on a computer without our GPU library, with -Gpu on the GPU alone, with -Split on NPU
# and CPU, with -Write with the GPU writing, once without and once with the NPU. That takes 3 minutes more each.
# -Long: about 9 minutes, the server as TriDrake starts without options, with texts of 60,000 tokens and more: layers change hands between GPU and NPU while
# conversations wait and clients leave.
# -Page: seconds, no model. The chat page in Edge, without a window; needs Python.
# -Sdk: half a minute, the same through the official Python packages; docs/TESTING.md says how to get them.
# Each set stops at the first failure. The texts and llama.cpp's results come from the reference folder in tridrake.local.json.
#
# All of these test the build from source in build\, with the DLLs from tridrake.local.json; -Model, -Npu, -Gpu, -Both and -Write use the lab program, which
# is not in the package. So they are no evidence about a ZIP file.
# -Package <ZIP file, or folder with the unpacked package>: the test of what people download, about 35 minutes, needs Python. It unpacks the ZIP into a new folder
# below out\ and runs only the tridrake.exe in there, with that folder and Windows' own in the path: --help, --check, and the server in all its modes. It prints
# which files were loaded, and fails if a DLL comes from elsewhere. Only the models are those of tridrake.local.json. With -Server, -Both, -Gpu, -Write or
# -Long it leaves out --check and runs only these servers of tests\server\check.py: cpu and both, both, gpu, write and save, long.
param([switch]$Unit, [switch]$Model, [switch]$Npu, [switch]$Gpu, [switch]$Both, [switch]$Split, [switch]$Write, [switch]$Server, [switch]$Long, [switch]$Sdk, [switch]$Page, [string]$Package = '')
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\config.ps1"
function Test-Exit([string]$what) { if ($LASTEXITCODE) { throw "$what failed (exit $LASTEXITCODE)" } }
if ($Package) {
    if ($Unit -or $Model -or $Npu -or $Split -or $Sdk -or $Page) { throw '-Unit, -Model, -Npu, -Split, -Sdk and -Page test a build from source. -Package goes alone or with -Server, -Both, -Gpu, -Write or -Long' }
    . "$TriDrakeRoot\tests\package\package.ps1"
    $folder = Open-Package $Package "$TriDrakeRoot\out"
    $exe = "$folder\tridrake.exe"
    $sum = (Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash.ToLower()
    "testing $exe"
    "SHA-256 $sum"
    $python = (Get-Command python).Source
    Set-TriDrake -ModelsOnly
    $sets = @(if ($Server) { 'cpu' }) + @(if ($Server -or $Both) { 'both' }) + @(if ($Gpu) { 'gpu' }) + @(if ($Write) { 'write', 'save' }) + @(if ($Long) { 'long' })
    $all = $sets.Count -eq 0
    if ($all) { $sets = 'save', 'long', 'both', 'gpu', 'write', 'cpu' } # the first one is how TriDrake starts without options
    $run = @{ Log = "$TriDrakeRoot\out\package.txt"; Path = $folder }
    $old = $env:PATH
    Push-Location -LiteralPath $folder # Windows looks for DLLs in the present folder too
    try {
        $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
        $said = @(& "$PSScriptRoot\guard.ps1" @run -Name "package --help $(Get-Date -Format s)" -Exe $exe -ArgList '--help' -MinRam 0 -MaxSec 60)
        if ($LASTEXITCODE) { $said }
        Test-Exit "$exe --help"
        'it starts: --help is fine'
        Test-PackageList $folder
        & $python -I "$TriDrakeRoot\tests\update\check.py" $exe $folder
        Test-Exit 'updates of the package'
        if ($all) {
            $said = @(& "$PSScriptRoot\guard.ps1" @run -Name "package --check $(Get-Date -Format s)" -Exe $exe -ArgList '--check' -MaxSec 600)
            $said
            Test-Exit "$exe --check"
            foreach ($part in 'Reading: NPU and GPU, \d', 'Writing: GPU, \d', 'Everything works\.') { if (-not ($said -match "^$part")) { throw "--check does not say '$part', so not everything was tested" } }
            $said = @(& "$PSScriptRoot\guard.ps1" @run -Name "package --check --gpu $(Get-Date -Format s)" -Exe $exe -ArgList '--check', '--gpu' -MaxSec 600)
            $said
            Test-Exit "$exe --check --gpu"
            if (-not ($said -match '^Everything that was tested works\.')) { throw 'with the GPU alone, --check ends without a result' }
        }
        foreach ($set in $sets) {
            & "$PSScriptRoot\guard.ps1" @run -Name "package, server $set $(Get-Date -Format s)" -Exe $python `
                -ArgList '-I', "$TriDrakeRoot\tests\server\check.py", $exe, $set, "$TriDrakeRoot\out\package-$set.log", '--package' -MaxSec $(if ($set -eq 'long') { 1200 } else { 600 })
            Test-Exit "the package's server, $set"
        }
        "passed: $(if ($all) { '--help, --check' } else { '--help' }), server $($sets -join ', ')"
        "with $exe"
        "SHA-256 $sum"
        if (-not $all) { 'This was only a part of the test of a package. Without other options it runs everything' }
    } finally { Pop-Location; $env:PATH = $old }
    return
}
if (-not ($Unit -or $Model -or $Npu -or $Gpu -or $Both -or $Split -or $Write -or $Server -or $Long -or $Sdk -or $Page)) { $Unit = $true }
if ($Unit) {
    $old = $env:PATH
    try {
        $env:PATH = ((Set-TriDrake) + $env:PATH) -join ';'
        & "$TriDrakeRoot\build\tridrake-tests.exe" | Out-Host
        Test-Exit 'unit tests'
        # If Windows does not start the second process, the first one must not use the NPU: it would end here with an error of its own.
        $env:TRIDRAKE_TEST_NO_SECOND = '1'; $env:TRIDRAKE_TEST_ABORT = '1'
        $said = cmd /c "`"$TriDrakeRoot\build\tridrake.exe`" --npu --model `"$TriDrakeRoot\README.md`" hi 2>&1"
        $good = $LASTEXITCODE -eq 1 -and "$said" -match 'without the NPU'
        Remove-Item Env:TRIDRAKE_TEST_NO_SECOND, Env:TRIDRAKE_TEST_ABORT
        if (-not $good) { throw 'without its second process TriDrake must not use the NPU' }
        # a package from which a DLL has got lost: a message and no crash
        $few = New-Item -ItemType Directory (Join-Path ([IO.Path]::GetTempPath()) "tridrake-few-$PID")
        try {
            foreach ($f in 'ggml-base.dll', 'ggml-cpu.dll') { Copy-Item (Get-Command $f -CommandType Application | Select-Object -First 1).Source $few }
            $env:PATH = "$few;$env:SystemRoot\System32"
            $said = cmd /c "`"$TriDrakeRoot\build\tridrake.exe`" --cpu --model `"$TriDrakeRoot\README.md`" hi 2>&1"
            if ($LASTEXITCODE -ne 1 -or "$said" -notmatch 'llama\.dll, or a file that it needs, is missing') { throw "without llama.dll TriDrake must say what is missing, but it said (exit $LASTEXITCODE): $said" }
        } finally { Remove-Item -Recurse $few }
    } finally { $env:PATH = $old }
    # these five have nothing to do with each other, so they run at the same time
    $shell = (Get-Process -Id $PID).Path; $temp = [IO.Path]::GetTempPath()
    $checks = foreach ($c in @{ Folder = 'guard'; What = 'the memory guard' }, @{ Folder = 'installer'; What = 'the installer' }, @{ Folder = 'package'; What = 'the checks for a package' }, @{ Folder = 'update'; What = 'updates' },
        @{ Folder = 'memory'; What = 'the script for the graphics memory' }) {
        $c.Log = Join-Path $temp "tridrake-$($c.Folder)-$PID.txt"
        $c.Run = Start-Process $shell -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$TriDrakeRoot\tests\$($c.Folder)\check.ps1`"" -NoNewWindow -PassThru -RedirectStandardOutput $c.Log -RedirectStandardError "$($c.Log).err"
        $null = $c.Run.Handle # without this Windows PowerShell does not learn the exit code
        $c
    }
    $failed = @()
    foreach ($c in $checks) {
        $c.Run.WaitForExit()
        Get-Content $c.Log, "$($c.Log).err" | Out-Host
        Remove-Item $c.Log, "$($c.Log).err"
        if ($c.Run.ExitCode) { $failed += "$($c.What) failed (exit $($c.Run.ExitCode))" }
    }
    if ($failed) { throw ($failed -join ', ') }
}
if ($Page) {
    & (Get-Command python).Source -I "$TriDrakeRoot\tests\page\server.py" --test | Out-Host
    Test-Exit 'the chat page'
}
if ($Model) {
    & "$PSScriptRoot\lab.ps1" widths -Name test
    Test-Exit 'widths'
    & "$PSScriptRoot\lab.ps1" check -Name test
    Test-Exit 'check'
    & "$PSScriptRoot\lab.ps1" draft, "$env:TRIDRAKE_REF\newcode.ids;$env:TRIDRAKE_REF\edit.ids", 128 -Name test
    Test-Exit 'draft'
    & "$PSScriptRoot\lab.ps1" saved, "$env:TRIDRAKE_REF\edit.ids", "$TriDrakeRoot\out" -Name test
    Test-Exit 'saved'
}
foreach ($reader in @(if ($Npu) { 'npu' }) + @(if ($Gpu) { 'gpu' }) + @(if ($Both) { 'both' }) + @(if ($Split) { 'split' })) {
    & "$PSScriptRoot\lab.ps1" $reader, 'state=prose;longtext1537', 'talk=longtext3300', 'memory=longtext3300', 'run=edit/96/0' -Name test -MaxSec 240
    Test-Exit $reader
}
if ($Write) {
    & "$PSScriptRoot\lab.ps1" recurrence -Name test -MinRam 6
    Test-Exit 'the recurrence on the GPU'
    $env:TRIDRAKE_WRITE = 'gpu'
    try {
        & "$PSScriptRoot\lab.ps1" gpu, 'write=newcode;edit;docs33k:2048/64' -Name test -MaxSec 300
        Test-Exit 'writing on the GPU'
        & "$PSScriptRoot\lab.ps1" both, 'state=longtext1537', 'talk=longtext3300', 'write=newcode;edit/64' -Name test -MaxSec 240
        Test-Exit 'writing on the GPU, reading on NPU and GPU'
        $env:TRIDRAKE_ROWS = '512'; $env:TRIDRAKE_CTX = '32768'
        & "$PSScriptRoot\lab.ps1" both, 'alone=docs33k', 'grow=docs33k' -Name test -MaxSec 420
        Test-Exit 'a cache that grows'
        & "$PSScriptRoot\lab.ps1" both, 'growfails=docs33k' -Name test -MaxSec 240 # it needs a short cache and leaves a long one
        Test-Exit 'a cache that cannot grow'
        & "$PSScriptRoot\lab.ps1" both, 'roomfails=docs33k' -Name test -MaxSec 240
        Test-Exit 'no room for the answer'
        Remove-Item Env:TRIDRAKE_ROWS; $env:TRIDRAKE_CTX = '65536'
        & "$PSScriptRoot\lab.ps1" both, 'spread=docs33k' -Name test -MaxSec 420
        Test-Exit 'layers that change hands'
        $env:TRIDRAKE_ROWS = '4096'; $env:TRIDRAKE_CTX = '8192'
        & "$PSScriptRoot\lab.ps1" both, 'waiting=longtext3300', 'beginning=longtext3300', 'draftfails=docs33k:4096;edit/64', 'rowsmissing=longtext3300' -Name test -MaxSec 420
        Test-Exit 'conversations that wait, and a draft model that fails'
    } finally { Remove-Item Env:TRIDRAKE_WRITE, Env:TRIDRAKE_ROWS, Env:TRIDRAKE_CTX -ErrorAction SilentlyContinue }
}
if ($Sdk -and -not (Test-Path "$TriDrakeRoot\out\sdk")) { throw 'the packages are missing: see docs/TESTING.md' }
if ($Server -or $Long -or $Sdk) {
    $python = (Get-Command python).Source
    foreach ($set in @(if ($Server) { 'cpu', 'both' }) + @(if ($Server -and $Npu) { 'npu' }) + @(if ($Server -and $Split) { 'split' }) + @(if ($Server -and $Gpu) { 'gpu' }) + @(if ($Server -and $Write) { 'write', 'save' }) + @(if ($Long) { 'long' }) + @(if ($Sdk) { 'sdk' })) {
        $dlls = Set-TriDrake -Npu:($set -in 'npu', 'split', 'both', 'save', 'long') -Gpu:($set -in 'gpu', 'both', 'write', 'save', 'long')
        & "$PSScriptRoot\guard.ps1" -Name "server $set $(Get-Date -Format s)" -Log "$TriDrakeRoot\out\server.txt" -Exe $python `
            -ArgList '-I', "$TriDrakeRoot\tests\server\check.py", "$TriDrakeRoot\build\tridrake.exe", $set, "$TriDrakeRoot\out\server-$set.log" -Path $dlls -MaxSec $(if ($set -eq 'long') { 1200 } else { 420 })
        Test-Exit "server, $set"
    }
}
