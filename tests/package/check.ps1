# The checks of a package (scripts/test.ps1 -Package, scripts/release.ps1) with made-up packages and stand-ins instead of TriDrake: would they notice a wrong
# file, a lost link, or a DLL that comes from somewhere else? Some seconds, no model.
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\package.ps1"
$root = Split-Path (Split-Path $PSScriptRoot)
$dir = (New-Item -ItemType Directory (Join-Path $env:TEMP "tridrake-package-$PID")).FullName
$shell = (Get-Process -Id $PID).Path
$failed = 0
function Check([string]$what, $good) { if (-not $good) { $script:failed++ }; "$(if ($good) { 'ok    ' } else { 'FAILED' }) $what" }
function Test-Refused([scriptblock]$command, [string]$why) { try { $null = & $command; $false } catch { "$_" -match $why } }
try {
    # ---- opening
    $made = "$dir\tridrake-9.9.9-windows-arm64"
    $null = New-Item -ItemType Directory "$made\docs"
    'not a program' | Set-Content "$made\tridrake.exe"
    'not a library' | Set-Content "$made\ggml-base.dll"
    Compress-Archive -Path $made -DestinationPath "$made.zip"
    $sum = (Get-FileHash "$made.zip" -Algorithm SHA256).Hash.ToLower()
    "$sum  tridrake-9.9.9-windows-arm64.zip" | Set-Content "$made.zip.sha256" -Encoding ascii
    $first = Open-Package "$made.zip" $dir 6>$null
    Check 'a ZIP file is unpacked into a folder with its name and checksum' ($first -eq "$dir\package-tridrake-9.9.9-windows-arm64-$($sum.Substring(0, 8))\tridrake-9.9.9-windows-arm64" -and (Test-Path "$first\tridrake.exe"))
    'mine' | Set-Content "$first\mark.txt"
    $second = Open-Package "$made.zip" $dir 6>$null
    Check 'a second time into another one' ($second -ne $first -and (Test-Path "$second\tridrake.exe") -and -not (Test-Path "$second\mark.txt") -and (Test-Path "$first\mark.txt"))
    Check 'a folder is taken as it is' ((Open-Package $made $dir) -eq $made)
    "$('0' * 64)  tridrake-9.9.9-windows-arm64.zip" | Set-Content "$made.zip.sha256" -Encoding ascii
    Check 'a ZIP file with another checksum is refused' (Test-Refused { Open-Package "$made.zip" $dir 6>$null } 'is not the file')
    Check 'and not unpacked' (@(Get-ChildItem $dir -Directory -Filter 'package-*').Count -eq 2)
    Check 'a folder without TriDrake is refused' (Test-Refused { Open-Package "$made\docs" $dir } 'one tridrake.exe')
    '{}' | Set-Content "$second\tridrake.json"
    Check 'and one with options of its own' (Test-Refused { Open-Package $second $dir } 'tridrake.json')

    # ---- the list of files
    $listed = (New-Item -ItemType Directory "$dir\listed\a folder").Parent.FullName
    'one' | Set-Content "$listed\tridrake.exe"; 'two' | Set-Content "$listed\a folder\b c.txt"
    Write-PackageList $listed
    Check 'a package gets a list of its files' ((Get-Content "$listed\package-files.txt") -match '^[0-9a-f]{64}  a folder/b c\.txt$' -and @(Get-Content "$listed\package-files.txt").Count -eq 2)
    Test-PackageList $listed
    'three' | Set-Content "$listed\more.txt"
    Check 'a file that is not on it is noticed' (Test-Refused { Test-PackageList $listed } 'more.txt')
    Remove-Item "$listed\more.txt"; 'other' | Set-Content "$listed\tridrake.exe"
    Check 'so is a changed one' (Test-Refused { Test-PackageList $listed } 'tridrake.exe')
    Remove-Item "$listed\tridrake.exe"
    Check 'and a missing one' (Test-Refused { Test-PackageList $listed } 'not there')

    # ---- links
    '[a](docs/A.md#b) [b](docs) [c](lost.md) [d](https://example.com/x.md) [e](#e) [f](../outside.md) [g](docs/lost%20too.md#g)', '```', '[h](example.md)', '```' | Set-Content "$made\README.md"
    'text' | Set-Content "$made\docs\A.md"
    'text' | Set-Content "$dir\outside.md"
    Check 'links that lead nowhere are found' ((@(Get-LostLinks $made 'README.md') -join ' ') -eq 'lost.md ../outside.md docs/lost%20too.md#g')
    $texts = (New-Item -ItemType Directory "$dir\texts").FullName
    Copy-PackageTexts $root $texts
    $lost = @(Get-LostLinks $texts 'README.md')
    Check "all links of our README lead to something in the package $lost" (-not $lost)

    # ---- what was loaded
    $system = "$env:SystemRoot\System32"
    $good = "$made\tridrake.exe", "$made\ggml-base.dll", "$made\MSVCP140.dll", "$system\ntdll.dll", 'C:\Program Files\Other\other.dll'
    Check 'DLLs from the package and from Windows are fine' (-not (Get-WrongFiles $made $good))
    Check 'also if a driver loads a second copy of the runtime' (-not (Get-WrongFiles $made ($good + "$system\msvcp140.dll")))
    Check 'the runtime of this computer alone is not' ((Get-WrongFiles $made ("$made\tridrake.exe", "$system\VCRUNTIME140.dll")) -match '^vcruntime140.dll was not loaded from the package')
    Check 'nor a DLL of the package from elsewhere' ((Get-WrongFiles $made ($good + 'C:\build\ggml-base.dll')) -match '^ggml-base.dll was not .* C:\\build')
    Check 'nor one that the package lacks' ((Get-WrongFiles $made ($good + 'C:\build\ggml-opencl.dll')) -match '^ggml-opencl.dll was not loaded from the package')
    Check 'nor a missing one' ((Get-WrongFiles $made $good 'ggml-opencl.dll') -eq 'ggml-opencl.dll was not loaded')
    Check 'nor another program' ((Get-WrongFiles $made ("$dir\tridrake.exe", "$made\ggml-base.dll")) -match '^tridrake.exe was not')

    # ---- a running program: one process starts a second one, and that loads two libraries, which are copies of a small one of Windows
    $null = New-Item -ItemType Directory "$dir\elsewhere"
    Copy-Item "$system\version.dll" "$made\ggml-opencl.dll"
    Copy-Item "$system\version.dll" "$dir\elsewhere\ggml-hexagon.dll"
    @'
param([string]$Dir, [string]$Made, [switch]$Second)
if (-not $Second) {
    Start-Process (Get-Process -Id $PID).Path -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$PSCommandPath`"", '-Dir', "`"$Dir`"", '-Made', "`"$Made`"", '-Second' -WindowStyle Hidden -Wait
    exit
}
$loader = Add-Type -Name Loader -Namespace Test -PassThru -MemberDefinition '[DllImport("kernel32.dll", CharSet = CharSet.Unicode)] public static extern IntPtr LoadLibrary(string name);'
$null = $loader::LoadLibrary("$Made\ggml-opencl.dll"); $null = $loader::LoadLibrary("$Dir\elsewhere\ggml-hexagon.dll")
for ($k = 0; $k -lt 120 -and -not (Test-Path "$Dir\end"); ++$k) { Start-Sleep -Milliseconds 500 }
'@ | Set-Content "$dir\stand-in.ps1"
    $program = Start-Process $shell -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$dir\stand-in.ps1`"", '-Dir', "`"$dir`"", '-Made', "`"$made`"" -WindowStyle Hidden -PassThru
    $said = & $shell -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\loaded.ps1" -Id $program.Id -Package $made -Need 'ggml-opencl.dll,ggml-hexagon.dll' -WaitSec 30
    $code = $LASTEXITCODE
    Check 'the files of a running program are listed, those of its second process too' ($said -contains "  $made\ggml-opencl.dll" -and @($said -match '^process \d').Count -eq 2)
    Check 'and the one from elsewhere is the fault' ($code -eq 1 -and ($said -match '^FAILED ggml-hexagon.dll was not loaded from the package') -and -not ($said -match '^FAILED ggml-opencl'))
    'end' | Set-Content "$dir\end"
    Check 'reading them has not ended the program' ($program.WaitForExit(20000)) # it ends only now, by itself
    $said = & $shell -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\loaded.ps1" -Id $program.Id -Package $made
    Check 'a program that has ended is no proof' ($LASTEXITCODE -eq 1 -and $said -match 'has ended')
} finally {
    'end' | Set-Content "$dir\end" -ErrorAction SilentlyContinue
    if ($program) { $null = $program.WaitForExit(20000) }
    Remove-Item -Recurse -Force $dir -ErrorAction SilentlyContinue
}
"$failed failed"
exit [int]($failed -gt 0)
