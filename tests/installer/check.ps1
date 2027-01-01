# scripts/get-models.ps1 without network and without the models: does it check what is there already, leave the user's files alone, go on after an interruption, and
# write tridrake.json only when everything is right? A few seconds. Each case runs a copy in which the table of files names three small ones; curl.exe
# takes them from a folder, by file://. -Script tests another version.
param([string]$Script = (Join-Path $PSScriptRoot '..\..\scripts\get-models.ps1'))
$ErrorActionPreference = 'Stop'
$dir = Join-Path $env:TEMP "tridrake-installer-$PID"
$null = New-Item -ItemType Directory $dir # not one that exists: it is deleted at the end
$dir = (Get-Item -LiteralPath $dir).FullName
$shell = (Get-Process -Id $PID).Path
$failed = 0
function Check([string]$what, [bool]$good) { if (-not $good) { $script:failed++ }; "$(if ($good) { 'ok    ' } else { 'FAILED' }) $what" }

function New-Bytes([int]$count, [int]$seed) { $b = New-Object byte[] $count; (New-Object Random $seed).NextBytes($b); , $b }
function Write-Bytes([string]$path, [byte[]]$bytes) { $null = New-Item -ItemType Directory -Force (Split-Path $path); [IO.File]::WriteAllBytes($path, $bytes) }
$names = 'model.gguf', 'draft.gguf', 'mmproj.gguf'
$right = @{ 'model.gguf' = New-Bytes 6000 1; 'draft.gguf' = New-Bytes 3000 2; 'mmproj.gguf' = New-Bytes 4000 3 }
# three servers: one with the files, one with nothing, and one whose files are right in their second half only, so that starting again instead of going on shows
$null = New-Item -ItemType Directory "$dir\nothing"
# The newest version on them has other files, as if the makers had replaced theirs: the script has to ask for the one that it knows.
$commit = '0123456789abcdef0123456789abcdef01234567'
foreach ($n in $names) {
    Write-Bytes "$dir\files\maker\page\resolve\$commit\$n" $right[$n]
    Write-Bytes "$dir\files\maker\page\resolve\main\$n" (New-Bytes $right[$n].Length 8)
    $half = $right[$n].Length / 2
    Write-Bytes "$dir\halves\maker\page\resolve\$commit\$n" ((New-Bytes $half 9) + $right[$n][$half..($right[$n].Length - 1)])
}

$text = [IO.File]::ReadAllText((Resolve-Path -LiteralPath $Script).ProviderPath)
$table = [regex]'(?s)\$files = @\(\r?\n.*?\r?\n\)'
if ($table.Matches($text).Count -ne 1) { throw 'the table of files is not where this test expects it' }
# a folder with a copy of the script, a tridrake.json and what is in the folder of the models before the start; $size replaces the size of all files
function New-Case([string]$name, [hashtable]$there = @{}, [long]$size = 0) {
    $rows = foreach ($n in $names) {
        $sum = [BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash($right[$n])).Replace('-', '').ToLower()
        "@{ Key = '$($n.Replace('.gguf', ''))'; What = 'a test file'; Name = '$n'; Page = 'maker/page'; Commit = '$commit'; Size = $(if ($size) { $size } else { $right[$n].Length }); Sum = '$sum' }"
    }
    $script:case = "$dir\$name"; $script:models = "$case\models"
    $null = New-Item -ItemType Directory "$case\models"
    [IO.File]::WriteAllText("$case\get-models.ps1", $table.Replace($text, { "`$files = @(`n$($rows -join "`n")`n)" }))
    [IO.File]::WriteAllText("$case\tridrake.json", '{ "model": "old.gguf", "ctx": 65536, "mode": "quiet" }')
    foreach ($n in $there.Keys) { [IO.File]::WriteAllBytes("$models\$n", $there[$n]) }
}
# names, sizes and contents of all files of the case; the large ones are empty
function Get-State {
    (Get-ChildItem -LiteralPath $case -Recurse -File | ForEach-Object { "$($_.FullName) $($_.Length) $(if ($_.Length -lt 1e6) { (Get-FileHash -LiteralPath $_.FullName).Hash })" }) -join "`n"
}
# as a user starts it, in a process of its own
function Invoke-Script([string]$server, [string]$more = '-Yes', [string]$before = '') {
    $script:old = Get-State
    $said = cmd /c "$before`"$shell`" -NoProfile -ExecutionPolicy Bypass -File `"$case\get-models.ps1`" -From $(([Uri]"$dir\$server").AbsoluteUri) $more 2>&1"
    $script:code = $LASTEXITCODE; $script:said = "$said" -replace '[\s|]' # error messages are broken into lines
}
function Test-Said([string]$what) { $said.Contains(($what -replace '[\s|]')) }
function Test-Right([string]$n) { (Test-Path -LiteralPath "$models\$n") -and (Get-FileHash -LiteralPath "$models\$n").Hash -eq (Get-FileHash "$dir\files\maker\page\resolve\$commit\$n").Hash }
function Test-AllRight { $code -eq 0 -and (Test-Right 'model.gguf') -and (Test-Right 'draft.gguf') -and (Test-Right 'mmproj.gguf') }
function Test-Untouched { $code -eq 1 -and (Get-State) -eq $old }
function Get-Settings { Get-Content -LiteralPath "$case\tridrake.json" -Raw -Encoding UTF8 | ConvertFrom-Json }
function Get-Checks([string]$n) { [regex]::Matches($said, "Checking$([regex]::Escape($n))").Count }

try {
    Check 'every file has an address that does not change' ([regex]::Matches($table.Match($text).Value, "Commit = '[0-9a-f]{40}'").Count -eq 3 -and -not $text.Contains('/resolve/main/'))
    New-Case 'fresh'
    Invoke-Script 'files'
    Check 'with nothing there, all files are downloaded' ((Test-AllRight) -and -not (Get-ChildItem $models -Exclude $names))
    $s = Get-Settings; $folder = $models.Replace('\', '/')
    Check 'tridrake.json names them, and other settings in it stay' ($s.model -eq "$folder/model.gguf" -and $s.draft -eq "$folder/draft.gguf" -and $s.mmproj -eq "$folder/mmproj.gguf" -and
        $s.ctx -eq 65536 -and $s.mode -eq 'quiet')
    Invoke-Script 'nothing'
    Check 'the second time each is checked once, and none is downloaded' ((Test-AllRight) -and (Get-Checks 'model.gguf') -eq 1 -and (Get-Checks 'draft.gguf') -eq 1 -and (Get-Checks 'mmproj.gguf') -eq 1)

    # the script for the graphics memory, here a stand-in
    New-Case 'offer'
    [IO.File]::WriteAllText("$case\graphics-memory.ps1", "'the offer: ' + (Read-Host 'Change it?')")
    Invoke-Script 'files'
    Check '-Yes does not offer to raise the limit for graphics memory' ((Test-AllRight) -and -not (Test-Said 'the offer'))
    Remove-Item "$models\*"
    Invoke-Script 'files' '' '(echo y& echo n) | '
    Check 'without it the offer comes after the models, with a question of its own' ((Test-AllRight) -and (Test-Said 'the offer: n') -and (Get-Settings).model)

    # the draft model is missing in the next three: it must not be downloaded before the others are found wrong
    New-Case 'size' @{ 'model.gguf' = $right['model.gguf'][0..999]; 'mmproj.gguf' = $right['mmproj.gguf'] + 1 }
    Invoke-Script 'files'
    Check 'a file that is too short or too long is left alone, and nothing is downloaded or written' (Test-Untouched)
    Check 'the message names both, with the sizes' ((Test-Said "Wrong size: $models\model.gguf has 1000 bytes and should have 6000.") -and
        (Test-Said "Wrong size: $models\mmproj.gguf has 4001 bytes and should have 4000.") -and (Test-Said 'Rename or delete it') -and (Test-Said '-Folder'))
    Check 'and it comes before the question' (-not (Test-Said 'To download'))
    New-Case 'content' @{ 'model.gguf' = New-Bytes 6000 7; 'mmproj.gguf' = $right['mmproj.gguf'] }
    Invoke-Script 'files'
    Check 'a file of the right size with something else in it, too' ((Test-Untouched) -and (Test-Said "Wrong checksum (SHA-256): $models\model.gguf") -and -not (Test-Said "$models\mmproj.gguf has"))
    New-Case 'brackets'
    $null = New-Item -ItemType Directory "$case\my models [1]"; [IO.File]::WriteAllBytes("$case\my models [1]\model.gguf", (New-Bytes 6000 7))
    Invoke-Script 'files' "-Yes -Folder `"$case\my models [1]`""
    Check 'also in a folder with spaces and brackets in its name' ((Test-Untouched) -and (Test-Said 'Wrong checksum'))

    New-Case 'resume' @{ 'model.gguf.part' = $right['model.gguf'][0..2999]; 'draft.gguf.part' = $right['draft.gguf']; 'mmproj.gguf.part' = $right['mmproj.gguf'][0..1999] }
    Invoke-Script 'halves'
    Check 'a .part file goes on where it stopped, and a complete one is not downloaded again' (Test-AllRight)
    New-Case 'long' @{ 'model.gguf.part' = $right['model.gguf'] + 1; 'model.gguf.broken' = [byte[]](1, 2); 'model.gguf.broken2' = [byte[]](3, 4) }
    Invoke-Script 'files'
    Check 'one that is too long is kept under a free name, and the file is downloaded again' ((Test-AllRight) -and (Get-Item "$models\model.gguf.broken3").Length -eq 6001 -and
        (Get-Item "$models\model.gguf.broken").Length -eq 2 -and (Get-Item "$models\model.gguf.broken2").Length -eq 2)
    New-Case 'broken' @{ 'model.gguf.part' = New-Bytes 6000 7; 'model.gguf.broken' = [byte[]](1, 2) }
    $settings = [IO.File]::ReadAllText("$case\tridrake.json")
    Invoke-Script 'nothing'
    Check 'a complete one with something else in it is kept too, with a message' ($code -eq 1 -and (Test-Said 'It is now called model.gguf.broken2') -and (Get-Item "$models\model.gguf.broken2").Length -eq 6000 -and
        (Get-Item "$models\model.gguf.broken").Length -eq 2 -and -not (Test-Path "$models\model.gguf") -and [IO.File]::ReadAllText("$case\tridrake.json") -eq $settings)
    New-Case 'stopped' @{ 'model.gguf.part' = $right['model.gguf'][0..2999] }
    Invoke-Script 'nothing'
    Check 'when the download stops, the .part file stays for the next time' ((Test-Untouched) -and (Test-Said 'Start this script again to go on from there'))

    New-Case 'json' @{ 'model.gguf' = $right['model.gguf'] }
    foreach ($bad in '{ "model": "C:/x.gguf", ', "{ // mine`n `"ctx`": 65536 }", '["ctx"]', '') {
        # PowerShell 7 reads comments
        if ($bad -match '//' -and $PSVersionTable.PSVersion.Major -gt 5) { continue }
        [IO.File]::WriteAllText("$case\tridrake.json", $bad)
        Invoke-Script 'files'
        Check "a tridrake.json that cannot be read is not overwritten, and nothing is downloaded: $($bad -replace '\s+', ' ')" ((Test-Untouched) -and (Test-Said 'is not valid JSON'))
    }

    New-Case 'nopictures' @{ 'mmproj.gguf' = [byte[]](1, 2) }
    Invoke-Script 'files' '-Yes -NoPictures'
    Check '-NoPictures: the picture encoder is left out' ($code -eq 0 -and (Test-Right 'model.gguf') -and (Test-Right 'draft.gguf') -and (Get-Item "$models\mmproj.gguf").Length -eq 2 -and
        -not (Get-Settings).mmproj -and (Get-Settings).model -eq "$($models.Replace('\', '/'))/model.gguf")

    # the real table, with its sizes beyond 32 bits: the answer is no, and the address leads to an empty folder
    New-Case 'real'
    [IO.File]::WriteAllText("$case\get-models.ps1", $text)
    Invoke-Script 'nothing' '' 'echo n| '
    Check 'the real files: 43.2 GB to download' ($said -match 'Todownload:43[.,]2GB' -and (Get-State) -eq $old)

    # SetLength takes the room on the drive, but writes nothing
    New-Case 'count' @{ 'model.gguf.part' = [byte[]]@(); 'draft.gguf.part' = [byte[]]@(); 'mmproj.gguf' = [byte[]]@() } 500000000
    foreach ($e in @('model.gguf.part', 200000000), @('draft.gguf.part', 600000000), @('mmproj.gguf', 500000000)) {
        $f = [IO.File]::OpenWrite("$models\$($e[0])"); try { $f.SetLength($e[1]) } finally { $f.Dispose() }
    }
    Invoke-Script 'nothing' '' 'echo n| '
    Check 'of 0.5 GB each: with 0.2 there 0.3 are missing, with 0.6 all, with a whole file nothing' ($said -match 'Todownload:0[.,]8GB')
    Check 'after the answer no, everything is as it was' ($code -eq 0 -and (Get-State) -eq $old)
    New-Case 'room' @{} 1000000000000000000
    Invoke-Script 'files'
    Check 'without enough room nothing is downloaded' ((Test-Untouched) -and (Test-Said 'There is not enough room on this drive'))
} finally { Remove-Item -Recurse -Force -LiteralPath $dir -ErrorAction SilentlyContinue }
"$failed failed"
exit [int]($failed -gt 0)
