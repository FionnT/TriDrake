# Downloads the models that TriDrake recommends, checks them, and writes tridrake.json, so that tridrake.exe finds them. Nobody has to use it: any file in
# docs/MODELS.md will do, named with --model or in tridrake.json.
# usage: get-models.ps1 [-Folder models] [-Yes] [-NoPictures]      An interrupted download goes on where it stopped.
param([string]$Folder = '', [switch]$Yes, [switch]$NoPictures, [string]$From = 'https://huggingface.co')
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
if (-not $Folder) { $Folder = Join-Path $here 'models' }
# Commit: the version of the page on Hugging Face that has the file with this size and checksum. Its address stays right when the makers replace the file there.
$files = @(
    @{ Key = 'model'; What = 'the model, Tiiny''s version in 4 bits'; Name = 'Qwen4-35B-A3B-Q4_0-QAT-Pure-Q4_0.gguf'; Page = 'Tiiny/Qwen4-35B-A3B-Q4_0-QAT-GGUF'
        Commit = 'e2a3d49e52ff80067cd1337dbf54d81dfd1a4b10'
        Size = 42334104704; Sum = '6b9300efe41b27a586610fa35173454040dcc3b89ccc85f7d60ef650b9b068c0' }
    @{ Key = 'draft'; What = 'the draft model, for faster writing'; Name = 'Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf'; Page = 'gufo-org/Qwen4-35B-A3B-DFlash2-GGUF'
        Commit = '66d7eb473e4a26ce6331e7cf78a2551b439e341a'
        Size = 240356608; Sum = 'a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac' }
    @{ Key = 'mmproj'; What = 'the picture encoder'; Name = 'mmproj-Qwen4-35B-A3B-Q4_0-QAT-Q8_0.gguf'; Page = 'Tiiny/Qwen4-35B-A3B-Q4_0-QAT-GGUF'
        Commit = 'e2a3d49e52ff80067cd1337dbf54d81dfd1a4b10'
        Size = 614194240; Sum = 'ab58958861d136906cb2d52871f32c6690c3be6d547b46a39096e05a15b0fa5a' }
)
if ($NoPictures) { $files = @($files | Where-Object { $_.Key -ne 'mmproj' }) }
$settings = Join-Path $here 'tridrake.json'
function Read-Settings {
    $all = [ordered]@{}
    if (Test-Path -LiteralPath $settings) {
        $text = Get-Content -LiteralPath $settings -Raw -Encoding UTF8
        $j = try { $text | ConvertFrom-Json } catch { $null }
        if ($j -isnot [Management.Automation.PSCustomObject]) {
            throw "$settings is not valid JSON, or there are comments in it, which this script cannot keep. Correct it or rename it, then start this script again."
        }
        $j.PSObject.Properties | ForEach-Object { $all[$_.Name] = $_.Value }
    }
    $all
}
function Get-Size([string]$path) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { return [long]0 }
    $s = [IO.File]::OpenRead($path) # Get-Item would say 0 for a link to a file elsewhere
    try { $s.Length } finally { $s.Dispose() }
}
function Test-Sum($f, [string]$path) {
    Write-Host "Checking $($f.Name)$(if ($f.Size -gt 5e9) { ', this takes a minute or two' }) ..."
    (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -eq $f.Sum
}
# A file with its final name may be the user's own: it is never changed.
function Stop-IfWrong([string[]]$wrong) {
    if (-not $wrong) { return }
    $wrong | Write-Host # above the error, because Windows PowerShell prints that twice
    throw 'What is there is not what this script downloads, see above. It was left as it is, and so was tridrake.json. Rename or delete it, or choose another folder with -Folder, then start this script again.'
}
# What cannot be used is kept under a name that is still free.
function Rename-Broken($f) {
    $name = "$($f.Name).broken"
    for ($n = 2; Test-Path -LiteralPath (Join-Path $Folder $name); $n++) { $name = "$($f.Name).broken$n" }
    Rename-Item -LiteralPath $f.Part $name
    $name
}

$null = Read-Settings # so that nobody hears of a mistake in it after the download
$New = New-Item -ItemType Directory -Force $Folder; $Folder = $New.FullName

$todo = 0; $wrong = @()
foreach ($f in $files) {
    $f.Path = Join-Path $Folder $f.Name; $f.Part = "$($f.Path).part"; $f.There = Test-Path -LiteralPath $f.Path
    $f.Have = Get-Size $(if ($f.There) { $f.Path } else { $f.Part })
    $state = if ($f.There -and $f.Have -ne $f.Size) {
        $wrong += "Wrong size: $($f.Path) has $($f.Have) bytes and should have $($f.Size)."
        ', there with a wrong size'
    } elseif ($f.Have -eq $f.Size) { ', already there' } elseif ($f.Have -gt $f.Size) { ', to be downloaded again, its .part file is too long'
    } elseif ($f.Have) { ', {0:N1} GB of it already there' -f ($f.Have / 1e9) } else { '' }
    $todo += if ($f.Have -gt $f.Size) { $f.Size } else { $f.Size - $f.Have } # not [math]::Max(0, ...): Windows PowerShell takes the one for 32 bits
    '{0,6:N1} GB  {1}: {2}{3}' -f ($f.Size / 1e9), $f.What, $f.Name, $state
}
Stop-IfWrong $wrong
$free = (New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($Folder))).AvailableFreeSpace
"To download: {0:N1} GB from $From into $Folder, where {1:N0} GB are free." -f ($todo / 1e9), ($free / 1e9)
if ($todo -and $free -lt $todo + 2e9) { throw 'There is not enough room on this drive. -Folder chooses another one.' }
if (-not $Yes -and (Read-Host 'Go on? (y/n)') -notmatch '^[yY]') { return }

foreach ($f in $files | Where-Object { $_.There }) {
    if (-not (Test-Sum $f $f.Path)) { $wrong += "Wrong checksum (SHA-256): $($f.Path) has the right size, but something else is in it." }
}
Stop-IfWrong $wrong
foreach ($f in $files | Where-Object { -not $_.There }) {
    if ($f.Have -gt $f.Size) { "$($f.Name).part is longer than the whole file. It is now called $(Rename-Broken $f); you can delete it." }
    if ($f.Have -ne $f.Size) {
        & curl.exe --fail --location --continue-at - --retry 5 --retry-delay 5 --output $f.Part "$From/$($f.Page)/resolve/$($f.Commit)/$($f.Name)"
        if ($LASTEXITCODE) { throw "The download stopped (curl $LASTEXITCODE). Start this script again to go on from there." }
    }
    if ((Get-Size $f.Part) -ne $f.Size -or -not (Test-Sum $f $f.Part)) {
        throw "$($f.Name) did not arrive unharmed. It is now called $(Rename-Broken $f); delete it and start this script again."
    }
    Rename-Item -LiteralPath $f.Part $f.Name
}

# the settings file: other settings in it stay
$j = Read-Settings
foreach ($f in $files) { $j[$f.Key] = $f.Path.Replace('\', '/') }
[IO.File]::WriteAllText($settings, ($j | ConvertTo-Json))
"Done. $settings names the files. Start .\tridrake.exe, or '.\tridrake.exe --serve' for the chat page in the browser."

# an offer, which needs an answer of its own: -Yes is meant for the download
$more = Join-Path $here 'graphics-memory.ps1'
if (-not $Yes -and (Test-Path -LiteralPath $more)) { ''; try { & $more } catch { Write-Host $_ } }
