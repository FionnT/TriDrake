# What the package holds and how to open one. Used by scripts/release.ps1, which makes it, and by scripts/test.ps1 -Package, which tests it.
# usage: . package.ps1

# Microsoft's runtime. Most computers have it in Windows' folder too, but Windows does not come with it, so the package brings its own.
$PackageRuntime = 'msvcp140.dll', 'msvcp140_atomic_wait.dll', 'vcruntime140.dll'

# Everything in the package that is a text: at the same places as in the repository, so that the links between them work. Only the licenses stand at the top.
function Copy-PackageTexts([string]$root, [string]$to) {
    Copy-Item "$root\LICENSE", "$root\README.md", "$root\DESIGN.md", "$root\scripts\get-models.ps1", "$root\scripts\graphics-memory.ps1" $to
    New-Item -ItemType Directory "$to\docs", "$to\licenses", "$to\third_party\patches" | Out-Null
    Copy-Item "$root\docs\*.md" "$to\docs"
    Copy-Item "$root\third_party\README.md" "$to\third_party"
    Copy-Item "$root\third_party\patches\*.patch" "$to\third_party\patches"
    Copy-Item "$root\third_party\licenses\*" "$to\licenses"
}

# The list of a package's files with their checksums, in the package itself. An update compares the new version with it and knows which files of the old one
# have to go (src/run/update.h). Call this when everything else is there.
function Write-PackageList([string]$folder) {
    $top = (Get-Item -LiteralPath $folder).FullName.TrimEnd('\') + '\'
    $lines = Get-ChildItem -LiteralPath $folder -Recurse -File | Where-Object { $_.Name -ne 'package-files.txt' } | ForEach-Object {
        "$((Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLower())  $($_.FullName.Substring($top.Length).Replace('\', '/'))"
    } | Sort-Object { $_.Substring(66) }
    [IO.File]::WriteAllText("$top\package-files.txt", (($lines -join "`n") + "`n"), (New-Object Text.UTF8Encoding $false))
}

# throws if the list of an unpacked package is missing or does not fit
function Test-PackageList([string]$folder) {
    if (-not (Test-Path -LiteralPath "$folder\package-files.txt")) { throw 'the package has no list of its files, so it cannot be updated' }
    $listed = @{}
    foreach ($line in [IO.File]::ReadAllLines("$folder\package-files.txt")) { if ($line) { $listed[$line.Substring(66)] = $line.Substring(0, 64) } }
    $top = (Get-Item -LiteralPath $folder).FullName.TrimEnd('\') + '\'
    $there = @(Get-ChildItem -LiteralPath $folder -Recurse -File | Where-Object { $_.Name -ne 'package-files.txt' })
    foreach ($f in $there) {
        $name = $f.FullName.Substring($top.Length).Replace('\', '/')
        if ($listed[$name] -ne (Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash.ToLower()) { throw "the list of the package's files does not fit: $name" }
    }
    if ($listed.Count -ne $there.Count) { throw 'the list of the package names files that are not there' }
}

# the relative links of a Markdown file in this folder that lead to nothing in it
function Get-LostLinks([string]$folder, [string]$file) {
    $top = [IO.Path]::GetFullPath($folder).TrimEnd('\') + '\'
    $path = Join-Path $top $file
    $text = [IO.File]::ReadAllText($path) -replace '(?s)```.*?```', '' # examples are no links
    foreach ($m in [regex]::Matches($text, '\]\(([^)\s]+)\)')) {
        $link = $m.Groups[1].Value
        $name = [uri]::UnescapeDataString(($link -replace '#.*$', ''))
        if (-not $name -or $name -match '^[a-z][a-z0-9+.-]*:') { continue } # a place in the same file, or an address
        $to = [IO.Path]::GetFullPath((Join-Path (Split-Path $path) $name))
        if (-not $to.StartsWith($top, [StringComparison]::OrdinalIgnoreCase) -or -not (Test-Path -LiteralPath $to)) { $link }
    }
}

# Takes the ZIP file or a folder with the unpacked package, and returns the folder in which tridrake.exe stands. A ZIP file is compared with the .sha256 file
# next to it and unpacked into a new folder below $into, which has the file's name and the beginning of its checksum.
function Open-Package([string]$from, [string]$into) {
    $item = Get-Item -LiteralPath $from
    $folder = $item.FullName
    if (-not $item.PSIsContainer) {
        $sum = (Get-FileHash -LiteralPath $folder -Algorithm SHA256).Hash.ToLower()
        Write-Host "package: $folder"
        Write-Host "SHA-256: $sum"
        if (Test-Path -LiteralPath "$folder.sha256") {
            $wanted = ((Get-Content -LiteralPath "$folder.sha256" -Raw).Trim() -split '\s+')[0]
            if ($wanted -ne $sum) { throw "$folder is not the file that $($item.Name).sha256 describes: that one has $wanted" }
        } else { Write-Host "note: there is no $($item.Name).sha256 next to it to compare this with" }
        $base = "$into\package-$($item.BaseName)-$($sum.Substring(0, 8))"
        $folder = $base
        for ($k = 2; Test-Path -LiteralPath $folder; ++$k) { $folder = "$base-$k" }
        $null = New-Item -ItemType Directory $folder
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        [IO.Compression.ZipFile]::ExtractToDirectory($item.FullName, $folder)
    }
    $exe = @(Get-ChildItem -LiteralPath $folder -Recurse -Depth 1 -File | Where-Object { $_.Name -eq 'tridrake.exe' })
    if ($exe.Count -ne 1) { throw "$folder should hold one tridrake.exe, but holds $($exe.Count)" }
    $folder = $exe[0].DirectoryName
    if (Test-Path -LiteralPath "$folder\tridrake.json") { throw "$folder has a tridrake.json, whose options would change the tests. Take it out, or name the ZIP file" }
    $folder
}

# What is wrong with the files that a TriDrake from this folder has loaded, in words; nothing if all is well. needed: DLLs that must be among them
function Get-WrongFiles([string]$folder, [string[]]$loaded, [string[]]$needed = @()) {
    $folder = $folder.TrimEnd('\')
    $needed = @('tridrake.exe') + $needed
    $ours = @(Get-ChildItem -LiteralPath $folder -File | ForEach-Object { $_.Name }) + $PackageRuntime + $needed
    foreach ($same in $loaded | Sort-Object -Unique | Group-Object { [IO.Path]::GetFileName($_) }) {
        if ($same.Name -notin $ours -and $same.Name -notmatch '^(ggml.*|llama)\.dll$') { continue }
        $elsewhere = @($same.Group | Where-Object { [IO.Path]::GetDirectoryName($_) -ne $folder })
        if (-not $elsewhere) { continue }
        # a driver may load Windows' copy of the runtime for itself, next to ours
        if ($same.Name -in $PackageRuntime -and $elsewhere.Count -lt $same.Count) { continue }
        "$($same.Name) was not loaded from the package but from $($elsewhere -join ' and ')"
    }
    $names = @($loaded | ForEach-Object { [IO.Path]::GetFileName($_) })
    foreach ($n in $needed) { if ($n -notin $names) { "$n was not loaded" } }
}
