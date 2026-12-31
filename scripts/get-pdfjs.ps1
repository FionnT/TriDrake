# Gets PDF.js, with which the chat page reads PDF files: one pinned version from npm (9 MB), compared with its checksum. Only what the page needs is unpacked.
# usage: get-pdfjs.ps1 [-To data\pdfjs] [-From <the .tgz file, if it is here already>]
param([string]$To = '', [string]$From = '')
$ErrorActionPreference = 'Stop'
$version = '6.5.438'
$sum = '7461aefcd27c4ef0dd76f9ca5760f09466eb6b3f934432670c12132e7b3d6faa'
if (-not $To) { $To = "$(Split-Path $PSScriptRoot)\data\pdfjs" }
if (Test-Path $To) { throw "$To exists already. Delete it to get PDF.js again" }
$new = "$To.new"
if (Test-Path $new) { Remove-Item -Recurse -Force $new } # left from a run that failed
New-Item -ItemType Directory $new | Out-Null
if (-not $From) {
    $From = "$new\pdfjs.tgz"
    curl.exe -sSfL -o $From "https://registry.npmjs.org/pdfjs-dist/-/pdfjs-dist-$version.tgz"
    if ($LASTEXITCODE) { throw 'PDF.js could not be downloaded' }
}
if ((Get-FileHash $From -Algorithm SHA256).Hash -ne $sum) { throw "$From is not the file it should be" }
& "$env:SystemRoot\System32\tar.exe" -xzf $From -C $new --strip-components 1 package/legacy/build/pdf.min.mjs package/legacy/build/pdf.worker.min.mjs package/cmaps package/LICENSE
if ($LASTEXITCODE) { throw 'PDF.js could not be unpacked' }
if (Test-Path "$new\pdfjs.tgz") { Remove-Item "$new\pdfjs.tgz" }
Move-Item $new $To
"PDF.js $version is in $To"
