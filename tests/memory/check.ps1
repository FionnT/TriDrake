# scripts/graphics-memory.ps1 without the registry and without administrator rights: does it ask, leave other people's values alone, and take its own back? A few
# seconds. Instead of reg.exe it starts a stand-in that keeps the values in files and writes down what it was asked.
param([string]$Script = (Join-Path $PSScriptRoot '..\..\scripts\graphics-memory.ps1'))
$ErrorActionPreference = 'Stop'
$dir = Join-Path $env:TEMP "tridrake memory $PID" # with spaces, like many users' folders
$null = New-Item -ItemType Directory $dir # not one that exists: it is deleted at the end
$shell = (Get-Process -Id $PID).Path
$failed = 0
function Check([string]$what, [bool]$good) { if (-not $good) { $script:failed++; $script:said | Out-Host }; "$(if ($good) { 'ok    ' } else { 'FAILED' }) $what" }
$low = 'SystemPartitionCommitLimitPercentage'; $high = "${low}Max"
# %=ExitCode% is the exit code in hexadecimal digits, as reg.exe shows numbers
[IO.File]::WriteAllText("$dir\reg.cmd", (@'
@echo off
echo %*>>"%~dp0calls.txt"
if "%1"=="query" goto query
if exist "%~dp0no.txt" exit /b 1
if "%1"=="add" >"%~dp0%4.txt" echo %8
if "%1"=="delete" del "%~dp0%4.txt"
exit /b 0
:query
if not exist "%~dp0%4.txt" exit /b 1
set /p number=<"%~dp0%4.txt"
cmd /c exit %number%
echo     %4    REG_DWORD    0x%=ExitCode%
exit /b 0
'@ -replace "`r?`n", "`r`n"))
# there: the two values before, as far as they are set. answer: what the user types
function Invoke-Script([string[]]$there = @(), [string]$answer = '', [string]$more = '', [double]$memory = 48) {
    Remove-Item "$dir\*.txt" -Exclude 'no.txt'
    for ($i = 0; $i -lt $there.Count; $i++) { if ($there[$i]) { [IO.File]::WriteAllText("$dir\$(($low, $high)[$i]).txt", "$($there[$i])`r`n") } }
    $script:said = cmd /c "echo $answer| `"$shell`" -NoProfile -ExecutionPolicy Bypass -File `"$Script`" -Reg `"$dir\reg.cmd`" -Memory $memory $more 2>&1" | Out-String
    $script:code = $LASTEXITCODE
    $script:changes = @(Get-Content "$dir\calls.txt" | Where-Object { $_ -notmatch '^query' })
    $script:after = @($low, $high | ForEach-Object { if (Test-Path "$dir\$_.txt") { [int](Get-Content "$dir\$_.txt") } else { 0 } }) -join ' '
}
try {
    $Script = (Resolve-Path -LiteralPath $Script).ProviderPath
    Invoke-Script @() 'y'
    Check 'yes sets both values to 80' ($code -eq 0 -and $after -eq '80 80' -and $changes.Count -eq 2 -and $said -match 'Restart Windows')
    Check 'and nothing else' (@($changes | Where-Object { $_ -notmatch "^add HKLM\\SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers\\MemoryManager /v $low(Max)? /t REG_DWORD /d 80 /f$" }).Count -eq 0)
    Check 'with 48 GiB it speaks of 32 and 38.4' ($said -match '32[.,]0 of the 48[.,]0 GiB' -and $said -match 'to 38[.,]4 GiB')
    Check 'before it asks, it speaks of the warning, the rights, the restart and the way back' ($said -match 'unstable' -and $said -match 'administrator' -and $said -match 'restart' -and $said -match '-Undo')
    Check 'and says that memory is counted twice, and that nothing is reserved' ($said -match 'share twice' -and $said -match 'reserves nothing')
    foreach ($answer in 'n', '.', 'no', 'x') {
        Invoke-Script @() $answer
        Check "'$answer' changes nothing" ($code -eq 0 -and $after -eq '0 0' -and -not $changes -and $said -match 'Nothing was changed')
    }
    Invoke-Script @() 'y' '' 32
    Check 'with 32 GiB it speaks of 16 and 25.6' ($said -match '16[.,]0 of the 32[.,]0 GiB' -and $said -match 'to 25[.,]6 GiB')
    Invoke-Script @() 'y' '' 96
    Check 'with 96 GiB there is nothing to gain, and it does not ask' ($after -eq '0 0' -and -not $changes -and $said -match 'nothing to gain')
    Invoke-Script @(80, 80) 'y'
    Check 'a second time it says that it is done already' (-not $changes -and $said -match 'set already')
    foreach ($other in @(57, 0), @(0, 90), @(70, 80)) {
        Invoke-Script $other 'y'
        Check "values of somebody else stay: $other" ($after -eq "$other" -and -not $changes -and $said -match 'Somebody has set')
        Invoke-Script $other 'y' '-Undo'
        Check '  also with -Undo' ($after -eq "$other" -and -not $changes -and $said -match 'Somebody has set')
    }
    Invoke-Script @(80, 80) 'y' '-Undo'
    Check '-Undo deletes both' ($code -eq 0 -and $after -eq '0 0' -and $changes.Count -eq 2 -and $said -match '32[.,]0 GiB again')
    Invoke-Script @() 'y' '-Undo'
    Check '-Undo without values does nothing' ($code -eq 0 -and -not $changes -and $said -match 'nothing to undo')
    [IO.File]::WriteAllText("$dir\no.txt", '')
    Invoke-Script @() 'y'
    Check 'if the change fails, it says so' ($code -eq 1 -and $after -eq '0 0' -and $said -match 'did not accept')
    Invoke-Script @(80, 80) 'y' '-Undo'
    Check 'and if going back fails, too' ($code -eq 1 -and $after -eq '80 80' -and $said -match 'could not be deleted')
} finally { Remove-Item -Recurse -Force -LiteralPath $dir -ErrorAction SilentlyContinue }
"$failed failed"
exit [int]($failed -gt 0)
