# The native AddressSanitizer run of the whole test suite.
#
# The MoonBit native backend generates C and hands it to the C compiler, so
# the CL environment variable is the entry point for the instrumentation: it is
# read by cl.exe for the compile step and for the link step.  The runtime
# itself is the dynamic ASan runtime of the Visual Studio build tools, so its
# directory has to be on PATH when the test binaries run.
#
# The run has two halves:
#
#   1. a negative control, a C program that writes one byte past the end of a
#      heap block.  A working AddressSanitizer has to report it, so a clean
#      run of the test suite means something.
#   2. the test suite itself, built with the instrumentation.  Every report
#      that AddressSanitizer prints is a failure of this gate.
#
# Usage:
#   powershell -File qa/memsafety/run_native_asan.ps1
#   powershell -File qa/memsafety/run_native_asan.ps1 -Package src/util

param(
  [string]$Package = ""
)

$ErrorActionPreference = 'Stop'

$here = $PSScriptRoot
$repo = Split-Path -Parent (Split-Path -Parent $here)
$outDir = Join-Path $here 'out'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

# The Visual Studio build tools and the Windows SDK, discovered on the machine.
$vsRoot = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC'
$sdkRoot = 'C:\Program Files (x86)\Windows Kits\10'
if (-not (Test-Path $vsRoot)) {
  throw "the Visual Studio C++ tools were not found under $vsRoot"
}
$msvcVersion = (Get-ChildItem $vsRoot -Directory | Sort-Object Name | Select-Object -Last 1).Name
$msvcBin = Join-Path $vsRoot "$msvcVersion\bin\Hostx64\x64"
$sdkVersion = (Get-ChildItem (Join-Path $sdkRoot 'Include') -Directory |
    Where-Object { Test-Path (Join-Path $sdkRoot "Lib\$($_.Name)\ucrt\x64") } |
    Sort-Object Name | Select-Object -Last 1).Name
if (-not $sdkVersion) {
  throw "no Windows SDK with both the headers and the libraries was found"
}

$env:PATH = "$msvcBin;$env:PATH"
$env:INCLUDE = (Join-Path $vsRoot "$msvcVersion\include") + ';' +
  (Join-Path $sdkRoot "Include\$sdkVersion\ucrt") + ';' +
  (Join-Path $sdkRoot "Include\$sdkVersion\shared") + ';' +
  (Join-Path $sdkRoot "Include\$sdkVersion\um")
$env:LIB = (Join-Path $vsRoot "$msvcVersion\lib\x64") + ';' +
  (Join-Path $sdkRoot "Lib\$sdkVersion\ucrt\x64") + ';' +
  (Join-Path $sdkRoot "Lib\$sdkVersion\um\x64")

Write-Host "== AddressSanitizer runtime: $msvcBin"

# ---------------------------------------------------------------- control ---
$controlExe = Join-Path $outDir 'asan_negative_control.exe'
$controlOut = Join-Path $outDir 'asan_negative_control.out'
$controlErr = Join-Path $outDir 'asan_negative_control.err'
Start-Process cl.exe -ArgumentList '/nologo', '/fsanitize=address', '/Zi', '/Od',
  (Join-Path $here 'asan_negative_control.c'), "/Fe:$controlExe" `
  -WorkingDirectory $outDir -Wait -NoNewWindow `
  -RedirectStandardOutput $controlOut -RedirectStandardError $controlErr
if (-not (Test-Path $controlExe)) {
  Get-Content $controlErr
  throw 'the negative control did not build'
}
$controlExe | Out-Null
Start-Process $controlExe -WorkingDirectory $outDir -Wait -NoNewWindow `
  -RedirectStandardOutput "$controlOut.run" -RedirectStandardError "$controlErr.run"
$controlReport = Get-Content "$controlErr.run" -Raw
if ($controlReport -notmatch 'heap-buffer-overflow') {
  Get-Content "$controlErr.run"
  throw 'the AddressSanitizer runtime did not report the deliberate overflow'
}
Write-Host '== negative control: heap-buffer-overflow reported as expected'

# ------------------------------------------------------------------ suite ---
$env:CL = '/fsanitize=address'
$log = Join-Path $outDir 'native_asan_test.log'
$arguments = @('clean')
Start-Process moon -ArgumentList $arguments -WorkingDirectory $repo -Wait -NoNewWindow `
  -RedirectStandardOutput "$log.clean.out" -RedirectStandardError "$log.clean.err"
$arguments = @('test', '--target', 'native')
if ($Package -ne "") {
  $arguments += @('--package', $Package)
}
$testRun = Start-Process moon -ArgumentList $arguments -WorkingDirectory $repo -Wait -NoNewWindow -PassThru `
  -RedirectStandardOutput $log -RedirectStandardError "$log.err"

$exitCode = $testRun.ExitCode
$output = (Get-Content $log -Raw) + (Get-Content "$log.err" -Raw)
$reports = [regex]::Matches($output, 'ERROR: AddressSanitizer').Count
Write-Host "== test log: $log"
Write-Host "== AddressSanitizer reports in the run: $reports"
if ($reports -ne 0) {
  $output -split "`n" | Select-String -Pattern 'ERROR: AddressSanitizer' -Context 0,12
  throw 'the test suite made AddressSanitizer report an error'
}
if ($exitCode -ne 0) {
  Get-Content $log -Tail 40
  throw "the test suite failed with the exit code $exitCode"
}
Get-Content $log | Select-String -Pattern 'Total:|passed|failed' | Select-Object -Last 5
Write-Host '== the native AddressSanitizer run is clean'
