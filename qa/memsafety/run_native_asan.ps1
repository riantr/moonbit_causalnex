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

# A native program that writes to stderr is turned into a terminating error
# record when the preference is 'Stop', and the AddressSanitizer report is
# exactly such a write. The sanitizer output is the evidence this script is
# after, so the preference is relaxed around the native invocations only.
function Invoke-Native {
  param(
    [string]$FilePath,
    [string[]]$Arguments,
    [string]$StdOut,
    [string]$StdErr
  )
  $previous = $ErrorActionPreference
  $ErrorActionPreference = 'Continue'
  try {
    & $FilePath @Arguments 1> $StdOut 2> $StdErr
    return $LASTEXITCODE
  } finally {
    $ErrorActionPreference = $previous
  }
}

$here = $PSScriptRoot
$repo = Split-Path -Parent (Split-Path -Parent $here)
$outDir = Join-Path $here 'out'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

# ------------------------------------------------------------------- lock ---
# Two MoonBit runs against the same _build tree collide: the second one
# relinks the test executables while the first still holds them open, and the
# linker fails with LNK1104. The failure looks like a broken toolchain, so the
# script refuses to start instead of letting it happen.
#
# The lock is a file that holds the process id of the run that owns it. A lock
# whose owner is gone is stale and is taken over.
$lockFile = Join-Path $outDir 'native_asan.lock'

function Get-LockOwner {
  if (-not (Test-Path $lockFile)) { return $null }
  $content = Get-Content $lockFile -Raw -ErrorAction SilentlyContinue
  if ($content -notmatch 'pid=(\d+)') { return $null }
  $ownerPid = [int]$Matches[1]
  if (-not (Get-Process -Id $ownerPid -ErrorAction SilentlyContinue)) { return $null }
  return $ownerPid
}

function Release-BuildLock {
  if (Test-Path $lockFile) {
    Remove-Item $lockFile -Force -ErrorAction SilentlyContinue
  }
}

$ownerPid = Get-LockOwner
if ($null -ne $ownerPid) {
  throw ("another native AddressSanitizer run is already in progress (pid $ownerPid). " +
    "Two MoonBit runs against the same _build tree collide; run this script on its own.")
}
Set-Content -Path $lockFile -Value ("pid=$PID`nstarted=$(Get-Date -Format o)`nscript=$PSCommandPath")

# A moon process that is already building or testing holds the same tree, and
# moon's own _build/.moon-lock does not cover the phase that matters here: the
# lock is released before the test binaries are run, so a second moon run
# relinks the executables while the first one is still executing them. The
# command line of a moon process carries no path, so the check cannot tell
# which repository it belongs to; it refuses for any of them and says which
# process it found.
$moonBusy = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
  Where-Object {
    $_.Name -match '^moon(\.exe)?$' -and
    $_.CommandLine -match '\b(test|build|publish|clean)\b'
  } |
  Select-Object -First 1
if ($null -ne $moonBusy) {
  Release-BuildLock
  throw ("a MoonBit process (pid $($moonBusy.ProcessId)) is already running: " +
    "$($moonBusy.CommandLine). Two MoonBit runs against the same _build tree " +
    "collide; run this script on its own.")
}

try {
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

  # -------------------------------------------------------------- control ---
  # The compiler and the toolchain are invoked directly instead of through
  # `Start-Process -Wait`: in Windows PowerShell 5.1 that switch waits for the
  # whole process tree, and cl.exe leaves a vctip.exe behind that lives for the
  # rest of the session, so the script would never return. The call operator
  # waits for the compiler itself and exposes its exit code in $LASTEXITCODE.
  $controlExe = Join-Path $outDir 'asan_negative_control.exe'
  $controlOut = Join-Path $outDir 'asan_negative_control.out'
  $controlErr = Join-Path $outDir 'asan_negative_control.err'
  # The intermediate object and the program database are placed explicitly,
  # because cl.exe writes them into the current directory otherwise and the
  # script is started from the repository root.
  $controlObj = Join-Path $outDir 'asan_negative_control.obj'
  $controlPdb = Join-Path $outDir 'asan_negative_control.pdb'
  $buildCode = Invoke-Native -FilePath 'cl.exe' -StdOut $controlOut -StdErr $controlErr `
    -Arguments @('/nologo', '/fsanitize=address', '/Zi', '/Od',
      (Join-Path $here 'asan_negative_control.c'), "/Fe:$controlExe",
      "/Fo:$controlObj", "/Fd:$controlPdb")
  if ($buildCode -ne 0 -or -not (Test-Path $controlExe)) {
    Get-Content $controlErr
    throw 'the negative control did not build'
  }
  $null = Invoke-Native -FilePath $controlExe -StdOut "$controlOut.run" -StdErr "$controlErr.run" `
    -Arguments @()
  $controlReport = Get-Content "$controlErr.run" -Raw
  if ($controlReport -notmatch 'heap-buffer-overflow') {
    Get-Content "$controlErr.run"
    throw 'the AddressSanitizer runtime did not report the deliberate overflow'
  }
  Write-Host '== negative control: heap-buffer-overflow reported as expected'

  # ---------------------------------------------------------------- suite ---
  $env:CL = '/fsanitize=address'
  # The MSVC AddressSanitizer gives every thread an 8 MB fake stack ("StackStore")
  # so that it can detect a use of stack memory after the frame returned. The
  # allocation is a commit of the whole 8 MB, so it fails with the error code
  # 1455 (ERROR_COMMITMENT_LIMIT) when the machine is momentarily out of
  # commit charge -- which happened here while another build was running. The
  # check itself is not needed for the heap errors this gate is about, and
  # turning it off removes the allocation and the memory pressure with it.
  $env:ASAN_OPTIONS = 'detect_stack_use_after_return=0'
  $log = Join-Path $outDir 'native_asan_test.log'
  $null = Invoke-Native -FilePath 'moon' -StdOut "$log.clean.out" -StdErr "$log.clean.err" `
    -Arguments @('clean')
  $arguments = @('test', '--target', 'native')
  if ($Package -ne "") {
    $arguments += @('--package', $Package)
  }
  $exitCode = Invoke-Native -FilePath 'moon' -StdOut $log -StdErr "$log.err" -Arguments $arguments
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
} finally {
  Release-BuildLock
}
