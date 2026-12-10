# Build and run the sanitizer WASM artefact.
#
# The artefact is the memory safety harness of the repository: it links the
# MoonBit AddressSanitizer runtime and the library packages of the port, runs
# the shipped algorithms under the sanitizer and checks three negative
# controls.  The build happens in the `qa` workspace, so the published module
# keeps no dependency on the sanitizer.
#
# Usage:
#   powershell -File qa/memsafety/run_wasm_sanitizer.ps1

$ErrorActionPreference = 'Stop'

$here = $PSScriptRoot
$repo = Split-Path -Parent (Split-Path -Parent $here)
$qa = Join-Path $repo 'qa'
$outDir = Join-Path $here 'out'
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

# ------------------------------------------------------------------- lock ---
# Two MoonBit runs against the same build tree collide: the second one
# relinks the build artefacts while the first still holds them open, and the
# linker fails with LNK1104. The failure looks like a broken toolchain, so the
# script refuses to start instead of letting it happen.
#
# The lock is a file that holds the process id of the run that owns it. A lock
# whose owner is gone is stale and is taken over.
$lockFile = Join-Path $outDir 'wasm_sanitizer.lock'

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
  throw ("another sanitizer WASM run is already in progress (pid $ownerPid). " +
    "Two MoonBit runs against the same build tree collide; run this script on its own.")
}
Set-Content -Path $lockFile -Value ("pid=$PID`nstarted=$(Get-Date -Format o)`nscript=$PSCommandPath")

# A moon process that is already building or testing holds the same tree. The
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
    "$($moonBusy.CommandLine). Two MoonBit runs against the same build tree " +
    "collide; run this script on its own.")
}

try {
  # `Start-Process -Wait` would wait for the whole process tree in Windows
  # PowerShell 5.1, and a compiler that leaves a helper behind would keep the
  # script waiting forever. Waiting on the process object itself waits for
  # that process only.
  $buildLog = Join-Path $outDir 'wasm_build.log'
  $build = Start-Process moon -ArgumentList 'build', 'memsafety/cmd/main', '--target', 'wasm',
    '--release' -WorkingDirectory $qa -NoNewWindow -PassThru `
    -RedirectStandardOutput $buildLog -RedirectStandardError "$buildLog.err"
  $build.WaitForExit()
  if ($build.ExitCode -ne 0) {
    Get-Content "$buildLog.err" -Tail 20
    throw "the WASM build failed with the exit code $($build.ExitCode)"
  }

  $artifact = Join-Path $qa '_build\wasm\release\build\riantr\moonbit_causalnex-memsafety\cmd\main\main.wasm'
  if (-not (Test-Path $artifact)) {
    Get-Content $buildLog -Tail 20
    throw "the WASM artefact was not produced at $artifact"
  }
  Write-Host "== artefact: $artifact ($((Get-Item $artifact).Length) bytes)"

  $runLog = Join-Path $outDir 'wasm_run.log'
  $run = Start-Process moonrun -ArgumentList $artifact -WorkingDirectory $qa -NoNewWindow -PassThru `
    -RedirectStandardOutput $runLog -RedirectStandardError "$runLog.err"
  $run.WaitForExit()
  $exitCode = $run.ExitCode
  Get-Content $runLog
  if ($exitCode -ne 0) {
    Get-Content "$runLog.err" -Tail 40
    throw "the sanitizer WASM artefact failed with the exit code $exitCode"
  }
  $summary = Get-Content $runLog | Select-String -Pattern '^SUMMARY'
  if (-not $summary -or $summary -notmatch 'clean') {
    throw 'the sanitizer WASM artefact did not report a clean run'
  }
  Write-Host '== the sanitizer WASM artefact is clean'
} finally {
  Release-BuildLock
}
