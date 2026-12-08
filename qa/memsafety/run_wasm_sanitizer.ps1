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

$buildLog = Join-Path $outDir 'wasm_build.log'
Start-Process moon -ArgumentList 'build', 'memsafety/cmd/main', '--target', 'wasm',
  '--release' -WorkingDirectory $qa -Wait -NoNewWindow `
  -RedirectStandardOutput $buildLog -RedirectStandardError "$buildLog.err"

$artifact = Join-Path $qa '_build\wasm\release\build\riantr\moonbit_causalnex-memsafety\cmd\main\main.wasm'
if (-not (Test-Path $artifact)) {
  Get-Content $buildLog -Tail 20
  throw "the WASM artefact was not produced at $artifact"
}
Write-Host "== artefact: $artifact ($((Get-Item $artifact).Length) bytes)"

$runLog = Join-Path $outDir 'wasm_run.log'
$run = Start-Process moonrun -ArgumentList $artifact -WorkingDirectory $qa -Wait -NoNewWindow -PassThru `
  -RedirectStandardOutput $runLog -RedirectStandardError "$runLog.err"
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
