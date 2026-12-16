# Prints the per-package table of the native AddressSanitizer run from the
# logs the run left behind, so that the report and the documents quote one set
# of numbers that was really produced by the run.
#
# Usage:
#   powershell -File qa/memsafety/aggregate_native_asan.ps1
#   powershell -File qa/memsafety/aggregate_native_asan.ps1 -OutFile table.md

param(
  [string]$OutFile = ""
)

$here = $PSScriptRoot
$outDir = Join-Path $here 'out'
$repo = Split-Path -Parent (Split-Path -Parent $here)

$moduleName = [regex]::Match((Get-Content (Join-Path $repo 'moon.mod') -Raw),
  'name\s*=\s*"([^"]+)"').Groups[1].Value
if (-not $moduleName) { throw 'the module name could not be read from moon.mod' }

# Every package log, in the order the run executes the packages.
$packageDirs = Get-ChildItem -Path $repo -Directory -Recurse -Depth 1 |
  Where-Object {
    $_.Name -notin @('_build', '.repos', 'qa', 'out', 'src', 'cmd') -or
    $_.Parent.Name -in @('src', 'cmd')
  } |
  Where-Object { Test-Path (Join-Path $_.FullName 'moon.pkg') } |
  Sort-Object FullName

$rows = @()
$totalTests = 0
$totalPassed = 0
$totalReports = 0
foreach ($dir in $packageDirs) {
  $relative = $dir.FullName.Substring($repo.Length + 1).Replace('\', '/')
  $slug = $relative.Replace('/', '_')
  # A package that was run with a filter keeps its filter in the slug, so the
  # two halves of dynotears come back as two rows.  The match is anchored, so
  # that "src/data" does not also take the log of "src/datagen".
  $logs = @(Get-ChildItem -Path $outDir -Filter "native_asan_$slug.log" -ErrorAction SilentlyContinue)
  $logs += @(Get-ChildItem -Path $outDir -Filter "native_asan_$slug.*.log" -ErrorAction SilentlyContinue)
  foreach ($log in $logs) {
    $out = [string](Get-Content $log.FullName -Raw -ErrorAction SilentlyContinue)
    $err = [string](Get-Content ($log.FullName + '.err') -Raw -ErrorAction SilentlyContinue)
    $summary = [regex]::Match($out, 'Total tests:\s*(\d+),\s*passed:\s*(\d+),\s*failed:\s*(\d+)')
    if (-not $summary.Success) { continue }
    $tests = [int]$summary.Groups[1].Value
    $passed = [int]$summary.Groups[2].Value
    $failed = [int]$summary.Groups[3].Value
    $reports = [regex]::Matches($out + $err, 'ERROR: AddressSanitizer').Count
    $totalTests += $tests
    $totalPassed += $passed
    $totalReports += $reports
    $label = $relative
    if ($log.BaseName -ne "native_asan_$slug") {
      $label = "$relative ($($log.BaseName.Substring(("native_asan_$slug").Length + 1)))"
    }
    $rows += [pscustomobject]@{
      Package = $label
      Tests = $tests
      Passed = $passed
      Failed = $failed
      AsanReports = $reports
    }
  }
}

$table = $rows | Format-Table -AutoSize | Out-String
$summary = @"
== the native AddressSanitizer run, package by package

$table

Total tests: $totalTests, passed: $totalPassed, failed: $($totalTests - $totalPassed), AddressSanitizer reports: $totalReports
"@

if ($OutFile -ne "") {
  Set-Content -Path $OutFile -Value $summary -Encoding UTF8
  Write-Host "written to $OutFile"
}
Write-Host $summary
