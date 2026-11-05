# Runs gufo with the XDNA2 NPU prefill path on Windows.
#
# The NPU must be in "turbo" power mode while gufo runs. Measured on this
# Strix Halo host (XRT 32.0.20102.3931, NPU driver 32.0.20102.3930): in
# Default mode about 40% of cold starts with two concurrent long prompts lose
# the GPU ("unspecified launch failure", device_lost), in Performance mode the
# first start failed, in Turbo mode 10 of 10 starts passed. This script is the
# Windows counterpart of tools/npu/fabric-clock.sh: it sets the mode, runs gufo
# and puts the previous mode back when gufo exits (the mode also resets when the
# NPU driver reloads).
#
# Usage:
#   powershell -File tools\windows\run-gufo-npu.ps1 -Exe build\npu\gufo.exe -GufoArgs "serve --port 8080 llm --model <gguf> ..."
#
# Chunk size: 16384 (two-bank) unless GUFO_PREFILL_CHUNK is already set.
param(
  [Parameter(Mandatory = $true)][string]$Exe,
  [string]$XrtSmi = "$env:SystemRoot\System32\AMD\xrt-smi.exe",
  [string]$PowerMode = "turbo",
  # The gufo command line as ONE string, passed through verbatim.
  [Parameter(Mandatory = $true)][string]$GufoArgs
)
$ErrorActionPreference = "Stop"
if (-not (Test-Path $XrtSmi)) { throw "xrt-smi not found at $XrtSmi (NPU driver not installed?)" }
if (-not (Test-Path $Exe)) { throw "gufo executable not found: $Exe" }

function Get-NpuPowerMode {
  $line = & $XrtSmi examine --report platform 2>&1 | Select-String 'Power Mode'
  if ($null -eq $line) { return $null }
  return ($line.Line -split ':', 2)[1].Trim().ToLowerInvariant()
}

$previous = Get-NpuPowerMode
if ($null -eq $previous) { throw "could not read the NPU power mode from xrt-smi" }
& $XrtSmi configure --pmode $PowerMode | Out-Null
$now = Get-NpuPowerMode
if ($now -ne $PowerMode) { throw "NPU power mode is '$now', expected '$PowerMode'; not starting" }
Write-Host "[run-gufo-npu] NPU power mode: $previous -> $now"

$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not $env:GUFO_NPU_DIR) { $env:GUFO_NPU_DIR = Join-Path $repo "tools\npu" }
if (-not $env:GUFO_TWO_BANK) { $env:GUFO_TWO_BANK = "1" }
if (-not $env:GUFO_PREFILL_CHUNK) { $env:GUFO_PREFILL_CHUNK = "16384" }
$env:PATH = "C:\TheRock\build\bin;" + $env:PATH

$code = 1
try {
  $proc = Start-Process -FilePath $Exe -ArgumentList $GufoArgs -NoNewWindow -Wait -PassThru
  $code = $proc.ExitCode
}
finally {
  & $XrtSmi configure --pmode $previous | Out-Null
  Write-Host "[run-gufo-npu] NPU power mode restored to $(Get-NpuPowerMode)"
}
exit $code
