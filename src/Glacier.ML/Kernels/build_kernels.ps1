param(
    [string]$RocmHost = $env:GLACIER_ROCM_HOST
)
$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$cuSrc = Join-Path $scriptDir "glacier_ml_kernels.cu"
$ptxOut = Join-Path $scriptDir "glacier_ml_kernels.ptx"
$hsacoOut = Join-Path $scriptDir "glacier_ml_kernels.hsaco"

$nvccCandidates = @(
    "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\nvcc.exe",
    "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\nvcc.exe",
    "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\nvcc.exe",
    "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe",
    "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin\nvcc.exe"
)
$nvcc = $nvccCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $nvcc) { $nvcc = "nvcc" }

$cl = Get-ChildItem "C:\Program Files\Microsoft Visual Studio" -Recurse -Filter "cl.exe" -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -match 'Hostx64\\x64\\cl\.exe$' } |
    Sort-Object FullName |
    Select-Object -First 1 -ExpandProperty FullName

$nvccArgs = @("-ptx", "-O3", "--gpu-architecture=compute_75", "-allow-unsupported-compiler")
if ($cl) {
    $clDir = Split-Path -Parent $cl
    $nvccArgs += @("-ccbin", $clDir)
}
$nvccArgs += @("-o", $ptxOut, $cuSrc)

Write-Host "Compiling PTX via $nvcc (cl=$cl)..."
& $nvcc @nvccArgs
if ($LASTEXITCODE -ne 0) { throw "nvcc PTX compile failed with exit $LASTEXITCODE" }

if ([string]::IsNullOrWhiteSpace($RocmHost)) {
    throw "Set -RocmHost or `$env:GLACIER_ROCM_HOST (e.g. 'user@rocm-host') to compile AMD COv5 HSACO kernels."
}
Write-Host "Compiling COv5 HSACO via $RocmHost hipcc..."
$remoteDir = "/tmp/glacier_ml_kernels_build"
ssh -o BatchMode=yes $RocmHost "mkdir -p $remoteDir"
scp -q "$scriptDir\hip_compat.cuh" "$cuSrc" "${RocmHost}:$remoteDir/"
ssh -o BatchMode=yes $RocmHost "/usr/bin/hipcc --genco -O3 -mcode-object-version=5 -D__HIP_PLATFORM_AMD__ -x hip --offload-arch=gfx1035 --offload-arch=gfx1100 --offload-arch=gfx1150 --offload-arch=gfx1200 --offload-arch=gfx1201 --offload-arch=gfx90a --offload-arch=gfx942 --offload-arch=gfx950 $remoteDir/glacier_ml_kernels.cu -o $remoteDir/glacier_ml_kernels.hsaco"
if ($LASTEXITCODE -ne 0) { throw "hipcc HSACO compile failed with exit $LASTEXITCODE" }

scp -q "${RocmHost}:$remoteDir/glacier_ml_kernels.hsaco" $hsacoOut
ssh -o BatchMode=yes $RocmHost "rm -rf $remoteDir"

Get-Item $ptxOut, $hsacoOut | Select-Object Name, Length
