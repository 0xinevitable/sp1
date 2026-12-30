# Run in an x64 Visual Studio Developer PowerShell from this checkout.
param([switch]$BuildOnly)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
function Run([string]$Name, [string[]]$Arguments) {
    & $Name @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Name failed: $LASTEXITCODE" }
}
Push-Location $root
try {
    foreach ($tool in 'cargo','cl','nvcc','cmake','ninja','go','protoc') {
        Get-Command $tool -ErrorAction Stop | Out-Null
    }
    if (-not $env:SP1_GNARK_FFI_GO_ENVS) { throw 'Set SP1_GNARK_FFI_GO_ENVS to CC=<absolute path to MinGW gcc>' }
    if (-not $env:CUDA_ARCHS) { $env:CUDA_ARCHS = '89' }
    $env:CARGO_TARGET_DIR = Join-Path $root 'target/windows'
    $env:SP1_GPU_MEMORY_PROFILE = 'low'
    $env:SP1_PROVER = 'cuda'
    $env:RUST_LOG = 'info'
    $env:CUDA_VISIBLE_DEVICES = '0'
    if (-not $BuildOnly) { Run 'nvidia-smi' @('-i','0','--query-gpu=name,memory.free,memory.total','--format=csv') }
    Run 'cargo' @('test','--locked','-p','sp1-cuda','--lib','windows_pipe::tests')
    Run 'cargo' @('build','--locked','--release','--bin','sp1-gpu-server')
    $bin = Join-Path $env:CARGO_TARGET_DIR 'release'
    $env:SP1_LOCAL_GPU_SERVER = (Resolve-Path "$bin/sp1-gpu-server.exe").Path
    if (-not (Test-Path "$bin/sp1gnark.dll")) { throw 'Missing sp1gnark.dll' }
    $env:SP1_USE_BUNDLED_FIBONACCI = '1'
    Run 'cargo' @('build','--release','--manifest-path','examples/fibonacci/script/Cargo.toml','--features','sp1-sdk/cuda,sp1-sdk/native-gnark','--bin','groth16_bn254')
    if ($BuildOnly) { return }
    $out = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ("sp1-proof-" + [guid]::NewGuid()))
    Set-Location $out.FullName
    Run "$bin/groth16_bn254.exe" @()
    if ((Get-Item 'fibonacci-groth16.bin').Length -eq 0) { throw 'No proof saved' }
    Write-Output "Verified proof: $out/fibonacci-groth16.bin"
} finally {
    Pop-Location
}
