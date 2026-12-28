param(
    [Parameter(Mandatory=$true)]
    [string]$OrtRoot,
    [string]$CudaRoot = $env:CUDA_PATH,
    [string]$CudnnDir = "",
    [string]$CudaArch = "sm_89",
    [string]$VsVarsBat = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
    [string]$UnityPluginsDir = ""
)

$ErrorActionPreference = "Stop"

if (-not $CudaRoot -or -not (Test-Path $CudaRoot)) {
    throw "CUDA toolkit not found. Set CUDA_PATH or pass -CudaRoot."
}
if (-not (Test-Path $OrtRoot)) {
    throw "ONNX Runtime GPU SDK directory not found: $OrtRoot"
}
if (-not (Test-Path $VsVarsBat)) {
    throw "Visual Studio vcvars64.bat not found: $VsVarsBat (pass -VsVarsBat)"
}

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = Resolve-Path (Join-Path $scriptDir "..\..")
if (-not $UnityPluginsDir) {
    $UnityPluginsDir = Join-Path $repoRoot "Assets\FoveatedVideoSR\Plugins\x86_64"
}

$nvcc = Join-Path $CudaRoot "bin\nvcc.exe"
$src = Join-Path $scriptDir "PicoFoveatedSR_RTX.cu"
$outDir = Join-Path $scriptDir "build"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$outDll = Join-Path $outDir "PicoFoveatedSR_RTX.dll"

$cmd = "call `"$VsVarsBat`" && `"$nvcc`" -O3 --shared -std=c++17 -arch=$CudaArch -Xcompiler `"/MD /EHsc /O2`" -I`"$OrtRoot\include`" `"$src`" -L`"$OrtRoot\lib`" -lonnxruntime -ld3d11 -lcudart_static -o `"$outDll`""
Write-Output "Compiling PicoFoveatedSR_RTX.dll (arch=$CudaArch)..."
cmd.exe /c $cmd
if ($LASTEXITCODE -ne 0) { throw "nvcc build failed with exit code $LASTEXITCODE" }

Write-Output ("Built DLL: " + $outDll + " (" + [math]::Round((Get-Item $outDll).Length / 1KB, 1) + " KB)")

New-Item -ItemType Directory -Force -Path $UnityPluginsDir | Out-Null

$dllSources = @($outDll)
$dllSources += (Get-ChildItem "$OrtRoot\lib" -Filter "onnxruntime*.dll" | ForEach-Object { $_.FullName })
$dllSources += (Get-ChildItem "$CudaRoot\bin" -Recurse -Filter "cublas*.dll" | ForEach-Object { $_.FullName })
$dllSources += (Get-ChildItem "$CudaRoot\bin" -Recurse -Filter "cudart64_*.dll" | ForEach-Object { $_.FullName })
$dllSources += (Get-ChildItem "$CudaRoot\bin" -Recurse -Filter "cufft64_*.dll" | ForEach-Object { $_.FullName })
$dllSources += (Get-ChildItem "$CudaRoot\bin" -Recurse -Filter "nvrtc*.dll" | ForEach-Object { $_.FullName })
if ($CudnnDir -and (Test-Path $CudnnDir)) {
    $dllSources += (Get-ChildItem $CudnnDir -Recurse -Filter "cudnn*.dll" | ForEach-Object { $_.FullName })
}

foreach ($d in ($dllSources | Select-Object -Unique)) {
    if ((Split-Path $d -Parent) -ne $outDir) { Copy-Item $d $outDir -Force }
    Copy-Item $d $UnityPluginsDir -Force
}

Write-Output "Staged DLLs in: $UnityPluginsDir"
Get-ChildItem $UnityPluginsDir -Filter "*.dll" | Select-Object Name, @{N='MB';E={[math]::Round($_.Length/1MB,2)}} | Format-Table -AutoSize
