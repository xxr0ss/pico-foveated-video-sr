param(
    [Parameter(Mandatory=$true)]
    [string]$OrtRoot,
    [string]$CudaRoot = $env:CUDA_PATH,
    [string]$CudnnDir = "",
    [string]$NvvfxLibsDir = "",
    [string]$TrtLibsDir = "",
    [string]$CudaArch = "multi",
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

$archFlags = if ($CudaArch -eq "multi") {
    "-gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 -gencode arch=compute_75,code=compute_75"
} else {
    "-arch=$CudaArch"
}
$cmd = "call `"$VsVarsBat`" && `"$nvcc`" -O3 --shared -std=c++17 $archFlags -Xcompiler `"/MD /EHsc /O2`" -I`"$OrtRoot\include`" `"$src`" -L`"$OrtRoot\lib`" -lonnxruntime -ld3d11 -lcudart_static -o `"$outDll`""
Write-Output "Compiling PicoFoveatedSR_RTX.dll (arch=$CudaArch | $archFlags)..."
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
if ($NvvfxLibsDir -and (Test-Path $NvvfxLibsDir)) {
    $vsrDlls = @(
        "cudart64_12.dll", "nppc64_12.dll", "nppial64_12.dll", "nppicc64_12.dll",
        "nppidei64_12.dll", "nppif64_12.dll", "nppig64_12.dll", "nppim64_12.dll",
        "nppist64_12.dll", "nppitc64_12.dll", "NVCVImage.dll", "nvngxruntime.dll",
        "NVVideoEffects.dll", "nvVFXVideoSuperRes.dll", "nvngx_vsr.dll"
    )
    foreach ($vd in $vsrDlls) {
        $p = Join-Path $NvvfxLibsDir $vd
        if (Test-Path $p) { $dllSources += $p }
    }
}
if ($TrtLibsDir -and (Test-Path $TrtLibsDir)) {
    $trtDlls = @(
        "nvinfer_10.dll", "nvinfer_plugin_10.dll", "nvonnxparser_10.dll",
        "nvinfer_builder_resource_sm120_10.dll"
    )
    foreach ($td in $trtDlls) {
        $p = Join-Path $TrtLibsDir $td
        if (Test-Path $p) { $dllSources += $p }
    }
}

foreach ($d in ($dllSources | Select-Object -Unique)) {
    if ((Split-Path $d -Parent) -ne $outDir) { Copy-Item $d $outDir -Force }
    Copy-Item $d $UnityPluginsDir -Force
}

Write-Output "Staged DLLs in: $UnityPluginsDir"
Get-ChildItem $UnityPluginsDir -Filter "*.dll" | Select-Object Name, @{N='MB';E={[math]::Round($_.Length/1MB,2)}} | Format-Table -AutoSize
