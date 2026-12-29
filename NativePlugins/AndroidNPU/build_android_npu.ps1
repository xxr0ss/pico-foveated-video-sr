param(
    [string]$NdkRoot = "",
    [int]$ApiLevel = 31,
    [string]$OutSo = ""
)

$ErrorActionPreference = "Stop"

if (-not $NdkRoot) {
    $candidates = @($env:ANDROID_NDK_ROOT, $env:ANDROID_NDK_HOME)
    $unityRoot = "C:\Program Files\Unity\Hub\Editor"
    if (Test-Path $unityRoot) {
        Get-ChildItem $unityRoot -Directory -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending |
            ForEach-Object {
                $candidates += (Join-Path $_.FullName "Editor\Data\PlaybackEngines\AndroidPlayer\NDK")
            }
    }
    foreach ($c in $candidates) {
        if ($c -and (Test-Path (Join-Path $c "toolchains\llvm\prebuilt\windows-x86_64\bin\clang.exe"))) {
            $NdkRoot = $c
            break
        }
    }
}

if (-not $NdkRoot -or -not (Test-Path $NdkRoot)) {
    throw "Android NDK not found. Pass -NdkRoot <path> or set ANDROID_NDK_HOME."
}

$clang = Join-Path $NdkRoot "toolchains\llvm\prebuilt\windows-x86_64\bin\aarch64-linux-android${ApiLevel}-clang.cmd"
if (-not (Test-Path $clang)) {
    throw "NDK clang not found: $clang (try adjusting -ApiLevel)"
}

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = Resolve-Path (Join-Path $scriptDir "..\..")
$src = Join-Path $scriptDir "pico_npu_fast.c"
if (-not $OutSo) {
    $OutSo = Join-Path $repoRoot "Assets\Plugins\Android\libs\arm64-v8a\libPicoNpuFast.so"
}
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $OutSo) | Out-Null

Write-Output "Building libPicoNpuFast.so with NDK: $NdkRoot (API $ApiLevel)..."
& $clang -O3 -fPIC -shared -march=armv8-a+simd -Wall "$src" -lm -o "$OutSo"
if ($LASTEXITCODE -ne 0) {
    throw "NDK clang failed with exit code $LASTEXITCODE"
}
Write-Output ("Built: {0} ({1:N1} KB)" -f $OutSo, ((Get-Item $OutSo).Length / 1KB))
