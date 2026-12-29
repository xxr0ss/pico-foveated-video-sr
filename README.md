# PicoFoveatedVideoSR — Eye-Tracked Foveated VR Video Super-Resolution

Real-time **eye-tracked foveated video super-resolution** for **VR180 / 360° panoramic videos**, built with **Unity 6 (URP) + OpenXR (`XR_EXT_eye_gaze_interaction`)**.

Instead of wasting compute upscaling an entire 8K panorama, this project reads real-time eye gaze, extracts only the high-acuity foveal patch (~22°–26° FOV), runs quantized NPU or TensorRT FP16 neural super-resolution on that compact local region, and composites it seamlessly back onto the panorama sphere with radial feathering and 3-slot frame-locked synchronization.

---

## Dual Execution Backends

### 1. Standalone Android NPU Backend (`Assets/Plugins/Android/PicoNpuSrBridge.java` + `NativePlugins/AndroidNPU/pico_npu_fast.c`)
On-headset execution targeting **PICO Space Pro / Qualcomm Hexagon HTP v81 NPU** via LiteRT + QNN delegate:
- **Zero-GC ARM64 NEON bridge (`libPicoNpuFast.so`)** with DirectByteBuffer I/O and **Zero-Halo per-channel color mean-lock**.
- **`4x-ClearRealityV1` Split-Concat W8A8 (`467 KB` INT8×INT8)** designed to fit inside Hexagon VTCM SRAM, alongside **FP16 (`1.64 MB`)** high-precision variants (`144` / `160` / `192` input presets).
- **Structure-Tensor Coherence-Gated Anisotropic Optical Deconvolution** + **FP16 De-Band** to tighten eyelashes/hair without film grain or color banding.
- **3-Slot Frame-Sync Panorama Ring Buffer** + fixation-anchored gaze deadzone + neighborhood-clamped temporal stabilization.
- **Lean Android Lite build support**: setting environment variable `PICO_ANDROID_LITE_BUILD=1` during Gradle export prunes unused models from the generated Gradle copy only (`Assets/StreamingAssets/` remains untouched) and automatically switches the HUD into Lite mode (`ClearRealityV1` W8A8 + FP16).

### 2. PCVR NVIDIA RTX Backend (`NativePlugins/RTX/PicoFoveatedSR_RTX.cu`)
Zero-copy **D3D11 ↔ CUDA 13 ↔ TensorRT 10.16 FP16** native plugin (multi-architecture CUDA fatbin `sm_75 / sm_86 / sm_89 / sm_120 + compute_75 PTX`):
- **`RealPLKSR 2x (192→384)` + AMD FSR1 EASU 2× + Structure-Tensor Optical Deconvolution (`→768`)**: clean, natural skin and eyelashes with zero oil-painting brushstrokes.
- **`4x-ClearRealityV1` TensorRT FP16 (`256→1024`)**: synchronous 0-latency path (~3 ms stereo on RTX 50-series).
- **Optional 10-bit NVIDIA RTX VSR hybrid cascade** (`TRT 2× → RGB10A2 RTX VSR 2×`) and other experimental RealPLKSR / Nomos / PiSA-SR presets.
- **Integer-source-texel-locked equirectangular cropping** (`±0.65°` deadzone) to prevent paused-frame warping/jitter when moving eyes.
- **0 ms TensorRT engine reuse** when toggling Stage-2 options sharing the same ONNX engine.

### 3. Pure-GPU Fallback Shaders & Luminous Spatial Glass UI
- `FoveatedReproject.shader`: Equirectangular integer-texel crop + 16-tap Catmull-Rom bicubic tangent-plane fallback (Mono 360°, VR180 Stereo SBS, 360° Stereo Over-Under).
- `FoveatedSuperRes.shader`: Pre-Deblock, AMD FSR1 EASU 2×, Neural-Luma 4×, Structure-Tensor Optical Deconvolution, FP16 De-Band, and Variance-Clipped Temporal Stabilization.
- `FoveatedPanoramaComposite.shader`: Single-Pass Instanced Stereo composite with radial feathering, optional debug gaze ring (**off by default**), and A/B split-screen comparison.
- `VideoFileBrowserUI.cs` & `FoveatedHUDController.cs`: Luminous Frosted Glass scrollable VR file browser (ray drag inertia, scrollbar, thumbstick, zero-blocking drive listing), real-XR-pose startup placement (never hovers above seated eye height), compact BestFit telemetry pill.

---

## Project Structure

```text
Assets/
  FoveatedVideoSR/
    Scripts/              # Pipeline, EyeGazeProvider, RtxNativeSRRunner, QualcommNpuSrRunner, Spatial HUD, VR File Browser
    Scripts/Editor/       # PCVR build tool & Android Gradle/Lite asset-pruning processor
    Shaders/              # Reproject, SuperRes, PanoramaComposite, ArtCNN compute shaders
    Resources/Shaders/    # SpatialGlassUI analytical SDF shader
  Plugins/Android/        # PicoNpuSrBridge.java (LiteRT + QNN Hexagon HTP delegate)
NativePlugins/
  RTX/                    # PicoFoveatedSR_RTX.cu + multi-arch build_rtx_plugin.ps1
  AndroidNPU/             # pico_npu_fast.c (ARM64 NEON zero-GC color-lock & buffer conversion)
Packages/                 # Unity 6 UPM dependencies (URP, OpenXR, Input System, Inference Engine)
ProjectSettings/          # Unity 6 project & OpenXR configuration
```

---

## Models & Third-Party Runtimes

**No model weights or proprietary runtime binaries are bundled in this Git repository.**

All super-resolution models referenced by this project are **upstream open-source pre-trained weights** (not trained from scratch here), locally converted/quantized to deployment formats:
- **`4x-ClearRealityV1`** (by Kim2091, OpenModelDB) → converted locally to FP16 `.onnx` and quantized Split-Concat `W8A8` `.tflite` (`467 KB`) / `FP16` `.tflite` (`1.64 MB`) for Hexagon HTP v81.
- **`2xPublic_realplksr_dysample_layernorm_real_nn`**, **`2xNomosUni_span_multijpg_ldl`**, **`4xNomos2_realplksr`**, **`4xBHI_realplksr`**, etc. (OpenModelDB / community authors such as Phhofm) → exported locally to FP16 dynamic-batch `.onnx` for TensorRT 10.
- **`PiSA-SR` / `TAESD`** (optional PCVR diffusion experiment) and **`Real-ESRGAN`** (upstream public weights).

---

## Quick Start

### Standalone Android (PICO Space Pro / OpenXR)
1. Build `libPicoNpuFast.so` (`arm64-v8a`) from `NativePlugins/AndroidNPU/pico_npu_fast.c` using Android NDK and place it in `Assets/Plugins/Android/libs/arm64-v8a/`.
2. Place your converted `.tflite` models in `Assets/StreamingAssets/NpuModels/` (e.g., `clearreality_4x_192_w8a8_split.tflite`, `clearreality_4x_160_w8a8_split.tflite`, `clearreality_4x_144_w8a8_split.tflite`, and matching `clearreality_4x_*_f32io.tflite`).
3. Build Android ARM64 APK in Unity `6000.3+` using the `Android` Build Profile.
   - To build a lean shareable APK containing only `ClearRealityV1`, set `PICO_ANDROID_LITE_BUILD=1` before running the Unity Android build (see `PicoAndroidPermissionsProcessor.cs`).

### PCVR (Windows + NVIDIA RTX 20/30/40/50 + OpenXR)
1. **Build the native plugin** (requires CUDA 13 Toolkit, cuDNN 9, ONNX Runtime GPU SDK, TensorRT 10 libs, and MSVC 2022; default `-CudaArch "multi"` targets `sm_75 / sm_86 / sm_89 / sm_120 + PTX`):
   ```powershell
   .\NativePlugins\RTX\build_rtx_plugin.ps1 `
     -OrtRoot "<path-to-onnxruntime-win-x64-gpu>" `
     -CudaRoot "$env:CUDA_PATH" `
     -CudnnDir "<path-to-cudnn-bin>" `
     -TrtLibsDir "<path-to-tensorrt-libs>"
   ```
   *(Optionally pass `-NvvfxLibsDir "<path-to-nvvfx-bin>"` if you want the NVIDIA RTX VSR hybrid cascade.)*
2. **Place FP16 ONNX models** in any of:
   - `Assets/StreamingAssets/RTXModels/` or `<BuildDir>/RTXModels/`
   - `%USERPROFILE%\PicoFoveatedSR_RTXModels\`
   - Or set environment variable `PICO_FOVEATED_SR_MODELS_DIR`.
3. **Optional video shortcut**: Set `PICO_FOVEATED_SR_VIDEO_DIR` to add a quick shortcut in the VR file browser (defaults to system `Videos` / `Downloads` and local drives).
4. **Build & Run**: Open in Unity `6000.3+` (Direct3D11 + OpenXR `Eye Gaze Interaction Profile`) and run **`PICO Foveated SR → Build Windows PCVR`**. On first launch per model, TensorRT caches compiled engines under `%USERPROFILE%\AppData\LocalLow\DefaultCompany\PicoFoveatedVideoSR\trt_cache` (or `<ModelsDir>/trt_cache/`).

---

## VR Controls

| Action | Controller / Keyboard |
| :--- | :--- |
| Toggle active SR model / `OFF (Raw)` | **Right `A`** / **`Space`** |
| Toggle debug foveal ring (off by default) | **Right `B`** / **`R`** |
| Toggle A/B split-screen compare | **Left Trigger** / **`C`** |
| Summon / hide Spatial HUD | **Click empty space** (Right Trigger) / **Left Grip** / **`H`** |
| Open VR Video File Browser | **HUD `片库` button** / **Left `X` or Menu** / **`M` or `Tab`** |
| Scroll file browser | **Trigger-drag list** / **Thumbstick** / **Mouse wheel** |
| Adjust foveal FOV / sharpness | **Right Thumbstick Up/Down & Left/Right** |
| Adjust stereo ring depth | **Left Thumbstick Up/Down** / **`[` & `]`** |
| Seek ±10s | **Left Thumbstick Left/Right** / **`←` & `→`** |
| Cycle 3D projection layout (360° / VR180 SBS / 360° OU) | **Right Grip** / **`L`** |
| Play / Pause | **Left `Y`** / **Thumbstick Click** / **`P`** |

---

## License

Code in this repository does not redistribute model weights (`4x-ClearRealityV1`, `RealPLKSR`, `NomosUni`, `PiSA-SR`, `TAESD`, `Real-ESRGAN`, etc.) or third-party runtimes (CUDA, cuDNN, TensorRT, ONNX Runtime, NVIDIA VFX, LiteRT, QNN). All third-party assets and runtimes remain subject to their respective upstream licenses.
