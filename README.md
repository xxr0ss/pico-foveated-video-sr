# PicoFoveatedVideoSR — Eye-Tracked Foveated VR Video Super-Resolution

Real-time **eye-tracked foveated video super-resolution** for **VR180 / 360° panoramic videos**, built with **Unity 6 (URP) + OpenXR (`XR_EXT_eye_gaze_interaction`)**.

Instead of wasting compute upscaling the entire 8K panorama, this project reads real-time eye gaze, tangent-plane reprojects only the high-acuity foveal region (~22°–26° FOV), runs neural or one-step diffusion super-resolution on that compact local patch, and composites it seamlessly back onto the panorama sphere with radial feathering and 3-slot frame-locked synchronization.

---

## Dual Execution Backends

### 1. PCVR NVIDIA CUDA Backend (`NativePlugins/RTX/PicoFoveatedSR_RTX.cu`)
Zero-copy **D3D11 ↔ CUDA ↔ ONNX Runtime CUDA EP** native plugin supporting:
- **One-Step Diffusion SR (`PiSA-SR` CVPR 2025 + `TAESD` + in-graph AdaIN)** at `384×384` / `512×512` (batched stereo `B=2` + CUDA Graph) running on a dedicated async CUDA worker thread with **3-slot Frame-Sync Panorama Ring Buffer** — keeps VR head tracking locked at 90/120 FPS with zero boundary motion tearing.
- **Zero-Latency FP16 CNN SR** (`4x-ClearRealityV1`, `4xNomosUni_SPAN`, `realesr-general-x4v3`, `4x-UltraSharpV2_Lite`, `RealESRGAN_x4plus`) running synchronously at 90/120 Hz (`~2.6 ms` per eye at `256→1024` on RTX 5070 Ti).

### 2. Standalone Android NPU Backend (`Assets/Plugins/Android/PicoNpuSrBridge.java` + `NativePlugins/AndroidNPU/pico_npu_fast.c`)
Standalone on-headset execution targeting **Qualcomm Hexagon HTP NPU** via LiteRT / QNN delegate:
- Zero-GC DirectByteBuffer I/O + ARM64 NEON bridge (`libPicoNpuFast.so`).
- Supports calibrated `W8A8` (`4x-ClearRealityV1` Split-Concat W8A8, `4xLSDIRCompactC3`, `2xCompact`) and `FP16` TFLite models.
- **Structure-Tensor Coherence-Gated Anisotropic Optical Deconvolution** + **FP16 De-Band + TPDF Dither** to tighten eyelashes/hair without film grain or color banding.
- **3-Slot Frame-Sync Panorama Ring Buffer** + fixation-anchored gaze deadzone (`±2.6°`) + neighborhood-clamped temporal stabilization.

### 3. Pure-GPU Fallback Shaders (`Assets/FoveatedVideoSR/Shaders/`)
- `FoveatedReproject.shader`: 16-tap Catmull-Rom bicubic tangent-plane reprojection (Mono 360°, VR180 Stereo SBS, 360° Stereo Over-Under).
- `FoveatedSuperRes.shader`: Pre-Deblock, EASU 2×, Neural-Luma 4×, Structure-Tensor Optical Deconvolution, Temporal Stabilization.
- `FoveatedPanoramaComposite.shader`: Single-Pass Instanced Stereo composite with radial feathering, stereo-converged gaze ring, and A/B split-screen comparison.
- `ArtCNNComputeRunner.cs`: Fused FP16 ArtCNN compute shader (`2×` / `4×`).

---

## Project Structure

```text
Assets/
  FoveatedVideoSR/
    Scripts/              # Pipeline, EyeGazeProvider, RtxNativeSRRunner, QualcommNpuSrRunner, Spatial HUD, VR File Browser
    Shaders/              # Reproject, SuperRes, PanoramaComposite, ArtCNN compute shaders
    Prefabs/ & Scenes/
  Plugins/Android/        # PicoNpuSrBridge.java (LiteRT + QNN Hexagon HTP delegate)
NativePlugins/
  RTX/                    # PicoFoveatedSR_RTX.cu + parameterized build_rtx_plugin.ps1
  AndroidNPU/             # pico_npu_fast.c (ARM64 NEON zero-GC color-lock & buffer conversion)
Packages/                 # Unity 6 UPM dependencies (URP, OpenXR, Input System, Inference Engine)
ProjectSettings/          # Unity 6 project & OpenXR configuration
```

---

## Quick Start

### PCVR (Windows + NVIDIA RTX + PICO Connect / Virtual Desktop)
1. **Build the native CUDA plugin** (requires CUDA Toolkit, cuDNN 9, ONNX Runtime GPU SDK, and MSVC 2022):
   ```powershell
   .\NativePlugins\RTX\build_rtx_plugin.ps1 `
     -OrtRoot "<path-to-onnxruntime-win-x64-gpu>" `
     -CudaRoot "$env:CUDA_PATH" `
     -CudnnDir "<path-to-cudnn-bin>" `
     -CudaArch "sm_89" # use sm_120 for RTX 50-series Blackwell
   ```
2. **Place FP16 ONNX models** in any of:
   - `Assets/StreamingAssets/RTXModels/` (or `<BuildDir>/RTXModels/`)
   - `%USERPROFILE%\PicoFoveatedSR_RTXModels\`
   - Or point environment variable `PICO_FOVEATED_SR_MODELS_DIR` to your local ONNX folder.
   - Supported filenames: `pisa_sr_taesd_384_b2_fp16.onnx`, `pisa_sr_taesd_512_b2_fp16.onnx`, `4x_ClearRealityV1_fp16.onnx`, `4xNomosUni_SPAN_fp16.onnx`, `realesr_general_x4v3_fp16.onnx`, `4x_UltraSharpV2_Lite_fp16.onnx`, `RealESRGAN_x4plus_fp16.onnx`.
3. **Optional video shortcut**: Set `PICO_FOVEATED_SR_VIDEO_DIR` to add a one-click shortcut in the VR file browser (otherwise defaults to system `Videos` / `Downloads` and all local drives).
4. **Build & Run**: Open in Unity `6000.3+` (Direct3D11 + OpenXR `Eye Gaze Interaction Profile` enabled) and use menu **`PICO Foveated SR → Build Windows PCVR`**, then connect your headset via PICO Connect / Virtual Desktop with eye-tracking passthrough enabled.

### Standalone Android (PICO Space Pro / OpenXR)
1. Build `libPicoNpuFast.so` (`arm64-v8a`) from `NativePlugins/AndroidNPU/pico_npu_fast.c` using Android NDK and place it in `Assets/Plugins/Android/libs/arm64-v8a/`.
2. Place quantized `.tflite` models in `Assets/StreamingAssets/NpuModels/`.
3. Build Android ARM64 APK via Unity OpenXR.

---

## VR Controls

| Action | Controller |
| :--- | :--- |
| Toggle active SR model / `OFF (Raw)` | **Right `A`** |
| Toggle foveal ring indicator | **Right `B`** |
| Toggle A/B split-screen compare | **Left Trigger** |
| Summon / hide Spatial HUD at current gaze | **Click empty space** (Right Trigger) |
| Adjust foveal FOV / sharpness | **Right Thumbstick Up/Down & Left/Right** |
| Cycle 3D projection layout (360° / VR180 SBS / 360° OU) | **Right Grip** |
| Play / Pause | **Right Thumbstick Click** |
| Open VR Video File Browser | **HUD `片库` button / Left `X` or Menu** |

---

## License

Model weights (`PiSA-SR`, `TAESD`, `4x-ClearRealityV1`, `4xNomosUni_SPAN`, `Real-ESRGAN`, etc.) and third-party runtimes (CUDA, cuDNN, ONNX Runtime, LiteRT) are NOT included in this repository and remain subject to their respective upstream licenses.
