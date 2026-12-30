# PicoFoveatedVideoSR — Eye-Tracked Foveated VR Video Super-Resolution

[中文](README.md) | **English**

Real-time **eye-tracked foveated video super-resolution** for **VR180 / 360° panoramic videos**, built with **Unity 6 (URP) + OpenXR (`XR_EXT_eye_gaze_interaction`)**.

Instead of wasting compute upscaling an entire 8K panorama, this project reads real-time eye gaze, extracts only the high-acuity foveal patch (~22°–26° FOV), runs quantized NPU or TensorRT FP16 neural super-resolution on that compact local region, and composites it seamlessly back onto the panorama sphere with radial feathering and 3-slot frame-locked synchronization.

---

## Prebuilt Releases (Ready to Use)

Download prebuilt Lite packages directly from [GitHub Releases](https://github.com/xxr0ss/pico-foveated-video-sr/releases) (latest: [`v0.1.0`](https://github.com/xxr0ss/pico-foveated-video-sr/releases/tag/v0.1.0)):

| Package | Size | Target Platform & Requirements | Bundled Models |
| :--- | :--- | :--- | :--- |
| **`PicoFoveatedVideoSR-Android-Lite.apk`** | ~134 MB | **PICO Space Pro** standalone (Hexagon HTP v81 NPU) | `4x-ClearRealityV1` (`144` / `160` / `192` Split-W8A8 & FP16) |
| **`PicoFoveatedVideoSR_PCVR_Lite.zip`** | ~1.74 GB | **Windows PCVR** (OpenXR + NVIDIA RTX 20/30/40/50, Driver `580+`) | `RealPLKSR 192+EASU 4x` & `4x-ClearRealityV1` (`256→1024`) |

- **PCVR Lite is ready out of the box**: TensorRT 10 / CUDA / cuDNN / VC++ 2022 runtimes are bundled inside the zip — extract and launch. On the first selection of each model, TensorRT compiles and caches a GPU-specific engine locally (typically ~10–30 s).
- **Android Lite**: sideload the `.apk` onto your PICO Space Pro headset.

> [!NOTE]
> To keep download sizes manageable, the prebuilt Releases bundle only a small selection of models that looked best in the author's testing. This repository is intended as an extensible **eye-tracked foveated VR super-resolution foundation** — if you want a different look, content profile, or higher-end model for your hardware, you can easily point an AI coding assistant at this repo to find, convert, and plug in other open-source `ONNX` / `TFLite` SR models.

---

## Visual Comparison (Showcase)

All four comparisons below use the **same compact square patch** (`192×192 → 768×768`, equivalent to a 4K VR180 `~24° FOV` foveal region), framing both portrait facial details and indoor furniture/objects (wooden window frame, white flowers, glass vase, knit sweater, and wooden table/chair).

![Square A/B Split Showcase](docs/images/showcase_01_split_ab.jpg)

![3-Way Full Square Patch Comparison](docs/images/showcase_02_3way_square.jpg)

![3-Way Face & Window Edge Detail Zoom](docs/images/showcase_03_3way_zoom_face.jpg)

![3-Way Indoor Furniture & Objects Detail Zoom](docs/images/showcase_04_3way_zoom_indoor.jpg)

> Generated from real ONNX inference (`4x-ClearRealityV1` & `RealPLKSR 192 + EASU 4×`) with the exact shader post-process (`EASU 2×`, `Structure-Tensor Optical Deconvolution`, `FP16 De-Band`). Source photo: [Photo by Anthony Tran on Unsplash](https://unsplash.com/photos/woman-in-black-knit-cap-sitting-on-brown-wooden-chair-VFRnW1ui5xc) (Unsplash License, exposure `+0.52 EV`).

---

## Dual Execution Backends

### 1. Standalone Android NPU Backend (`Assets/Plugins/Android/PicoNpuSrBridge.java` + `NativePlugins/AndroidNPU/pico_npu_fast.c`)
On-headset execution targeting **PICO Space Pro / Qualcomm Hexagon HTP v81 NPU** via LiteRT + QNN delegate:
- **Zero-GC ARM64 NEON bridge (`libPicoNpuFast.so`)** with DirectByteBuffer I/O and **Zero-Halo per-channel color mean-lock**.
- **`4x-ClearRealityV1` Split-Concat W8A8 (`467 KB` INT8×INT8)** designed to fit inside Hexagon VTCM SRAM, alongside **FP16 (`1.64 MB`)** high-precision variants (`144` / `160` / `192` input presets).
- **Structure-Tensor Coherence-Gated Anisotropic Optical Deconvolution** + **FP16 De-Band** to tighten eyelashes/hair without film grain or color banding.
- **3-Slot Frame-Sync Panorama Ring Buffer** + fixation-anchored gaze deadzone + neighborhood-clamped temporal stabilization.
- **Lean Android Lite build support**: setting `PICO_ANDROID_LITE_BUILD=1` during Gradle export prunes unused models from the generated Gradle copy only (`Assets/StreamingAssets/` remains untouched) and automatically switches the HUD into Lite mode.

### 2. PCVR NVIDIA RTX Backend (`NativePlugins/RTX/PicoFoveatedSR_RTX.cu`)
Zero-copy **D3D11 ↔ CUDA 13 ↔ TensorRT 10.16 FP16** native plugin (multi-architecture CUDA fatbin `sm_75 / sm_86 / sm_89 / sm_120 + compute_75 PTX`):
- **`RealPLKSR 2x (192→384)` + AMD FSR1 EASU 2× + Structure-Tensor Optical Deconvolution (`→768`)**: clean, natural skin and eyelashes with zero oil-painting brushstrokes.
- **`4x-ClearRealityV1` TensorRT FP16 (`256→1024`)**: synchronous 0-latency path (~3 ms stereo on RTX 50-series).
- **Optional 10-bit NVIDIA RTX VSR hybrid cascade** (`TRT 2× → RGB10A2 RTX VSR 2×`) and other experimental presets.
- **Integer-source-texel-locked equirectangular cropping** (`±0.65°` deadzone) to prevent paused-frame warping/jitter when moving eyes.
- **0 ms TensorRT engine reuse** when toggling Stage-2 options sharing the same ONNX engine.

### 3. Pure-GPU Shaders & Luminous Spatial Glass UI
- `FoveatedReproject.shader`: Equirectangular integer-texel crop + 16-tap Catmull-Rom bicubic tangent-plane fallback (Mono 360°, VR180 Stereo SBS, 360° Stereo Over-Under).
- `FoveatedSuperRes.shader`: Pre-Deblock, AMD FSR1 EASU 2×, Neural-Luma 4×, Structure-Tensor Optical Deconvolution, FP16 De-Band, and Variance-Clipped Temporal Stabilization.
- `FoveatedPanoramaComposite.shader`: Single-Pass Instanced Stereo composite with radial feathering, optional debug gaze ring (**off by default**), and A/B split-screen comparison.
- `VideoFileBrowserUI.cs` & `FoveatedHUDController.cs`: Luminous Frosted Glass scrollable VR file browser (ray drag inertia, scrollbar, thumbstick, zero-blocking drive listing), real-XR-pose startup placement, compact BestFit telemetry pill.

---

## Core Technical Highlights

Running single-image super-resolution inside a VR headset in real time is less about the neural model alone and more about making the foveated patch **tear-free, jitter-free, seamless, and free of grain**:

1. **Frame-Locked Tear-Free Sync (`3-Slot Frame-Sync Ring Buffer`)**
   - Asynchronous NPU/GPU inference typically incurs 1–2 frames of latency; pasting a delayed SR patch onto the latest panorama frame causes visible misalignment and tearing during head or scene motion.
   - A 3-slot panoramic ring buffer binds each source video frame, eye `Gaze Pose`, and SR patch by frame index so compositing always targets the **exact matching source frame** (while fast PCVR models like `4x-ClearRealityV1` run synchronously in ~3 ms with `0-latency`).

2. **Anti-Jitter Texel Snapping & Gaze Deadzone**
   - Natural eye microsaccades cause sub-pixel phase drift under floating-point crops, producing shimmering edges or "jelly warping" even when the video is paused.
   - `Equirectangular` cropping enforces **integer-texel locking** on the source pixel grid, combined with a `±0.65°` fixation-anchored deadzone and neighborhood-clamped temporal stabilization to suppress static jitter and flicker.

3. **Zero-Halo Color Mean-Lock & Seamless Blending (`FP16 De-Band`)**
   - Some SR models (especially after `INT8` quantization) introduce slight luminance shifts that appear as a distracting dark circle at the center of view, while `8-bit` correction causes color banding.
   - Per-channel color mean-lock runs in `ARM64 NEON` native code, paired with exact `sRGB ↔ Linear` alignment inside an `FP16 Linear` pipeline, wide radial feathering, and gradient-preserving `FP16 De-Band` to eliminate ring boundaries and shadow banding.

4. **Structure-Tensor Coherence-Gated Optical Deconvolution**
   - Conventional sharpeners (RCAS/USM) amplify flat-region sensor/compression noise into "film grain" under VR magnification.
   - 2D Structure Tensor eigenvalue coherence gating leaves isotropic smooth skin and walls largely untouched while tightening PSF blur strictly along the normal of strong 1D features (eyelashes, hair strands, edges).

5. **Zero-Overhead Dual-Backend Execution (`Hexagon VTCM SRAM` & `D3D11 ↔ CUDA` Zero-Copy)**
   - **Android NPU**: `Split-Concat W8A8` (`467 KB`) fits Hexagon HTP `VTCM SRAM`, paired with a `Zero-GC` `DirectByteBuffer` + `ARM64 NEON` bridge (`libPicoNpuFast.so`).
   - **PCVR RTX**: zero-copy `D3D11 ↔ CUDA 13` texture interop, batched stereo (`batch=2`) inference, automatic ONNX patches removing slow `ScatterND`/`Where` ops in `RealPLKSR` for full `TensorRT 10 FP16` speed, and `0 ms engine` reuse across shared ONNX presets.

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
  AndroidNPU/             # pico_npu_fast.c + build_android_npu.ps1 / build_android_npu.sh
  RTX/                    # PicoFoveatedSR_RTX.cu + multi-arch build_rtx_plugin.ps1
tools/
  requirements.txt        # Python dependencies for ONNX / TFLite conversion tools
  export_pcvr_onnx.py     # Upstream .pth/.safetensors -> TensorRT 10 FP16 .onnx (with RealPLKSR patches)
  export_android_tflite.py# Upstream 4x-ClearRealityV1 -> Hexagon HTP v81 Split-W8A8 & f32io .tflite
Packages/                 # Unity 6 UPM dependencies (URP, OpenXR, Input System, Inference Engine)
ProjectSettings/          # Unity 6 project & OpenXR configuration
```

---

## Model Download & Setup Guide

**No model weights or proprietary runtime binaries are bundled in this Git repository.** All models are **public upstream pre-trained weights** (not trained from scratch here) converted locally using the scripts in `tools/`.

### 1. Upstream Model Downloads

| Model | Author / License | Official Download Source | Used By |
| :--- | :--- | :--- | :--- |
| **`4x-ClearRealityV1`** (`SPAN`, `.pth` / `.safetensors`) | Kim2091 | [OpenModelDB](https://openmodeldb.info/models/4x-ClearRealityV1) · [Hugging Face](https://huggingface.co/Kim2091/ClearRealityV1) | Android NPU (W8A8 & FP16) + PCVR (`256→1024`) |
| **`2xPublic_realplksr_dysample_layernorm_real_nn`** (`RealPLKSR`, `.pth`) | Phhofm (Apache 2.0) | [GitHub `Phhofm/models`](https://github.com/Phhofm/models) (Releases) | PCVR default (`192→384 + EASU 4x`) |

### 2. Install Conversion Dependencies (Python 3.10+)

```bash
pip install -r tools/requirements.txt
```

### 3. Standalone Android Setup (PICO Space Pro / Hexagon HTP v81)

1. **Generate the 6 `ClearRealityV1` TFLite models** (`144` / `160` / `192` × Split-W8A8 & FP16):
   ```bash
   python tools/export_android_tflite.py \
     --weights path/to/4x-ClearRealityV1.safetensors \
     --out-dir Assets/StreamingAssets/NpuModels \
     --sizes 144 160 192
   ```
   *(Optional: pass `--calib-dir path/to/sample_images` to calibrate W8A8 activation ranges on your own real photos/frames instead of the built-in synthetic calibration set.)*

2. **Build `libPicoNpuFast.so` (`arm64-v8a`)**:
   - **Windows (PowerShell)** — auto-detects `ANDROID_NDK_HOME` or Unity Hub's bundled NDK:
     ```powershell
     .\NativePlugins\AndroidNPU\build_android_npu.ps1
     ```
   - **Linux / macOS**:
     ```bash
     export ANDROID_NDK_HOME=/path/to/android-ndk
     bash NativePlugins/AndroidNPU/build_android_npu.sh
     ```

3. **Build the Android APK** in Unity `6000.3+` using the **`Android`** Build Profile.
   - For a **lean Lite APK** containing only `ClearRealityV1`, set `PICO_ANDROID_LITE_BUILD=1` before running the Unity Android build (`PicoAndroidPermissionsProcessor.cs` prunes the generated Gradle assets copy automatically without modifying `Assets/StreamingAssets/`).

### 4. PCVR Setup (Windows + NVIDIA RTX 20/30/40/50 + OpenXR)

1. **Export FP16 ONNX models** (note: `export_pcvr_onnx.py` automatically patches `PLKConv2d` in-place slice assignment and `LayerNorm` to eliminate slow `ScatterND` / `Where` ops in TensorRT 10):
   ```powershell
   # RealPLKSR 2x (192x192, stereo batch=2) -> used by "RealPLKSR 192+EASU 4x"
   python tools/export_pcvr_onnx.py `
     --arch realplksr2x `
     --weights path\to\2xPublic_realplksr_dysample_layernorm_real_nn.pth `
     --out Assets\StreamingAssets\RTXModels\2xPublic_realplksr_nn_192_dyn_fp16.onnx `
     --size 192 --batch 2

   # 4x-ClearRealityV1 (dynamic H/W, batch=1)
   python tools/export_pcvr_onnx.py `
     --arch clearreality4x `
     --weights path\to\4x-ClearRealityV1.safetensors `
     --out Assets\StreamingAssets\RTXModels\4x_ClearRealityV1_fp16.onnx `
     --size 256 --batch 1
   ```
   *(Models can also be placed in `<BuildDir>/RTXModels/`, `%USERPROFILE%\PicoFoveatedSR_RTXModels\`, or any directory pointed to by `PICO_FOVEATED_SR_MODELS_DIR`.)*

2. **Build `PicoFoveatedSR_RTX.dll` and stage runtimes** (requires CUDA 13 Toolkit, cuDNN 9, ONNX Runtime GPU SDK, TensorRT 10 libs, and MSVC 2022; default `-CudaArch "multi"` targets `sm_75 / sm_86 / sm_89 / sm_120 + PTX`):
   ```powershell
   .\NativePlugins\RTX\build_rtx_plugin.ps1 `
     -OrtRoot "<path-to-onnxruntime-win-x64-gpu>" `
     -CudaRoot "$env:CUDA_PATH" `
     -CudnnDir "<path-to-cudnn-bin>" `
     -TrtLibsDir "<path-to-tensorrt-libs>"
   ```
   *(Optional: pass `-NvvfxLibsDir "<path-to-nvvfx-bin>"` to enable the 10-bit NVIDIA RTX VSR hybrid cascade.)*

3. **Build & Run**: Open in Unity `6000.3+` (Direct3D11 + OpenXR `Eye Gaze Interaction Profile`) and use menu **`PICO Foveated SR → Build Windows PCVR`**. On first selection per model, TensorRT compiles and caches its GPU-specific engine under `%USERPROFILE%\AppData\LocalLow\DefaultCompany\PicoFoveatedVideoSR\trt_cache` (or `<ModelsDir>/trt_cache/`).
   - Optional: set `PICO_FOVEATED_SR_VIDEO_DIR` to add a quick shortcut inside the VR video file browser.

### 5. Final File Placement Checklist

| Platform | Destination Folder | Required Files |
| :--- | :--- | :--- |
| **Android NPU** | `Assets/StreamingAssets/NpuModels/` | `clearreality_4x_144_w8a8_split.tflite`, `clearreality_4x_160_w8a8_split.tflite`, `clearreality_4x_192_w8a8_split.tflite`, `clearreality_4x_144_f32io.tflite`, `clearreality_4x_160_f32io.tflite`, `clearreality_4x_192_f32io.tflite` |
| **Android Native** | `Assets/Plugins/Android/libs/arm64-v8a/` | `libPicoNpuFast.so` |
| **PCVR Models** | `Assets/StreamingAssets/RTXModels/` *(or `<BuildDir>/RTXModels/`)* | `2xPublic_realplksr_nn_192_dyn_fp16.onnx`, `4x_ClearRealityV1_fp16.onnx` |
| **PCVR Native** | `Assets/FoveatedVideoSR/Plugins/x86_64/` | `PicoFoveatedSR_RTX.dll` + staged ORT/CUDA/cuDNN/TensorRT DLLs (copied by `build_rtx_plugin.ps1`) |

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

## Outlook & Future Work

The open-source SR models currently integrated into this repository (`4x-ClearRealityV1`, `RealPLKSR`, etc.) are all trained on **conventional 2D flat images/video** rather than VR footage, which introduces three inherent mismatches:

1. **No Binocular Consistency**: independent left/right inference on high-frequency textures can produce subtle discrepancies that cause binocular rivalry or micro-ghosting in stereo VR.
2. **Mismatched VR Degradation Distribution**: `VR180`/`360°` footage exhibits `Equirectangular` stretching, dual-fisheye edge aberration, and distinctive `H.265/HEVC` compression artifacts under high angular magnification.
3. **No Temporal Coherence**: single-frame image SR can still introduce slight frame-to-frame shimmer on low-bitrate compressed clips.

This project is built to serve as a ready-to-use **eye-tracked foveated capture, frame-locked sync, dual-backend inference, and panoramic compositing foundation**. If future researchers or contributors train dedicated **Stereo-Consistent**, **Temporally Coherent** (`Temporal / Recurrent VSR`), lightweight VR-native SR models targeting edge `NPU` / `TensorRT`, plugging them directly into this base should deliver substantially better quality than generic 2D models.

---

## License

Code in this repository does not redistribute model weights (`4x-ClearRealityV1`, `RealPLKSR`, `NomosUni`, `PiSA-SR`, `TAESD`, `Real-ESRGAN`, etc.) or third-party runtimes (CUDA, cuDNN, TensorRT, ONNX Runtime, NVIDIA VFX, LiteRT, QNN). All third-party assets and runtimes remain subject to their respective upstream licenses.
