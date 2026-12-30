# PicoFoveatedVideoSR

**中文** | [English](README.en.md)

基于 **Unity 6 (URP) + OpenXR (`XR_EXT_eye_gaze_interaction`)** 的实时**眼动追踪注视点（Foveated）VR 视频超分辨率**播放器，支持 **VR180 / 360° 全景视频**。

该项目不会浪费算力去超分整张 8K 全景帧，而是实时读取眼动注视方向，仅裁剪出视野中心高敏锐度的注视区域（约 22°–26° FOV），在本地运行量化 NPU 或 TensorRT FP16 神经网络超分辨率推理，最后通过径向羽化（radial feathering）和 3-slot 帧锁定同步机制无缝合成回全景球面。

---

## 开箱即用下载（GitHub Releases）

可以直接从 [GitHub Releases](https://github.com/xxr0ss/pico-foveated-video-sr/releases) 下载预编译的 **Lite** 版本（当前最新：[`v0.1.0`](https://github.com/xxr0ss/pico-foveated-video-sr/releases/tag/v0.1.0)）：

| 安装包 | 体积 | 目标平台与环境要求 | 内置模型 |
| :--- | :--- | :--- | :--- |
| **`PicoFoveatedVideoSR-Android-Lite.apk`** | ~134 MB | **PICO Space Pro** 一体机（Hexagon HTP v81 NPU） | `4x-ClearRealityV1`（`144` / `160` / `192` Split-W8A8 & FP16） |
| **`PicoFoveatedVideoSR_PCVR_Lite.zip`** | ~1.74 GB | **Windows PCVR**（OpenXR + NVIDIA RTX 20/30/40/50，Driver `580+`） | `RealPLKSR 192+EASU 4x` 与 `4x-ClearRealityV1`（`256→1024`） |

- **PCVR Lite 解压即用**：压缩包内已内置 `TensorRT 10` / `CUDA` / `cuDNN` / `VC++ 2022` 运行库，无需额外配置 Python 或 CUDA 环境。首次切换到某个模型时，TensorRT 会在本地自动编译并缓存对应显卡的 engine（通常约 10–30 秒）。
- **Android Lite**：直接将 `.apk` 侧载安装到 PICO Space Pro 头显即可使用。

> [!NOTE]
> 为了控制安装包体积，Release 中目前仅内置了作者个人实测主观观感较好的少数模型。本项目本质上提供的是一个**眼动追踪 Foveated VR 超分辨率基座（foundation）**——如果你有特定的画风偏好、视频类型或更强的硬件，也可以直接基于本仓库让 AI 帮你检索、转换并接入更合适的开源超分模型（`ONNX` / `TFLite`）。

---

## 效果对比（Showcase）

以下四张图为**同一块紧凑正方形局部区域**（`192×192 → 768×768`，等效 4K VR180 单眼约 `24° FOV` 注视区域），同时包含人物面部细节与室内家具/物品（木窗框、白色花束、玻璃瓶、针织毛衣与木桌椅）。

![Square A/B Split Showcase](docs/images/showcase_01_split_ab.jpg)

![3-Way Full Square Patch Comparison](docs/images/showcase_02_3way_square.jpg)

![3-Way Face & Window Edge Detail Zoom](docs/images/showcase_03_3way_zoom_face.jpg)

![3-Way Indoor Furniture & Objects Detail Zoom](docs/images/showcase_04_3way_zoom_indoor.jpg)

> 全部结果由真实 ONNX 模型推理（`4x-ClearRealityV1` 与 `RealPLKSR 192 + EASU 4×`）+ 同款 Shader 算法（`EASU 2×`、`Structure-Tensor Optical Deconvolution`、`FP16 De-Band`）生成。原图：[Photo by Anthony Tran on Unsplash](https://unsplash.com/photos/woman-in-black-knit-cap-sitting-on-brown-wooden-chair-VFRnW1ui5xc)（Unsplash License，曝光微调 `+0.52 EV`）。

---

## 双端架构与核心特性

### 1. Android 一体机 NPU 后端（`Assets/Plugins/Android/PicoNpuSrBridge.java` + `NativePlugins/AndroidNPU/pico_npu_fast.c`）
面向 **PICO Space Pro / Qualcomm Hexagon HTP v81 NPU**，基于 LiteRT + QNN delegate 实现端侧推理：
- **Zero-GC ARM64 NEON 桥接层（`libPicoNpuFast.so`）**：采用 DirectByteBuffer I/O 与 **Zero-Halo per-channel color mean-lock**，避免注视圈亮度偏移或黑边。
- **`4x-ClearRealityV1` Split-Concat W8A8（`467 KB` INT8×INT8）**：针对 Hexagon VTCM SRAM 容量优化；同时提供 **FP16（`1.64 MB`）** 高精度变体（`144` / `160` / `192` 输入预设）。
- **Structure-Tensor coherence-gated anisotropic Optical Deconvolution** + **FP16 De-Band**：在收紧睫毛/发丝细节的同时避免胶片噪点与色带断层。
- **3-Slot 帧同步全景环形缓冲（ring buffer）**：结合注视锚定死区（fixation-anchored gaze deadzone）与邻域钳制时序稳定（neighborhood-clamped temporal stabilization）。
- **Android Lite 精简构建支持**：在 Gradle 导出时设置 `PICO_ANDROID_LITE_BUILD=1`，仅从 Gradle 拷贝目录裁剪未使用的模型（不改动 `Assets/StreamingAssets/`），并自动将 HUD 切换为 Lite 模式。

### 2. PCVR NVIDIA RTX 后端（`NativePlugins/RTX/PicoFoveatedSR_RTX.cu`）
零拷贝 **D3D11 ↔ CUDA 13 ↔ TensorRT 10.16 FP16** 原生插件（multi-arch CUDA fatbin：`sm_75 / sm_86 / sm_89 / sm_120 + compute_75 PTX`）：
- **`RealPLKSR 2x (192→384)` + AMD FSR1 EASU 2× + Structure-Tensor Optical Deconvolution（`→768`）**：肤质与睫毛观感自然干净，避免油画笔触伪影。
- **`4x-ClearRealityV1` TensorRT FP16（`256→1024`）**：同步低延迟路径（RTX 50 系列双眼约 3 ms）。
- **可选 10-bit NVIDIA RTX VSR 混合级联**（`TRT 2× → RGB10A2 RTX VSR 2×`）及其他实验性预设。
- **Equirectangular 整数源像素锁定裁剪**（`±0.65°` deadzone）：防止暂停画面并转动眼球时产生扭曲与微抖动。
- **0 ms TensorRT engine 复用**：在共享同一 ONNX engine 的 Stage-2 选项间切换时无需重新加载。

### 3. 纯 GPU Shader 与 Luminous Spatial Glass UI
- `FoveatedReproject.shader`：Equirectangular 整数像素裁剪 + 16-tap Catmull-Rom bicubic tangent-plane 回退（支持 Mono 360°、VR180 SBS、360° Over-Under）。
- `FoveatedSuperRes.shader`：包含 Pre-Deblock、AMD FSR1 EASU 2×、Neural-Luma 4×、Structure-Tensor Optical Deconvolution、FP16 De-Band 与 variance-clipped temporal stabilization。
- `FoveatedPanoramaComposite.shader`：Single-Pass Instanced Stereo 径向羽化合成，支持可选的调试注视环（**默认关闭**）以及 A/B 分屏对比。
- `VideoFileBrowserUI.cs` & `FoveatedHUDController.cs`：Luminous Frosted Glass 风格的可滚动 VR 文件浏览器（支持射线拖拽惯性、滚动条、thumbstick、非阻塞磁盘列表）、基于真实 OpenXR pose 的启动定位，以及紧凑的 BestFit 性能信息胶囊栏。

---

## 核心技术难点与实现（Core Technical Highlights）

把单帧图像超分真正放进 VR 头显实时运行，核心难点在于让超分区域**不撕裂、不发抖、不发暗、不产生塑料颗粒感**：

1. **视频帧锁同步防撕裂（`3-Slot Frame-Sync Ring Buffer`）**
   - 异步 NPU/GPU 推理通常带有 1–2 帧延迟；若将上一帧算完的超分块直接贴到最新全景帧上，转头或画面运动时注视圈内外会产生明显的错位与撕裂。
   - 本项目通过 3-Slot 全景帧环形缓冲，将原始视频帧、眼动 `Gaze Pose` 与超分 Patch 按帧号严格绑定，合成时永远只把超分结果贴回**同源的那一帧全景**（PCVR 上轻量模型如 `4x-ClearRealityV1` 更是做到 ~3 ms `0-latency` 同步直出）。

2. **源像素网格锁定防抖动 + 眼动锚定死区（`Anti-Jitter Texel Snapping & Gaze Deadzone`）**
   - 人眼存在自然的微扫视（microsaccades）；若按浮点坐标随意裁剪注视区域，即使视频暂停不动，亚像素相位漂移也会让超分输出产生“果冻扭曲 / 边缘闪烁”。
   - 在 `Equirectangular` 裁切阶段严格对齐**源视频整数像素网格（`integer-texel locking`）**，叠加注视锚定死区（`±0.65°` `fixation-anchored deadzone`）与邻域钳制时序稳定（`temporal stabilization`），显著抑制静态微抖与闪烁。

3. **无暗斑色彩锁定 + 无色带无缝融合（`Zero-Halo Color Mean-Lock & FP16 De-Band`）**
   - 部分超分模型（尤其是 `INT8` 量化后）会产生轻微的整体亮度偏移，在 VR 里表现为视野中央一块突兀的“圆形暗斑”，且 `8-bit` 增益校正容易引入色彩断层。
   - 在 `ARM64 NEON` 原生层执行逐通道均值锁定（`per-channel color mean-lock`），并在 `FP16 Linear` 管线中配合精确 `sRGB ↔ Linear` 对齐、宽过渡带 `radial feathering` 及梯度保留 `FP16 De-Band`，尽量消除注视圈边界感与暗部色带。

4. **结构张量各向异性光学反卷积（`Structure-Tensor Coherence-Gated Optical Deconvolution`）**
   - 传统锐化（RCAS/USM）在 VR 放大视角下容易把皮肤、墙面的底噪一起放大成“胶片颗粒感”。
   - 利用 2D Structure Tensor 特征值相干性门控：皮肤与纯色墙面等各向同性平滑区域几乎不锐化，仅沿睫毛、发丝、轮廓等 1D 强相干结构的法线方向收紧清晰度，兼顾锐利度与自然肤质。

5. **双端底层零开销推理优化（`Hexagon VTCM SRAM` & `D3D11 ↔ CUDA` Zero-Copy）**
   - **Android NPU**：`Split-Concat W8A8`（`467 KB`）适配 Hexagon HTP `VTCM SRAM`，配合 `Zero-GC` `DirectByteBuffer` + `ARM64 NEON`（`libPicoNpuFast.so`）避免 GC 卡顿。
   - **PCVR RTX**：`D3D11 ↔ CUDA 13` 零拷贝纹理直通、双眼 `batch=2` 合并推理；导出脚本自动修补 `RealPLKSR` 中慢速 `ScatterND`/`Where` 算子以解锁 `TensorRT 10 FP16` 全速，并支持共享 ONNX 的 `0 ms engine` 复用。

---

## 项目结构

```text
Assets/
  FoveatedVideoSR/
    Scripts/              # Pipeline, EyeGazeProvider, RtxNativeSRRunner, QualcommNpuSrRunner, Spatial HUD, VR File Browser
    Scripts/Editor/       # PCVR 构建工具与 Android Gradle/Lite 资源裁剪处理器
    Shaders/              # Reproject, SuperRes, PanoramaComposite, ArtCNN compute shaders
    Resources/Shaders/    # SpatialGlassUI analytical SDF shader
  Plugins/Android/        # PicoNpuSrBridge.java (LiteRT + QNN Hexagon HTP delegate)
NativePlugins/
  AndroidNPU/             # pico_npu_fast.c + build_android_npu.ps1 / build_android_npu.sh
  RTX/                    # PicoFoveatedSR_RTX.cu + multi-arch build_rtx_plugin.ps1
tools/
  requirements.txt        # ONNX / TFLite 转换工具的 Python 依赖
  export_pcvr_onnx.py     # 上游 .pth/.safetensors -> TensorRT 10 FP16 .onnx（含 RealPLKSR 算子补丁）
  export_android_tflite.py# 上游 4x-ClearRealityV1 -> Hexagon HTP v81 Split-W8A8 & f32io .tflite
Packages/                 # Unity 6 UPM 依赖（URP, OpenXR, Input System, Inference Engine）
ProjectSettings/          # Unity 6 工程与 OpenXR 配置
```

---

## 模型下载与从源码构建指南

**本 Git 仓库不包含任何模型权重或闭源运行时二进制文件。** 所有模型均为**公开的上游预训练权重**（非本项目从头训练），通过 `tools/` 中的脚本在本地转换后放入工程即可。

### 1. 上游模型下载

| 模型 | 作者 / License | 官方下载来源 | 使用平台 |
| :--- | :--- | :--- | :--- |
| **`4x-ClearRealityV1`**（`SPAN`, `.pth` / `.safetensors`） | Kim2091 | [OpenModelDB](https://openmodeldb.info/models/4x-ClearRealityV1) · [Hugging Face](https://huggingface.co/Kim2091/ClearRealityV1) | Android NPU（W8A8 & FP16）+ PCVR（`256→1024`） |
| **`2xPublic_realplksr_dysample_layernorm_real_nn`**（`RealPLKSR`, `.pth`） | Phhofm (Apache 2.0) | [GitHub `Phhofm/models`](https://github.com/Phhofm/models)（Releases） | PCVR 默认（`192→384 + EASU 4x`） |

### 2. 安装转换依赖（Python 3.10+）

```bash
pip install -r tools/requirements.txt
```

### 3. Android 一体机端构建（PICO Space Pro / Hexagon HTP v81）

1. **生成 6 个 `ClearRealityV1` TFLite 模型**（`144` / `160` / `192` × Split-W8A8 & FP16）：
   ```bash
   python tools/export_android_tflite.py \
     --weights path/to/4x-ClearRealityV1.safetensors \
     --out-dir Assets/StreamingAssets/NpuModels \
     --sizes 144 160 192
   ```
   *（可选：传入 `--calib-dir path/to/sample_images` 可使用你自己的实拍图/视频帧进行 W8A8 激活范围校准，替代内置合成校准集。）*

2. **编译 `libPicoNpuFast.so`（`arm64-v8a`）**：
   - **Windows（PowerShell）**——自动探测 `ANDROID_NDK_HOME` 或 Unity Hub 自带的 NDK：
     ```powershell
     .\NativePlugins\AndroidNPU\build_android_npu.ps1
     ```
   - **Linux / macOS**：
     ```bash
     export ANDROID_NDK_HOME=/path/to/android-ndk
     bash NativePlugins/AndroidNPU/build_android_npu.sh
     ```

3. **构建 Android APK**：在 Unity `6000.3+` 中使用 **`Android`** Build Profile 构建。
   - 若要构建仅包含 `ClearRealityV1` 的 **Lite APK**，在启动 Unity Android 构建前设置环境变量 `PICO_ANDROID_LITE_BUILD=1`（`PicoAndroidPermissionsProcessor.cs` 会自动裁剪 Gradle 生成目录中的多余模型，不修改 `Assets/StreamingAssets/`）。

### 4. PCVR 端构建（Windows + NVIDIA RTX 20/30/40/50 + OpenXR）

1. **导出 FP16 ONNX 模型**（注：`export_pcvr_onnx.py` 会自动对 `PLKConv2d` 原地切片赋值与 `LayerNorm` 打补丁，消除 TensorRT 10 中慢速的 `ScatterND` / `Where` 算子）：
   ```powershell
   # RealPLKSR 2x (192x192, stereo batch=2) -> 用于 "RealPLKSR 192+EASU 4x"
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
   *（模型也可以放在 `<BuildDir>/RTXModels/`、`%USERPROFILE%\PicoFoveatedSR_RTXModels\`，或环境变量 `PICO_FOVEATED_SR_MODELS_DIR` 指定的目录中。）*

2. **编译 `PicoFoveatedSR_RTX.dll` 并拷贝运行库**（需要 CUDA 13 Toolkit、cuDNN 9、ONNX Runtime GPU SDK、TensorRT 10 libs 与 MSVC 2022；默认 `-CudaArch "multi"` 覆盖 `sm_75 / sm_86 / sm_89 / sm_120 + PTX`）：
   ```powershell
   .\NativePlugins\RTX\build_rtx_plugin.ps1 `
     -OrtRoot "<path-to-onnxruntime-win-x64-gpu>" `
     -CudaRoot "$env:CUDA_PATH" `
     -CudnnDir "<path-to-cudnn-bin>" `
     -TrtLibsDir "<path-to-tensorrt-libs>"
   ```
   *（可选：传入 `-NvvfxLibsDir "<path-to-nvvfx-bin>"` 可启用 10-bit NVIDIA RTX VSR 混合级联模式。）*

3. **构建与运行**：使用 Unity `6000.3+`（Direct3D11 + OpenXR `Eye Gaze Interaction Profile`）打开工程，通过菜单 **`PICO Foveated SR → Build Windows PCVR`** 构建。首次选中某个模型时，TensorRT 会编译并将显卡专属 engine 缓存至 `%USERPROFILE%\AppData\LocalLow\DefaultCompany\PicoFoveatedVideoSR\trt_cache`（或 `<ModelsDir>/trt_cache/`）。
   - 可选：设置环境变量 `PICO_FOVEATED_SR_VIDEO_DIR`，在 VR 视频浏览器中添加快捷目录入口。

### 5. 最终文件放置清单

| 平台 | 目标目录 | 所需文件 |
| :--- | :--- | :--- |
| **Android NPU** | `Assets/StreamingAssets/NpuModels/` | `clearreality_4x_144_w8a8_split.tflite`, `clearreality_4x_160_w8a8_split.tflite`, `clearreality_4x_192_w8a8_split.tflite`, `clearreality_4x_144_f32io.tflite`, `clearreality_4x_160_f32io.tflite`, `clearreality_4x_192_f32io.tflite` |
| **Android Native** | `Assets/Plugins/Android/libs/arm64-v8a/` | `libPicoNpuFast.so` |
| **PCVR Models** | `Assets/StreamingAssets/RTXModels/` *（或 `<BuildDir>/RTXModels/`）* | `2xPublic_realplksr_nn_192_dyn_fp16.onnx`, `4x_ClearRealityV1_fp16.onnx` |
| **PCVR Native** | `Assets/FoveatedVideoSR/Plugins/x86_64/` | `PicoFoveatedSR_RTX.dll` + 拷贝的 ORT/CUDA/cuDNN/TensorRT DLL（由 `build_rtx_plugin.ps1` 自动放置） |

---

## VR 操作说明

| 操作 | 手柄 / 键盘 |
| :--- | :--- |
| 切换当前超分模型 / `OFF (Raw)` | **右手 `A`** / **`Space`** |
| 开关调试注视环（默认关闭） | **右手 `B`** / **`R`** |
| 开关 A/B 分屏对比 | **左扳机 Trigger** / **`C`** |
| 呼出 / 隐藏 Spatial HUD | **点击空白处**（右扳机 Trigger） / **左 Grip** / **`H`** |
| 打开 VR 视频文件浏览器 | **HUD `片库` 按钮** / **左手 `X` 或 Menu** / **`M` 或 `Tab`** |
| 滚动文件列表 | **Trigger 拖拽列表** / **摇杆 Thumbstick** / **鼠标滚轮** |
| 调节注视区域 FOV / 锐化强度 | **右摇杆 上/下 与 左/右** |
| 调节双眼注视环深度 | **左摇杆 上/下** / **`[` 与 `]`** |
| 快进 / 快退 ±10s | **左摇杆 左/右** / **`←` 与 `→`** |
| 切换 3D 投影模式（360° / VR180 SBS / 360° OU） | **右 Grip** / **`L`** |
| 播放 / 暂停 | **左手 `Y`** / **按下摇杆** / **`P`** |

---

## 未来展望（Outlook）

目前本仓库接入的开源超分模型（`4x-ClearRealityV1`、`RealPLKSR` 等）均针对**传统 2D 平面图像/视频**训练，并非专门为 VR 画面设计，因此仍存在三个固有局限：

1. **缺少双目一致性约束（`Binocular Consistency`）**：左右眼独立超分在高频纹理处可能生成微小差异，导致 VR 观感中出现“双目视觉竞争（`binocular rivalry`）”或轻微重影。
2. **退化分布不匹配**：`VR180`/`360°` 视频具有独特的 `Equirectangular` 投影拉伸、双鱼眼边缘像差，以及高角放大倍率下的 `H.265/HEVC` 特定压缩伪影。
3. **缺少时序连贯性（`Temporal Coherence`）**：单帧图像超分在低码率压缩片段上仍可能引入轻微的帧间细节跳动。

本项目希望作为一套开箱即用的**眼动追踪注视点采集、帧锁同步、双端推理与全景合成基座（foundation）**；如果未来社区或研究者能够针对 VR 画面退化分布，训练出**双目一致（`Stereo-Consistent`）、具备轻量时序建模（`Temporal / Recurrent VSR`）且适配端侧 `NPU` / `TensorRT`** 的专用 VR 超分模型，直接接入本基座即可获得远超通用 2D 模型的效果。

---

## License

本仓库代码不重新分发任何模型权重（`4x-ClearRealityV1`、`RealPLKSR`、`NomosUni`、`PiSA-SR`、`TAESD`、`Real-ESRGAN` 等）或第三方运行时（CUDA、cuDNN、TensorRT、ONNX Runtime、NVIDIA VFX、LiteRT、QNN）。所有第三方资产与运行时均受其各自上游 License 约束。
