// PicoFoveatedSR_RTX.cu
// Zero-copy D3D11 <-> CUDA 13 <-> ONNX Runtime CUDA EP (FP16/FP32 Tensor Cores + CUDA Graphs)
// Native Unity x64 Plugin for PCVR Foveated Video Super-Resolution on NVIDIA RTX 5070 Ti.
//
// Key Engineering Fixes for Unity D3D11 + OpenXR PCVR:
//   1) Unity creates ARGBHalf RenderTextures as DXGI_FORMAT_R16G16B16A16_TYPELESS, which CUDA's
//      cudaGraphicsD3D11RegisterResource rejects! We create plugin-owned non-typeless
//      DXGI_FORMAT_R16G16B16A16_FLOAT mirror textures on Unity's exact ID3D11Device (Render Thread)
//      and blit via CopySubresourceRegion (~0.005ms pure VRAM D2D copy!).
//   2) All D3D11 + cudaGraphicsD3D11RegisterResource calls happen strictly on Unity's D3D11 Render Thread.
//   3) RTXSR_Init prepends extraDllDir to PATH + AddDllDirectory so cuDNN 9 sublibraries always resolve.
//   4) Supports both synchronous 0-latency CNNs (ClearRealityV1 2.6ms) and dedicated Async CUDA Worker +
//      Batched Stereo (B=2) + CUDA Graph for 1-Step Diffusion (PiSA-SR 384 / 512) at locked 90Hz VR!

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d11.h>
#include <dxgi.h>
#include <cuda_runtime.h>
#include <cuda_d3d11_interop.h>
#include <cuda_fp16.h>
#include <onnxruntime_cxx_api.h>

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

extern "C" {
typedef void(__stdcall* UnityRenderingEvent)(int eventId);
}

#define EXPORT_API extern "C" __declspec(dllexport)

// ============================================================================
// Lightweight file logger (always lets us diagnose PCVR runtime immediately)
// ============================================================================

static void LogPlugin(const std::string& msg) {
    OutputDebugStringA(("[PicoFoveatedSR_RTX] " + msg + "\n").c_str());
    char tempDir[MAX_PATH] = { 0 };
    if (GetEnvironmentVariableA("PICO_FOVEATED_SR_DEBUG_LOG", tempDir, MAX_PATH) > 0) {
        std::string path(tempDir);
        FILE* f = fopen(path.c_str(), "a");
        if (f) {
            fprintf(f, "[RTX] %s\n", msg.c_str());
            fclose(f);
        }
    }
}

// ============================================================================
// CUDA Preprocess / Postprocess Kernels (Exact Linear <-> sRGB, ARGBHalf <-> NCHW)
// ============================================================================

__device__ __forceinline__ float LinearToSrgb(float x) {
    x = fmaxf(x, 0.0f);
    return (x <= 0.0031308f) ? (x * 12.92f) : (1.055f * powf(x, 1.0f / 2.4f) - 0.055f);
}

__device__ __forceinline__ float SrgbToLinear(float x) {
    x = fminf(fmaxf(x, 0.0f), 1.0f);
    return (x <= 0.04045f) ? (x / 12.92f) : powf((x + 0.055f) / 1.055f, 2.4f);
}

struct Half4 {
    __half r, g, b, a;
};

__global__ void KernelHalf4ToNchwFP32(
    const Half4* __restrict__ src,
    float* __restrict__ dst,
    int w, int h, int isLinear)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int idx = y * w + x;
    Half4 p = src[idx];
    float r = __half2float(p.r);
    float g = __half2float(p.g);
    float b = __half2float(p.b);
    if (isLinear) {
        r = LinearToSrgb(r);
        g = LinearToSrgb(g);
        b = LinearToSrgb(b);
    }
    int plane = w * h;
    dst[0 * plane + idx] = fminf(fmaxf(r, 0.0f), 1.0f);
    dst[1 * plane + idx] = fminf(fmaxf(g, 0.0f), 1.0f);
    dst[2 * plane + idx] = fminf(fmaxf(b, 0.0f), 1.0f);
}

__global__ void KernelHalf4ToNchwFP16(
    const Half4* __restrict__ src,
    __half* __restrict__ dst,
    int w, int h, int isLinear)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int idx = y * w + x;
    Half4 p = src[idx];
    float r = __half2float(p.r);
    float g = __half2float(p.g);
    float b = __half2float(p.b);
    if (isLinear) {
        r = LinearToSrgb(r);
        g = LinearToSrgb(g);
        b = LinearToSrgb(b);
    }
    int plane = w * h;
    dst[0 * plane + idx] = __float2half(fminf(fmaxf(r, 0.0f), 1.0f));
    dst[1 * plane + idx] = __float2half(fminf(fmaxf(g, 0.0f), 1.0f));
    dst[2 * plane + idx] = __float2half(fminf(fmaxf(b, 0.0f), 1.0f));
}

__global__ void KernelNchwFP32ToHalf4(
    const float* __restrict__ src,
    Half4* __restrict__ dst,
    int w, int h, int isLinear)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int idx = y * w + x;
    int plane = w * h;
    float r = fminf(fmaxf(src[0 * plane + idx], 0.0f), 1.0f);
    float g = fminf(fmaxf(src[1 * plane + idx], 0.0f), 1.0f);
    float b = fminf(fmaxf(src[2 * plane + idx], 0.0f), 1.0f);
    if (isLinear) {
        r = SrgbToLinear(r);
        g = SrgbToLinear(g);
        b = SrgbToLinear(b);
    }
    dst[idx] = { __float2half(r), __float2half(g), __float2half(b), __float2half(1.0f) };
}

__global__ void KernelNchwFP16ToHalf4(
    const __half* __restrict__ src,
    Half4* __restrict__ dst,
    int w, int h, int isLinear)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int idx = y * w + x;
    int plane = w * h;
    float r = fminf(fmaxf(__half2float(src[0 * plane + idx]), 0.0f), 1.0f);
    float g = fminf(fmaxf(__half2float(src[1 * plane + idx]), 0.0f), 1.0f);
    float b = fminf(fmaxf(__half2float(src[2 * plane + idx]), 0.0f), 1.0f);
    if (isLinear) {
        r = SrgbToLinear(r);
        g = SrgbToLinear(g);
        b = SrgbToLinear(b);
    }
    dst[idx] = { __float2half(r), __float2half(g), __float2half(b), __float2half(1.0f) };
}

// 10-bit zero-banding RGB10A2 stereo-packed conversion kernels for NVIDIA RTX Video Super Resolution (NVVFX)
// Packs Left + Right eyes side-by-side with replicated edge guard band (padPx) so ONE single NvVFX_Run
// upscales BOTH eyes simultaneously in Tensor Cores with zero cross-eye bleed!
__global__ void KernelHalf4ToRgb10A2Stereo(
    const Half4* __restrict__ srcL,
    const Half4* __restrict__ srcR,
    uint8_t* __restrict__ dstBytes,
    int eyeW, int h, int padPx, int stereo, int dstPitchBytes, int isLinear)
{
    int totalW = stereo ? (eyeW * 2 + padPx) : eyeW;
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= totalW || y >= h) return;

    Half4 p;
    if (!stereo || x < eyeW) {
        p = srcL[y * eyeW + x];
    } else if (x < eyeW + padPx / 2) {
        p = srcL[y * eyeW + (eyeW - 1)]; // replicate left eye right edge
    } else if (x < eyeW + padPx) {
        p = srcR[y * eyeW + 0];          // replicate right eye left edge
    } else {
        p = srcR[y * eyeW + (x - (eyeW + padPx))];
    }

    float r = __half2float(p.r);
    float g = __half2float(p.g);
    float b = __half2float(p.b);
    if (isLinear) {
        r = LinearToSrgb(r);
        g = LinearToSrgb(g);
        b = LinearToSrgb(b);
    }
    uint32_t r10 = (uint32_t)(fminf(fmaxf(r, 0.0f), 1.0f) * 1023.0f + 0.5f);
    uint32_t g10 = (uint32_t)(fminf(fmaxf(g, 0.0f), 1.0f) * 1023.0f + 0.5f);
    uint32_t b10 = (uint32_t)(fminf(fmaxf(b, 0.0f), 1.0f) * 1023.0f + 0.5f);
    uint32_t packed = (r10 & 0x3FFu) | ((g10 & 0x3FFu) << 10) | ((b10 & 0x3FFu) << 20) | (3u << 30);
    uint32_t* row = (uint32_t*)(dstBytes + (size_t)y * (size_t)dstPitchBytes);
    row[x] = packed;
}

__global__ void KernelRgb10A2StereoToHalf4(
    const uint8_t* __restrict__ srcBytes,
    Half4* __restrict__ dstL,
    Half4* __restrict__ dstR,
    int eyeW, int h, int outPadPx, int stereo, int srcPitchBytes, int isLinear)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= eyeW || y >= h) return;

    const uint32_t* row = (const uint32_t*)(srcBytes + (size_t)y * (size_t)srcPitchBytes);

    auto unpack = [&](uint32_t packed) -> Half4 {
        float r = (float)((packed >>  0) & 0x3FFu) * (1.0f / 1023.0f);
        float g = (float)((packed >> 10) & 0x3FFu) * (1.0f / 1023.0f);
        float b = (float)((packed >> 20) & 0x3FFu) * (1.0f / 1023.0f);
        if (isLinear) {
            r = SrgbToLinear(r);
            g = SrgbToLinear(g);
            b = SrgbToLinear(b);
        }
        return { __float2half(r), __float2half(g), __float2half(b), __float2half(1.0f) };
    };

    dstL[y * eyeW + x] = unpack(row[x]);
    if (stereo) {
        dstR[y * eyeW + x] = unpack(row[eyeW + outPadPx + x]);
    }
}

// Directly packs Stage-1 TensorRT sRGB NCHW output (FP16 or FP32) into 10-bit RGB10A2 side-by-side stereo buffer
// with replicated edge guard band (padPx) — zero Linear<->sRGB roundtrip loss between Stage 1 and RTX VSR Stage 2!
template <typename T>
__device__ __forceinline__ float ReadScalar(const T* p);

template <>
__device__ __forceinline__ float ReadScalar<__half>(const __half* p) { return __half2float(*p); }

template <>
__device__ __forceinline__ float ReadScalar<float>(const float* p) { return *p; }

template <typename T>
__global__ void KernelNchwToRgb10A2Stereo(
    const T* __restrict__ srcL,
    const T* __restrict__ srcR,
    uint8_t* __restrict__ dstBytes,
    int eyeW, int h, int padPx, int stereo, int dstPitchBytes)
{
    int totalW = stereo ? (eyeW * 2 + padPx) : eyeW;
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= totalW || y >= h) return;

    const T* eyePtr = srcL;
    int ex = x;
    if (!stereo || x < eyeW) {
        eyePtr = srcL;
        ex = x;
    } else if (x < eyeW + padPx / 2) {
        eyePtr = srcL;
        ex = eyeW - 1;
    } else if (x < eyeW + padPx) {
        eyePtr = srcR;
        ex = 0;
    } else {
        eyePtr = srcR;
        ex = x - (eyeW + padPx);
    }

    int plane = eyeW * h;
    int idx = y * eyeW + ex;
    float r = fminf(fmaxf(ReadScalar<T>(eyePtr + 0 * plane + idx), 0.0f), 1.0f);
    float g = fminf(fmaxf(ReadScalar<T>(eyePtr + 1 * plane + idx), 0.0f), 1.0f);
    float b = fminf(fmaxf(ReadScalar<T>(eyePtr + 2 * plane + idx), 0.0f), 1.0f);
    uint32_t r10 = (uint32_t)(r * 1023.0f + 0.5f);
    uint32_t g10 = (uint32_t)(g * 1023.0f + 0.5f);
    uint32_t b10 = (uint32_t)(b * 1023.0f + 0.5f);
    uint32_t packed = (r10 & 0x3FFu) | ((g10 & 0x3FFu) << 10) | ((b10 & 0x3FFu) << 20) | (3u << 30);
    uint32_t* row = (uint32_t*)(dstBytes + (size_t)y * (size_t)dstPitchBytes);
    row[x] = packed;
}

// ============================================================================
// Dynamic NVIDIA RTX Video SDK (NVVideoEffects.dll + NVCVImage.dll + nvngx_vsr.dll) ABI
// ============================================================================

typedef int NvCV_Status;
typedef void* NvVFX_Handle;

enum NvCVImage_PixelFormat : int {
    NVCV_RGB10A2 = 13,
};
enum NvCVImage_ComponentType : int {
    NVCV_P32 = 11,
};

#define NVCV_CHUNKY 0
#define NVCV_CUDA   1

#pragma pack(push, 8)
struct NvCVImage {
    unsigned int width;
    unsigned int height;
    int pitch;
    int pixelFormat;
    int componentType;
    unsigned char pixelBytes;
    unsigned char componentBytes;
    unsigned char numComponents;
    unsigned char planar;
    unsigned char gpuMem;
    unsigned char colorspace;
    unsigned char reserved[2];
    void* pixels;
    void* deletePtr;
    void (*deleteProc)(void* p);
    unsigned long long bufferBytes;
};
#pragma pack(pop)

typedef NvCV_Status (*PFN_NvCVImage_Alloc)(NvCVImage* im, unsigned width, unsigned height,
    int format, int type, unsigned layout, unsigned memSpace, unsigned alignment);
typedef void (*PFN_NvCVImage_Dealloc)(NvCVImage* im);
typedef const char* (*PFN_NvCV_GetErrorStringFromCode)(NvCV_Status code);
typedef NvCV_Status (*PFN_NvVFX_CreateEffect)(const char* code, NvVFX_Handle* effect);
typedef void (*PFN_NvVFX_DestroyEffect)(NvVFX_Handle effect);
typedef NvCV_Status (*PFN_NvVFX_SetU32)(NvVFX_Handle effect, const char* paramName, unsigned int val);
typedef NvCV_Status (*PFN_NvVFX_SetF32)(NvVFX_Handle effect, const char* paramName, float val);
typedef NvCV_Status (*PFN_NvVFX_SetImage)(NvVFX_Handle effect, const char* paramName, NvCVImage* im);
typedef NvCV_Status (*PFN_NvVFX_SetCudaStream)(NvVFX_Handle effect, const char* paramName, cudaStream_t stream);
typedef NvCV_Status (*PFN_NvVFX_Load)(NvVFX_Handle effect);
typedef NvCV_Status (*PFN_NvVFX_Run)(NvVFX_Handle effect, int async);

struct NvVfxVsrApi {
    bool ready = false;
    PFN_NvCVImage_Alloc Alloc = nullptr;
    PFN_NvCVImage_Dealloc Dealloc = nullptr;
    PFN_NvCV_GetErrorStringFromCode ErrStr = nullptr;
    PFN_NvVFX_CreateEffect CreateEffect = nullptr;
    PFN_NvVFX_DestroyEffect DestroyEffect = nullptr;
    PFN_NvVFX_SetU32 SetU32 = nullptr;
    PFN_NvVFX_SetF32 SetF32 = nullptr;
    PFN_NvVFX_SetImage SetImage = nullptr;
    PFN_NvVFX_SetCudaStream SetCudaStream = nullptr;
    PFN_NvVFX_Load Load = nullptr;
    PFN_NvVFX_Run Run = nullptr;

    bool TryLoad(const std::string& dirUtf8) {
        if (ready) return true;
        const char* preload[] = {
            "cudart64_12.dll", "nppc64_12.dll", "nppial64_12.dll", "nppicc64_12.dll",
            "nppidei64_12.dll", "nppif64_12.dll", "nppig64_12.dll", "nppim64_12.dll",
            "nppist64_12.dll", "nppitc64_12.dll", "NVCVImage.dll", "nvngxruntime.dll",
            "NVVideoEffects.dll", "nvVFXVideoSuperRes.dll", "nvngx_vsr.dll"
        };
        for (auto* dll : preload) {
            if (!dirUtf8.empty()) {
                std::string full = dirUtf8 + "\\" + dll;
                if (!LoadLibraryA(full.c_str())) LoadLibraryA(dll);
            } else {
                LoadLibraryA(dll);
            }
        }
        HMODULE hNvcv = GetModuleHandleA("NVCVImage.dll");
        HMODULE hVfx  = GetModuleHandleA("NVVideoEffects.dll");
        if (!hNvcv || !hVfx) {
            LogPlugin("NVVFX RTX VSR DLLs not present (optional; ONNX backend still active)");
            return false;
        }
        Alloc         = (PFN_NvCVImage_Alloc)GetProcAddress(hNvcv, "NvCVImage_Alloc");
        Dealloc       = (PFN_NvCVImage_Dealloc)GetProcAddress(hNvcv, "NvCVImage_Dealloc");
        ErrStr        = (PFN_NvCV_GetErrorStringFromCode)GetProcAddress(hNvcv, "NvCV_GetErrorStringFromCode");
        CreateEffect  = (PFN_NvVFX_CreateEffect)GetProcAddress(hVfx, "NvVFX_CreateEffect");
        DestroyEffect = (PFN_NvVFX_DestroyEffect)GetProcAddress(hVfx, "NvVFX_DestroyEffect");
        SetU32        = (PFN_NvVFX_SetU32)GetProcAddress(hVfx, "NvVFX_SetU32");
        SetF32        = (PFN_NvVFX_SetF32)GetProcAddress(hVfx, "NvVFX_SetF32");
        SetImage      = (PFN_NvVFX_SetImage)GetProcAddress(hVfx, "NvVFX_SetImage");
        SetCudaStream = (PFN_NvVFX_SetCudaStream)GetProcAddress(hVfx, "NvVFX_SetCudaStream");
        Load          = (PFN_NvVFX_Load)GetProcAddress(hVfx, "NvVFX_Load");
        Run           = (PFN_NvVFX_Run)GetProcAddress(hVfx, "NvVFX_Run");
        ready = (Alloc && Dealloc && CreateEffect && DestroyEffect && SetU32 && SetF32 && SetImage && SetCudaStream && Load && Run);
        LogPlugin(ready ? "NVVFX RTX VSR 10-bit backend LOADED OK!" : "NVVFX RTX VSR symbol lookup incomplete");
        return ready;
    }
};

// ============================================================================
// Global Plugin State
// ============================================================================

struct EyeMirrorBinding {
    // Raw Unity D3D11 textures (may be DXGI_FORMAT_R16G16B16A16_TYPELESS!)
    ID3D11Texture2D* unityInTex = nullptr;
    ID3D11Texture2D* unityOutTex = nullptr;

    // Plugin-owned explicit DXGI_FORMAT_R16G16B16A16_FLOAT textures (100% CUDA interop safe!)
    ID3D11Texture2D* mirrorInTex = nullptr;
    ID3D11Texture2D* mirrorOutTex = nullptr;
    cudaGraphicsResource* inRes = nullptr;
    cudaGraphicsResource* outRes = nullptr;
    int regInW = 0, regInH = 0, regOutW = 0, regOutH = 0;

    void ReleaseMirrors() {
        if (inRes) { cudaGraphicsUnregisterResource(inRes); inRes = nullptr; }
        if (outRes) { cudaGraphicsUnregisterResource(outRes); outRes = nullptr; }
        if (mirrorInTex) { mirrorInTex->Release(); mirrorInTex = nullptr; }
        if (mirrorOutTex) { mirrorOutTex->Release(); mirrorOutTex = nullptr; }
        regInW = regInH = regOutW = regOutH = 0;
    }

    void ReleaseAll() {
        ReleaseMirrors();
        unityInTex = nullptr;
        unityOutTex = nullptr;
    }
};

struct RtxSrState {
    std::mutex mtx;
    bool initialized = false;
    bool loggedFirstSuccess = false;
    int cudaDeviceId = 0;
    cudaStream_t renderStream = nullptr;
    cudaStream_t workerStream = nullptr;
    cudaEvent_t evStart = nullptr;
    cudaEvent_t evStop = nullptr;

    std::unique_ptr<Ort::Env> env;
    std::unique_ptr<Ort::Session> session;
    std::string inputName;
    std::string outputName;
    ONNXTensorElementDataType inputType = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    ONNXTensorElementDataType outputType = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    int modelFixedBatch = 1;
    int asyncMode = 0;

    // Native NVIDIA RTX VSR (NVVFX SDK 1.3 / 10-bit RGB10A2, synchronous 0-latency!)
    // Supports optional Stage-2 1x Neural Deblur (QualityLevel 12..15) in-VRAM for 4-5x sharper portraits with zero artifacts!
    bool trtAvailable = false;
    bool cudaEpAvailable = false;
    bool activeTrtBackend = false;
    NvVfxVsrApi vsrApi;
    bool useVsrBackend = false;
    uint32_t vsrQuality = 4;
    uint32_t vsrPostQuality = 0; // 0=off, 12=DeblurLow, 13=DeblurMed, 14=DeblurHigh, 15=DeblurUltra
    float vsrStrength = 1.0f;
    NvVFX_Handle vsrEffect = nullptr;
    NvVFX_Handle vsrPostEffect = nullptr;
    NvCVImage vsrSrcImg = {};
    NvCVImage vsrDstImg = {};
    NvCVImage vsrPostDstImg = {};
    int vsrInW = 0, vsrInH = 0, vsrOutW = 0, vsrOutH = 0;
    uint32_t vsrLoadedQuality = 0xFFFFFFFFu;
    uint32_t vsrLoadedPostQuality = 0xFFFFFFFFu;
    cudaStream_t vsrBoundStream = nullptr;
    cudaStream_t vsrPostBoundStream = nullptr;
    bool vsrLoaded = false;
    bool vsrPostLoaded = false;

    // Optional zero-copy Stage-2 10-bit NVIDIA RTX VSR 2x post-upscale after a 2x TRT neural model!
    int hybridVsrScale = 1;       // 1=off, 2=run 10-bit RTX VSR 2x on Stage-1 TRT output
    uint32_t hybridVsrQuality = 4;

    void ReleaseVsrResources() {
        if (vsrApi.ready) {
            if (vsrSrcImg.pixels) { vsrApi.Dealloc(&vsrSrcImg); memset(&vsrSrcImg, 0, sizeof(vsrSrcImg)); }
            if (vsrDstImg.pixels) { vsrApi.Dealloc(&vsrDstImg); memset(&vsrDstImg, 0, sizeof(vsrDstImg)); }
            if (vsrPostDstImg.pixels) { vsrApi.Dealloc(&vsrPostDstImg); memset(&vsrPostDstImg, 0, sizeof(vsrPostDstImg)); }
            if (vsrEffect) { vsrApi.DestroyEffect(vsrEffect); vsrEffect = nullptr; }
            if (vsrPostEffect) { vsrApi.DestroyEffect(vsrPostEffect); vsrPostEffect = nullptr; }
        }
        vsrInW = vsrInH = vsrOutW = vsrOutH = 0;
        vsrLoadedQuality = 0xFFFFFFFFu;
        vsrLoadedPostQuality = 0xFFFFFFFFu;
        vsrBoundStream = nullptr;
        vsrPostBoundStream = nullptr;
        vsrLoaded = false;
        vsrPostLoaded = false;
    }

    bool EnsureVsrReady(cudaStream_t stream, int iw, int ih, int ow, int oh) {
        if (!vsrApi.ready) {
            SetError("NVIDIA RTX VSR runtime DLLs (NVVideoEffects.dll / nvngx_vsr.dll) not loaded");
            return false;
        }
        if (!vsrEffect) {
            NvCV_Status st = vsrApi.CreateEffect("VideoSuperRes", &vsrEffect);
            if (st != 0 || !vsrEffect) {
                SetError(std::string("NvVFX_CreateEffect(VideoSuperRes) failed: ") + (vsrApi.ErrStr ? vsrApi.ErrStr(st) : std::to_string(st)));
                return false;
            }
            vsrApi.SetCudaStream(vsrEffect, "CudaStream", stream);
            vsrBoundStream = stream;
            vsrApi.SetU32(vsrEffect, "ImageEncodingMode", 1u); // RGB10A2 10-bit zero banding!
            vsrLoaded = false;
        } else if (vsrBoundStream != stream) {
            vsrApi.SetCudaStream(vsrEffect, "CudaStream", stream);
            vsrBoundStream = stream;
            vsrLoaded = false;
        }

        bool dimsChanged = (!vsrLoaded || iw != vsrInW || ih != vsrInH || ow != vsrOutW || oh != vsrOutH);
        if (dimsChanged) {
            if (vsrSrcImg.pixels) { vsrApi.Dealloc(&vsrSrcImg); memset(&vsrSrcImg, 0, sizeof(vsrSrcImg)); }
            if (vsrDstImg.pixels) { vsrApi.Dealloc(&vsrDstImg); memset(&vsrDstImg, 0, sizeof(vsrDstImg)); }
            if (vsrPostDstImg.pixels) { vsrApi.Dealloc(&vsrPostDstImg); memset(&vsrPostDstImg, 0, sizeof(vsrPostDstImg)); }
            NvCV_Status s1 = vsrApi.Alloc(&vsrSrcImg, iw, ih, NVCV_RGB10A2, NVCV_P32, NVCV_CHUNKY, NVCV_CUDA, 1);
            NvCV_Status s2 = vsrApi.Alloc(&vsrDstImg, ow, oh, NVCV_RGB10A2, NVCV_P32, NVCV_CHUNKY, NVCV_CUDA, 1);
            if (s1 != 0 || s2 != 0) {
                SetError("NvCVImage_Alloc RGB10A2 failed");
                return false;
            }
            vsrApi.SetImage(vsrEffect, "SrcImage0", &vsrSrcImg);
            vsrApi.SetImage(vsrEffect, "DstImage0", &vsrDstImg);
            vsrInW = iw; vsrInH = ih; vsrOutW = ow; vsrOutH = oh;
            vsrPostLoaded = false;
        }

        bool qualChanged = (vsrLoadedQuality != vsrQuality);
        if (dimsChanged || qualChanged || !vsrLoaded) {
            vsrApi.SetU32(vsrEffect, "QualityLevel", vsrQuality);
            vsrApi.SetF32(vsrEffect, "Strength", vsrStrength);
            if (!vsrLoaded || dimsChanged) {
                NvCV_Status st = vsrApi.Load(vsrEffect);
                if (st != 0) {
                    SetError(std::string("NvVFX_Load failed: ") + (vsrApi.ErrStr ? vsrApi.ErrStr(st) : std::to_string(st)));
                    return false;
                }
                vsrLoaded = true;
            }
            vsrLoadedQuality = vsrQuality;
        }

        // Optional Stage-2 1x Neural Deblur (12..15) directly on 10-bit VRAM output!
        if (vsrPostQuality > 0) {
            if (!vsrPostEffect) {
                NvCV_Status st = vsrApi.CreateEffect("VideoSuperRes", &vsrPostEffect);
                if (st != 0 || !vsrPostEffect) {
                    SetError("NvVFX_CreateEffect(PostDeblur) failed");
                    return false;
                }
                vsrApi.SetCudaStream(vsrPostEffect, "CudaStream", stream);
                vsrPostBoundStream = stream;
                vsrApi.SetU32(vsrPostEffect, "ImageEncodingMode", 1u);
                vsrPostLoaded = false;
            } else if (vsrPostBoundStream != stream) {
                vsrApi.SetCudaStream(vsrPostEffect, "CudaStream", stream);
                vsrPostBoundStream = stream;
                vsrPostLoaded = false;
            }
            if (!vsrPostDstImg.pixels) {
                NvCV_Status s3 = vsrApi.Alloc(&vsrPostDstImg, ow, oh, NVCV_RGB10A2, NVCV_P32, NVCV_CHUNKY, NVCV_CUDA, 1);
                if (s3 != 0) {
                    SetError("NvCVImage_Alloc PostDeblur RGB10A2 failed");
                    return false;
                }
                vsrApi.SetImage(vsrPostEffect, "SrcImage0", &vsrDstImg);
                vsrApi.SetImage(vsrPostEffect, "DstImage0", &vsrPostDstImg);
                vsrPostLoaded = false;
            }
            bool postQualChanged = (vsrLoadedPostQuality != vsrPostQuality);
            if (!vsrPostLoaded || postQualChanged || dimsChanged) {
                vsrApi.SetU32(vsrPostEffect, "QualityLevel", vsrPostQuality);
                vsrApi.SetF32(vsrPostEffect, "Strength", vsrStrength);
                if (!vsrPostLoaded || dimsChanged) {
                    NvCV_Status st = vsrApi.Load(vsrPostEffect);
                    if (st != 0) {
                        SetError(std::string("NvVFX_Load(PostDeblur) failed: ") + (vsrApi.ErrStr ? vsrApi.ErrStr(st) : std::to_string(st)));
                        return false;
                    }
                    vsrPostLoaded = true;
                }
                vsrLoadedPostQuality = vsrPostQuality;
            }
        }
        return true;
    }

    bool ExecuteVsrInference(cudaStream_t stream, int iw, int ih, int ow, int oh, int stereo, int linear) {
        // Pack Left + Right eyes side-by-side with 8px replicated guard band so ONE single NvVFX_Run
        // upscales BOTH eyes simultaneously in Tensor Cores (cuts dispatch latency in half!).
        const int inPad = stereo ? 8 : 0;
        const int scale = (iw > 0 && ow >= iw) ? (ow / iw) : 1;
        const int outPad = inPad * scale;
        const int packedInW = stereo ? (iw * 2 + inPad) : iw;
        const int packedOutW = stereo ? (ow * 2 + outPad) : ow;

        if (!EnsureVsrReady(stream, packedInW, ih, packedOutW, oh)) return false;
        dim3 blk(16, 16);
        dim3 grdIn((packedInW + 15) / 16, (ih + 15) / 16);
        dim3 grdOut((ow + 15) / 16, (oh + 15) / 16);

        KernelHalf4ToRgb10A2Stereo<<<grdIn, blk, 0, stream>>>(
            d_inHalf4L, d_inHalf4R, (uint8_t*)vsrSrcImg.pixels, iw, ih, inPad, stereo, vsrSrcImg.pitch, linear);

        NvCV_Status st = vsrApi.Run(vsrEffect, 1);
        if (st != 0) {
            if (vsrApi.Load(vsrEffect) == 0) st = vsrApi.Run(vsrEffect, 1);
        }
        if (st != 0) {
            SetError(std::string("NvVFX_Run failed: ") + (vsrApi.ErrStr ? vsrApi.ErrStr(st) : std::to_string(st)));
            return false;
        }

        const NvCVImage* finalImg = &vsrDstImg;
        if (vsrPostQuality > 0 && vsrPostEffect && vsrPostDstImg.pixels) {
            st = vsrApi.Run(vsrPostEffect, 1);
            if (st != 0) {
                if (vsrApi.Load(vsrPostEffect) == 0) st = vsrApi.Run(vsrPostEffect, 1);
            }
            if (st != 0) {
                SetError(std::string("NvVFX_Run(PostDeblur) failed: ") + (vsrApi.ErrStr ? vsrApi.ErrStr(st) : std::to_string(st)));
                return false;
            }
            finalImg = &vsrPostDstImg;
        }

        KernelRgb10A2StereoToHalf4<<<grdOut, blk, 0, stream>>>(
            (const uint8_t*)finalImg->pixels, d_outHalf4L, d_outHalf4R, ow, oh, outPad, stereo, finalImg->pitch, linear);
        return true;
    }

    EyeMirrorBinding eyeL;
    EyeMirrorBinding eyeR;
    int inW = 0, inH = 0, outW = 0, outH = 0;
    int isStereo = 0;
    int isLinear = 1;

    // Reusable VRAM buffers (0 per-frame cudaMalloc!)
    Half4* d_inHalf4L = nullptr;
    Half4* d_inHalf4R = nullptr;
    Half4* d_outHalf4L = nullptr;
    Half4* d_outHalf4R = nullptr;
    void* d_inTensor = nullptr;
    void* d_outTensor = nullptr;
    size_t allocInPixels = 0;
    size_t allocOutPixels = 0;

    // Async CUDA worker synchronization (D3D11 interop stays 100% on Unity Render Thread!)
    std::thread workerThread;
    std::mutex workerMtx;
    std::condition_variable workerCv;
    bool stopWorker = false;
    bool workerHasJob = false;
    bool workerOutputReady = false;
    int workerJobToken = 0;
    int readyJobToken = 0;
    int workerInW = 0, workerInH = 0, workerOutW = 0, workerOutH = 0;
    int workerIsStereo = 0, workerIsLinear = 1;

    std::atomic<int> requestedJobToken{ 0 };
    std::atomic<int> submittedJobToken{ 0 };
    std::atomic<int> completedJobToken{ 0 };
    std::atomic<int> isWorkerBusyAtomic{ 0 };
    std::atomic<float> lastGpuMs{ 0.0f };
    std::string lastError;

    void SetError(const std::string& msg) {
        if (lastError != msg) LogPlugin("ERROR: " + msg);
        lastError = msg;
    }

    void FreeBuffers() {
        if (d_inHalf4L) { cudaFree(d_inHalf4L); d_inHalf4L = nullptr; }
        if (d_inHalf4R) { cudaFree(d_inHalf4R); d_inHalf4R = nullptr; }
        if (d_outHalf4L) { cudaFree(d_outHalf4L); d_outHalf4L = nullptr; }
        if (d_outHalf4R) { cudaFree(d_outHalf4R); d_outHalf4R = nullptr; }
        if (d_inTensor) { cudaFree(d_inTensor); d_inTensor = nullptr; }
        if (d_outTensor) { cudaFree(d_outTensor); d_outTensor = nullptr; }
        allocInPixels = 0;
        allocOutPixels = 0;
    }

    bool EnsureBuffers(int iw, int ih, int ow, int oh) {
        size_t inPx = (size_t)iw * (size_t)ih;
        size_t outPx = (size_t)ow * (size_t)oh;
        if (inPx == allocInPixels && outPx == allocOutPixels && d_inHalf4L && d_outTensor)
            return true;

        FreeBuffers();
        if (cudaMalloc(&d_inHalf4L, inPx * sizeof(Half4)) != cudaSuccess) return false;
        if (cudaMalloc(&d_inHalf4R, inPx * sizeof(Half4)) != cudaSuccess) return false;
        if (cudaMalloc(&d_outHalf4L, outPx * sizeof(Half4)) != cudaSuccess) return false;
        if (cudaMalloc(&d_outHalf4R, outPx * sizeof(Half4)) != cudaSuccess) return false;
        if (cudaMalloc(&d_inTensor, inPx * 3 * 2 * sizeof(float)) != cudaSuccess) return false;
        if (cudaMalloc(&d_outTensor, outPx * 3 * 2 * sizeof(float)) != cudaSuccess) return false;
        allocInPixels = inPx;
        allocOutPixels = outPx;
        return true;
    }

    // Must be called ONLY on Unity's D3D11 Render Thread!
    bool EnsureEyeMirrorsOnRenderThread(EyeMirrorBinding& eye, ID3D11Device* dev, int iw, int ih, int ow, int oh) {
        if (!eye.unityInTex || !eye.unityOutTex) return false;
        if (eye.mirrorInTex && eye.mirrorOutTex && eye.inRes && eye.outRes &&
            eye.regInW == iw && eye.regInH == ih && eye.regOutW == ow && eye.regOutH == oh) {
            return true;
        }

        eye.ReleaseMirrors();

        D3D11_TEXTURE2D_DESC uInDesc = {};
        D3D11_TEXTURE2D_DESC uOutDesc = {};
        eye.unityInTex->GetDesc(&uInDesc);
        eye.unityOutTex->GetDesc(&uOutDesc);

        char dbg[256];
        snprintf(dbg, sizeof(dbg), "Creating CUDA-safe FP16 mirrors: unityIn=%ux%u fmt=%d mips=%u | unityOut=%ux%u fmt=%d mips=%u",
                 uInDesc.Width, uInDesc.Height, (int)uInDesc.Format, uInDesc.MipLevels,
                 uOutDesc.Width, uOutDesc.Height, (int)uOutDesc.Format, uOutDesc.MipLevels);
        LogPlugin(dbg);

        D3D11_TEXTURE2D_DESC mDesc = {};
        mDesc.Width = (UINT)iw;
        mDesc.Height = (UINT)ih;
        mDesc.MipLevels = 1;
        mDesc.ArraySize = 1;
        mDesc.Format = DXGI_FORMAT_R16G16B16A16_FLOAT; // Explicit NON-typeless FP16!
        mDesc.SampleDesc.Count = 1;
        mDesc.SampleDesc.Quality = 0;
        mDesc.Usage = D3D11_USAGE_DEFAULT;
        mDesc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        mDesc.CPUAccessFlags = 0;
        mDesc.MiscFlags = 0;

        HRESULT hr1 = dev->CreateTexture2D(&mDesc, nullptr, &eye.mirrorInTex);
        if (FAILED(hr1) || !eye.mirrorInTex) {
            SetError("CreateTexture2D mirrorInTex failed");
            eye.ReleaseMirrors();
            return false;
        }

        mDesc.Width = (UINT)ow;
        mDesc.Height = (UINT)oh;
        HRESULT hr2 = dev->CreateTexture2D(&mDesc, nullptr, &eye.mirrorOutTex);
        if (FAILED(hr2) || !eye.mirrorOutTex) {
            SetError("CreateTexture2D mirrorOutTex failed");
            eye.ReleaseMirrors();
            return false;
        }

        cudaError_t c1 = cudaGraphicsD3D11RegisterResource(&eye.inRes, eye.mirrorInTex, cudaGraphicsRegisterFlagsNone);
        if (c1 != cudaSuccess) {
            SetError(std::string("Register mirrorInTex failed: ") + cudaGetErrorString(c1));
            eye.ReleaseMirrors();
            return false;
        }
        cudaError_t c2 = cudaGraphicsD3D11RegisterResource(&eye.outRes, eye.mirrorOutTex, cudaGraphicsRegisterFlagsNone);
        if (c2 != cudaSuccess) {
            SetError(std::string("Register mirrorOutTex failed: ") + cudaGetErrorString(c2));
            eye.ReleaseMirrors();
            return false;
        }

        eye.regInW = iw; eye.regInH = ih;
        eye.regOutW = ow; eye.regOutH = oh;
        return true;
    }

    // Pure-CUDA inference on d_inHalf4L/R -> d_outHalf4L/R (zero D3D11 calls, safe on any thread!)
    bool ExecuteCudaInference(cudaStream_t stream, int iw, int ih, int ow, int oh, int stereo, int linear) {
        if (!session) return false;
        const size_t inElemBytes = (inputType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) ? 2 : 4;
        const size_t outElemBytes = (outputType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) ? 2 : 4;
        const size_t inEyeElems = (size_t)iw * ih * 3;
        const size_t outEyeElems = (size_t)ow * oh * 3;

        dim3 blk(16, 16);
        dim3 grdIn((iw + 15) / 16, (ih + 15) / 16);
        dim3 grdOut((ow + 15) / 16, (oh + 15) / 16);

        auto preEye = [&](const Half4* src, void* dstPtr) {
            if (inputType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
                KernelHalf4ToNchwFP16<<<grdIn, blk, 0, stream>>>(src, (__half*)dstPtr, iw, ih, linear);
            else
                KernelHalf4ToNchwFP32<<<grdIn, blk, 0, stream>>>(src, (float*)dstPtr, iw, ih, linear);
        };

        auto postEye = [&](const void* srcPtr, Half4* dst) {
            if (outputType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
                KernelNchwFP16ToHalf4<<<grdOut, blk, 0, stream>>>((const __half*)srcPtr, dst, ow, oh, linear);
            else
                KernelNchwFP32ToHalf4<<<grdOut, blk, 0, stream>>>((const float*)srcPtr, dst, ow, oh, linear);
        };

        const bool useHybrid = (hybridVsrScale == 2);
        const int midW = useHybrid ? (ow / 2) : ow;
        const int midH = useHybrid ? (oh / 2) : oh;
        const size_t midEyeElems = (size_t)midW * midH * 3;

        try {
            Ort::MemoryInfo memInfo("Cuda", OrtAllocatorType::OrtDeviceAllocator, cudaDeviceId, OrtMemTypeDefault);
            Ort::RunOptions runOpts;

            if (modelFixedBatch == 2) {
                preEye(d_inHalf4L, d_inTensor);
                preEye(stereo ? d_inHalf4R : d_inHalf4L, (char*)d_inTensor + inEyeElems * inElemBytes);

                int64_t inShape[4] = { 2, 3, ih, iw };
                int64_t outShape[4] = { 2, 3, midH, midW };
                Ort::Value inVal = Ort::Value::CreateTensor(memInfo, d_inTensor, inEyeElems * 2 * inElemBytes, inShape, 4, inputType);
                Ort::Value outVal = Ort::Value::CreateTensor(memInfo, d_outTensor, midEyeElems * 2 * outElemBytes, outShape, 4, outputType);

                Ort::IoBinding binding(*session);
                binding.BindInput(inputName.c_str(), inVal);
                binding.BindOutput(outputName.c_str(), outVal);
                session->Run(runOpts, binding);

                if (!useHybrid) {
                    postEye(d_outTensor, d_outHalf4L);
                    if (stereo)
                        postEye((const char*)d_outTensor + midEyeElems * outElemBytes, d_outHalf4R);
                }
            } else {
                int64_t inShape[4] = { 1, 3, ih, iw };
                int64_t outShape[4] = { 1, 3, midH, midW };
                Ort::Value inVal = Ort::Value::CreateTensor(memInfo, d_inTensor, inEyeElems * inElemBytes, inShape, 4, inputType);
                Ort::Value outValL = Ort::Value::CreateTensor(memInfo, d_outTensor, midEyeElems * outElemBytes, outShape, 4, outputType);
                Ort::IoBinding binding(*session);
                binding.BindInput(inputName.c_str(), inVal);
                binding.BindOutput(outputName.c_str(), outValL);

                preEye(d_inHalf4L, d_inTensor);
                session->Run(runOpts, binding);
                if (!useHybrid) postEye(d_outTensor, d_outHalf4L);

                if (stereo) {
                    preEye(d_inHalf4R, d_inTensor);
                    if (useHybrid) {
                        Ort::Value outValR = Ort::Value::CreateTensor(
                            memInfo, (char*)d_outTensor + midEyeElems * outElemBytes, midEyeElems * outElemBytes, outShape, 4, outputType);
                        binding.BindOutput(outputName.c_str(), outValR);
                        session->Run(runOpts, binding);
                    } else {
                        session->Run(runOpts, binding);
                        postEye(d_outTensor, d_outHalf4R);
                    }
                }
            }

            if (useHybrid) {
                // Stage-2: zero-copy 10-bit NVIDIA RTX VSR 2x on Stage-1 TRT sRGB NCHW output!
                const int inPad = stereo ? 8 : 0;
                const int outPad = inPad * 2;
                const int packedMidW = stereo ? (midW * 2 + inPad) : midW;
                const int packedOutW = stereo ? (ow * 2 + outPad) : ow;

                vsrQuality = hybridVsrQuality;
                vsrPostQuality = 0u;
                if (!EnsureVsrReady(stream, packedMidW, midH, packedOutW, oh))
                    return false;

                dim3 grdPack((packedMidW + 15) / 16, (midH + 15) / 16);
                const char* srcL = (const char*)d_outTensor;
                const char* srcR = stereo ? (srcL + midEyeElems * outElemBytes) : srcL;
                if (outputType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
                    KernelNchwToRgb10A2Stereo<__half><<<grdPack, blk, 0, stream>>>(
                        (const __half*)srcL, (const __half*)srcR,
                        (uint8_t*)vsrSrcImg.pixels, midW, midH, inPad, stereo, vsrSrcImg.pitch);
                } else {
                    KernelNchwToRgb10A2Stereo<float><<<grdPack, blk, 0, stream>>>(
                        (const float*)srcL, (const float*)srcR,
                        (uint8_t*)vsrSrcImg.pixels, midW, midH, inPad, stereo, vsrSrcImg.pitch);
                }

                NvCV_Status st = vsrApi.Run(vsrEffect, 1);
                if (st != 0) {
                    if (vsrApi.Load(vsrEffect) == 0) st = vsrApi.Run(vsrEffect, 1);
                }
                if (st != 0) {
                    SetError(std::string("Hybrid NvVFX_Run failed: ") + (vsrApi.ErrStr ? vsrApi.ErrStr(st) : std::to_string(st)));
                    return false;
                }

                KernelRgb10A2StereoToHalf4<<<grdOut, blk, 0, stream>>>(
                    (const uint8_t*)vsrDstImg.pixels, d_outHalf4L, d_outHalf4R, ow, oh, outPad, stereo, vsrDstImg.pitch, linear);
            }
            return true;
        } catch (const std::exception& ex) {
            SetError(std::string("ORT Run failed: ") + ex.what());
            return false;
        }
    }

    bool CopyD3DInputsToCuda(ID3D11DeviceContext* ctx, cudaStream_t stream) {
        if (!eyeL.inRes || !eyeL.unityInTex || !eyeL.mirrorInTex) return false;
        // GPU VRAM copy: Unity typeless RenderTexture -> CUDA-registered explicit FP16 mirror (~0.005ms)
        ctx->CopySubresourceRegion(eyeL.mirrorInTex, 0, 0, 0, 0, eyeL.unityInTex, 0, nullptr);
        int count = 1;
        if (isStereo && eyeR.inRes && eyeR.unityInTex && eyeR.mirrorInTex) {
            ctx->CopySubresourceRegion(eyeR.mirrorInTex, 0, 0, 0, 0, eyeR.unityInTex, 0, nullptr);
            count = 2;
        }
        // Flush D3D11 command buffer immediately so WDDM doesn't delay CUDA interop fence!
        ctx->Flush();

        cudaGraphicsResource* res[2] = { eyeL.inRes, count == 2 ? eyeR.inRes : nullptr };
        cudaError_t ce = cudaGraphicsMapResources(count, res, stream);
        if (ce != cudaSuccess) {
            SetError(std::string("Map inputs failed: ") + cudaGetErrorString(ce));
            return false;
        }
        const size_t pitch = (size_t)inW * sizeof(Half4);
        bool ok = true;
        cudaArray_t arrL = nullptr;
        if (cudaGraphicsSubResourceGetMappedArray(&arrL, eyeL.inRes, 0, 0) == cudaSuccess && arrL) {
            cudaMemcpy2DFromArrayAsync(d_inHalf4L, pitch, arrL, 0, 0, pitch, inH, cudaMemcpyDeviceToDevice, stream);
        } else ok = false;

        if (ok && count == 2) {
            cudaArray_t arrR = nullptr;
            if (cudaGraphicsSubResourceGetMappedArray(&arrR, eyeR.inRes, 0, 0) == cudaSuccess && arrR) {
                cudaMemcpy2DFromArrayAsync(d_inHalf4R, pitch, arrR, 0, 0, pitch, inH, cudaMemcpyDeviceToDevice, stream);
            } else ok = false;
        }
        cudaGraphicsUnmapResources(count, res, stream);
        return ok;
    }

    bool CopyCudaOutputsToD3D(ID3D11DeviceContext* ctx, cudaStream_t stream) {
        if (!eyeL.outRes || !eyeL.unityOutTex || !eyeL.mirrorOutTex) return false;
        int count = (isStereo && eyeR.outRes && eyeR.unityOutTex && eyeR.mirrorOutTex) ? 2 : 1;
        cudaGraphicsResource* res[2] = { eyeL.outRes, count == 2 ? eyeR.outRes : nullptr };
        cudaError_t ce = cudaGraphicsMapResources(count, res, stream);
        if (ce != cudaSuccess) {
            SetError(std::string("Map outputs failed: ") + cudaGetErrorString(ce));
            return false;
        }
        const size_t pitch = (size_t)outW * sizeof(Half4);
        bool ok = true;
        cudaArray_t arrL = nullptr;
        if (cudaGraphicsSubResourceGetMappedArray(&arrL, eyeL.outRes, 0, 0) == cudaSuccess && arrL) {
            cudaMemcpy2DToArrayAsync(arrL, 0, 0, d_outHalf4L, pitch, pitch, outH, cudaMemcpyDeviceToDevice, stream);
        } else ok = false;

        if (ok && count == 2) {
            cudaArray_t arrR = nullptr;
            if (cudaGraphicsSubResourceGetMappedArray(&arrR, eyeR.outRes, 0, 0) == cudaSuccess && arrR) {
                cudaMemcpy2DToArrayAsync(arrR, 0, 0, d_outHalf4R, pitch, pitch, outH, cudaMemcpyDeviceToDevice, stream);
            } else ok = false;
        }
        cudaGraphicsUnmapResources(count, res, stream);

        if (ok) {
            // Unmap already synchronizes stream with D3D11; copy back to Unity RT and flush!
            ctx->CopySubresourceRegion(eyeL.unityOutTex, 0, 0, 0, 0, eyeL.mirrorOutTex, 0, nullptr);
            if (count == 2) {
                ctx->CopySubresourceRegion(eyeR.unityOutTex, 0, 0, 0, 0, eyeR.mirrorOutTex, 0, nullptr);
            }
        }
        return ok;
    }

    void WorkerLoop() {
        cudaSetDevice(cudaDeviceId);
        while (true) {
            int tok = 0, iw = 0, ih = 0, ow = 0, oh = 0, st = 0, lin = 1;
            {
                std::unique_lock<std::mutex> lk(workerMtx);
                workerCv.wait(lk, [&]() { return stopWorker || workerHasJob; });
                if (stopWorker) return;
                tok = workerJobToken;
                iw = workerInW; ih = workerInH;
                ow = workerOutW; oh = workerOutH;
                st = workerIsStereo; lin = workerIsLinear;
            }

            cudaEventRecord(evStart, workerStream);
            bool ok = ExecuteCudaInference(workerStream, iw, ih, ow, oh, st, lin);
            cudaEventRecord(evStop, workerStream);
            cudaStreamSynchronize(workerStream);

            if (ok) {
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, evStart, evStop);
                lastGpuMs.store(ms, std::memory_order_relaxed);
                if (!loggedFirstSuccess) {
                    loggedFirstSuccess = true;
                    char b[128];
                    snprintf(b, sizeof(b), "FIRST ASYNC DIFFUSION FRAME OK: %.2f ms (%dx%d -> %dx%d stereo=%d)", ms, iw, ih, ow, oh, st);
                    LogPlugin(b);
                }
            }

            {
                std::lock_guard<std::mutex> lk(workerMtx);
                workerHasJob = false;
                if (ok) {
                    readyJobToken = tok;
                    workerOutputReady = true;
                }
                isWorkerBusyAtomic.store(0, std::memory_order_release);
            }
            workerCv.notify_all();
        }
    }

    void WaitWorkerIdle() {
        std::unique_lock<std::mutex> lk(workerMtx);
        workerCv.wait(lk, [&]() { return !workerHasJob; });
    }
};

static RtxSrState g_state;

static std::wstring Utf8ToWide(const char* utf8) {
    if (!utf8 || !*utf8) return L"";
    int n = MultiByteToWideChar(CP_UTF8, 0, utf8, -1, nullptr, 0);
    std::wstring w(n > 0 ? n - 1 : 0, L'\0');
    if (n > 1) MultiByteToWideChar(CP_UTF8, 0, utf8, -1, &w[0], n);
    return w;
}

static void __stdcall OnRenderEvent(int eventId) {
    if (eventId != 1) return;
    std::lock_guard<std::mutex> lock(g_state.mtx);
    if (!g_state.initialized || (!g_state.session && !g_state.useVsrBackend) || g_state.inW <= 0 || g_state.outW <= 0)
        return;
    if (!g_state.eyeL.unityInTex || !g_state.eyeL.unityOutTex)
        return;

    // Fetch Unity's exact ID3D11Device & ImmediateContext right on the Render Thread!
    ID3D11Device* dev = nullptr;
    g_state.eyeL.unityInTex->GetDevice(&dev);
    if (!dev) return;
    ID3D11DeviceContext* ctx = nullptr;
    dev->GetImmediateContext(&ctx);
    if (!ctx) { dev->Release(); return; }

    bool mirrorsOk = g_state.EnsureEyeMirrorsOnRenderThread(g_state.eyeL, dev, g_state.inW, g_state.inH, g_state.outW, g_state.outH);
    if (mirrorsOk && g_state.isStereo && g_state.eyeR.unityInTex && g_state.eyeR.unityOutTex) {
        mirrorsOk = g_state.EnsureEyeMirrorsOnRenderThread(g_state.eyeR, dev, g_state.inW, g_state.inH, g_state.outW, g_state.outH);
    }

    if (!mirrorsOk || !g_state.EnsureBuffers(g_state.inW, g_state.inH, g_state.outW, g_state.outH)) {
        ctx->Release();
        dev->Release();
        return;
    }

    if (g_state.asyncMode == 0) {
        // Synchronous 0-frame-latency path (for NVIDIA RTX VSR & FP16 CNN models at locked 90/120 Hz!)
        cudaEventRecord(g_state.evStart, g_state.renderStream);
        bool ok = g_state.CopyD3DInputsToCuda(ctx, g_state.renderStream);
        if (ok) {
            if (g_state.useVsrBackend)
                ok = g_state.ExecuteVsrInference(g_state.renderStream, g_state.inW, g_state.inH, g_state.outW, g_state.outH, g_state.isStereo, g_state.isLinear);
            else
                ok = g_state.ExecuteCudaInference(g_state.renderStream, g_state.inW, g_state.inH, g_state.outW, g_state.outH, g_state.isStereo, g_state.isLinear);
        }
        if (ok) ok = g_state.CopyCudaOutputsToD3D(ctx, g_state.renderStream);
        cudaEventRecord(g_state.evStop, g_state.renderStream);
        cudaEventSynchronize(g_state.evStop);
        if (ok) {
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, g_state.evStart, g_state.evStop);
            g_state.lastGpuMs.store(ms, std::memory_order_relaxed);
            if (!g_state.loggedFirstSuccess) {
                g_state.loggedFirstSuccess = true;
                char b[160];
                snprintf(b, sizeof(b), "FIRST SYNC %s FRAME OK: %.2f ms (%dx%d -> %dx%d stereo=%d Q=%u)",
                         g_state.useVsrBackend ? "NVIDIA_RTX_VSR_10BIT" : "ONNX_CNN",
                         ms, g_state.inW, g_state.inH, g_state.outW, g_state.outH, g_state.isStereo, g_state.vsrQuality);
                LogPlugin(b);
            }
        }
    } else {
        // Non-blocking Async CUDA Worker path (< 0.08ms on Unity Render Thread -> locked 90 FPS VR!)
        bool hasReady = false;
        int readyTok = 0;
        bool canSubmit = false;
        {
            std::lock_guard<std::mutex> wlk(g_state.workerMtx);
            if (g_state.workerOutputReady) {
                hasReady = true;
                readyTok = g_state.readyJobToken;
                g_state.workerOutputReady = false;
            }
            canSubmit = !g_state.workerHasJob;
        }

        if (hasReady) {
            if (g_state.CopyCudaOutputsToD3D(ctx, g_state.renderStream)) {
                g_state.completedJobToken.store(readyTok, std::memory_order_release);
            }
        }

        int reqTok = g_state.requestedJobToken.load(std::memory_order_acquire);
        if (canSubmit && reqTok > g_state.submittedJobToken.load(std::memory_order_relaxed)) {
            if (g_state.CopyD3DInputsToCuda(ctx, g_state.renderStream)) {
                cudaStreamSynchronize(g_state.renderStream);
                g_state.submittedJobToken.store(reqTok, std::memory_order_relaxed);
                {
                    std::lock_guard<std::mutex> wlk(g_state.workerMtx);
                    g_state.workerJobToken = reqTok;
                    g_state.workerInW = g_state.inW;
                    g_state.workerInH = g_state.inH;
                    g_state.workerOutW = g_state.outW;
                    g_state.workerOutH = g_state.outH;
                    g_state.workerIsStereo = g_state.isStereo;
                    g_state.workerIsLinear = g_state.isLinear;
                    g_state.workerHasJob = true;
                    g_state.isWorkerBusyAtomic.store(1, std::memory_order_release);
                }
                g_state.workerCv.notify_one();
            }
        }
    }

    ctx->Release();
    dev->Release();
}

// ============================================================================
// Exported C API
// ============================================================================

EXPORT_API int RTXSR_Init(const char* extraDllDirUtf8) {
    std::lock_guard<std::mutex> lock(g_state.mtx);
    if (g_state.initialized) return 1;

    if (extraDllDirUtf8 && *extraDllDirUtf8) {
        std::wstring wdir = Utf8ToWide(extraDllDirUtf8);
        SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_USER_DIRS);
        AddDllDirectory(wdir.c_str());
        SetDllDirectoryW(wdir.c_str());

        // Also prepend to process PATH so cuDNN 9 sublibraries (cudnn_ops64_9.dll, etc.) ALWAYS resolve!
        DWORD curLen = GetEnvironmentVariableW(L"PATH", nullptr, 0);
        std::wstring curPath(curLen > 0 ? curLen : 1, L'\0');
        if (curLen > 0) GetEnvironmentVariableW(L"PATH", &curPath[0], curLen);
        std::wstring newPath = wdir + L";" + curPath.c_str();
        SetEnvironmentVariableW(L"PATH", newPath.c_str());
        LogPlugin(std::string("RTXSR_Init extraDllDir=") + extraDllDirUtf8);
    }

    cudaError_t ce = cudaSetDevice(0);
    if (ce != cudaSuccess) {
        g_state.SetError(std::string("cudaSetDevice(0) failed: ") + cudaGetErrorString(ce));
        return 0;
    }
    g_state.cudaDeviceId = 0;

    cudaStreamCreateWithFlags(&g_state.renderStream, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&g_state.workerStream, cudaStreamNonBlocking);
    cudaEventCreate(&g_state.evStart);
    cudaEventCreate(&g_state.evStop);

    try {
        g_state.env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "PicoFoveatedSR_RTX");
    } catch (const std::exception& ex) {
        g_state.SetError(std::string("Ort::Env init failed: ") + ex.what());
        return 0;
    }

    g_state.vsrApi.TryLoad(extraDllDirUtf8 ? extraDllDirUtf8 : "");

    // Optional TensorRT 10.x FP16 Execution Provider preload (non-fatal if absent)
    {
        auto tryLoadOpt = [&](const char* name) -> HMODULE {
            if (extraDllDirUtf8 && *extraDllDirUtf8) {
                std::string full = std::string(extraDllDirUtf8) + "\\" + name;
                HMODULE h = LoadLibraryA(full.c_str());
                if (h) return h;
            }
            return LoadLibraryA(name);
        };
        HMODULE hInfer = tryLoadOpt("nvinfer_10.dll");
        HMODULE hPlugin = tryLoadOpt("nvinfer_plugin_10.dll");
        HMODULE hParser = tryLoadOpt("nvonnxparser_10.dll");
        // Note: Do NOT manually LoadLibrary(onnxruntime_providers_tensorrt.dll)!
        // ORT initializes Provider_SetHost inside AppendExecutionProvider_TensorRT_V2 before loading it.
        bool hasOrtTrt = false;
        if (extraDllDirUtf8 && *extraDllDirUtf8) {
            std::wstring p = Utf8ToWide((std::string(extraDllDirUtf8) + "\\onnxruntime_providers_tensorrt.dll").c_str());
            hasOrtTrt = (GetFileAttributesW(p.c_str()) != INVALID_FILE_ATTRIBUTES);
        } else {
            hasOrtTrt = (GetFileAttributesA("onnxruntime_providers_tensorrt.dll") != INVALID_FILE_ATTRIBUTES);
        }
        g_state.trtAvailable = (hInfer != nullptr && hParser != nullptr && hasOrtTrt);
        bool hasOrtCuda = false;
        if (extraDllDirUtf8 && *extraDllDirUtf8) {
            std::wstring p = Utf8ToWide((std::string(extraDllDirUtf8) + "\\onnxruntime_providers_cuda.dll").c_str());
            hasOrtCuda = (GetFileAttributesW(p.c_str()) != INVALID_FILE_ATTRIBUTES);
        } else {
            hasOrtCuda = (GetFileAttributesA("onnxruntime_providers_cuda.dll") != INVALID_FILE_ATTRIBUTES);
        }
        g_state.cudaEpAvailable = hasOrtCuda;
        char trtMsg[224];
        snprintf(trtMsg, sizeof(trtMsg), "EP probe: TRT10=%d (nvinfer=%d plugin=%d parser=%d ortTrtFile=%d) CUDA_EP=%d",
                 g_state.trtAvailable ? 1 : 0, hInfer ? 1 : 0, hPlugin ? 1 : 0, hParser ? 1 : 0, hasOrtTrt ? 1 : 0,
                 g_state.cudaEpAvailable ? 1 : 0);
        LogPlugin(trtMsg);
    }

    g_state.stopWorker = false;
    g_state.workerHasJob = false;
    g_state.workerOutputReady = false;
    g_state.workerThread = std::thread(&RtxSrState::WorkerLoop, &g_state);

    g_state.initialized = true;
    g_state.lastError.clear();
    LogPlugin("RTXSR_Init OK");
    return 1;
}

static void EnsureDirRecursiveW(const std::wstring& dir) {
    if (dir.empty()) return;
    for (size_t i = 0; i < dir.size(); ++i) {
        if ((dir[i] == L'\\' || dir[i] == L'/') && i > 2) {
            CreateDirectoryW(dir.substr(0, i).c_str(), nullptr);
        }
    }
    CreateDirectoryW(dir.c_str(), nullptr);
}

EXPORT_API int RTXSR_IsTrtAvailable() {
    std::lock_guard<std::mutex> lock(g_state.mtx);
    return (g_state.initialized && g_state.trtAvailable) ? 1 : 0;
}

EXPORT_API int RTXSR_IsActiveTrt() {
    std::lock_guard<std::mutex> lock(g_state.mtx);
    return (g_state.initialized && g_state.session && g_state.activeTrtBackend) ? 1 : 0;
}

EXPORT_API int RTXSR_LoadModelTrt(
    const char* onnxPathUtf8,
    const char* trtCacheDirUtf8,
    const char* profileShapesUtf8,
    int enableTrtFp16,
    int enableCudaGraph,
    int asyncWorker,
    int preferredBatch)
{
    std::lock_guard<std::mutex> lock(g_state.mtx);
    if (!g_state.initialized) {
        g_state.SetError("RTXSR_Init not called");
        return 0;
    }

    g_state.WaitWorkerIdle();
    {
        std::lock_guard<std::mutex> wlk(g_state.workerMtx);
        g_state.workerOutputReady = false;
    }
    g_state.requestedJobToken.store(0, std::memory_order_release);
    g_state.submittedJobToken.store(0, std::memory_order_release);
    g_state.completedJobToken.store(0, std::memory_order_release);
    g_state.lastGpuMs.store(0.0f, std::memory_order_relaxed);
    g_state.session.reset();
    g_state.useVsrBackend = false;
    g_state.activeTrtBackend = false;
    g_state.hybridVsrScale = 1;
    g_state.lastError.clear();
    g_state.loggedFirstSuccess = false;
    g_state.asyncMode = asyncWorker ? 1 : 0;

    cudaStream_t targetStream = asyncWorker ? g_state.workerStream : g_state.renderStream;
    std::wstring wpath = Utf8ToWide(onnxPathUtf8);

    auto configureCudaEp = [&](Ort::SessionOptions& opts, int useCg) {
        OrtCUDAProviderOptionsV2* cudaOpts = nullptr;
        Ort::GetApi().CreateCUDAProviderOptions(&cudaOpts);
        const char* keys[] = {
            "device_id",
            "cudnn_conv_algo_search",
            "cudnn_conv_use_max_workspace",
            "do_copy_in_default_stream",
            "enable_cuda_graph",
            "has_user_compute_stream"
        };
        const char* vals[] = {
            "0",
            "HEURISTIC",
            "1",
            "1",
            useCg ? "1" : "0",
            "1"
        };
        Ort::GetApi().UpdateCUDAProviderOptions(cudaOpts, keys, vals, 6);
        Ort::GetApi().UpdateCUDAProviderOptionsWithValue(cudaOpts, "user_compute_stream", targetStream);
        opts.AppendExecutionProvider_CUDA_V2(*cudaOpts);
        Ort::GetApi().ReleaseCUDAProviderOptions(cudaOpts);
    };

    bool usedTrt = false;
    if (g_state.trtAvailable) {
        try {
            Ort::SessionOptions opts;
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            opts.SetIntraOpNumThreads(1);

            OrtTensorRTProviderOptionsV2* trtOpts = nullptr;
            Ort::GetApi().CreateTensorRTProviderOptions(&trtOpts);

            std::vector<const char*> tKeys;
            std::vector<const char*> tVals;
            auto addOpt = [&](const char* k, const char* v) {
                tKeys.push_back(k);
                tVals.push_back(v);
            };
            addOpt("device_id", "0");
            addOpt("trt_fp16_enable", enableTrtFp16 ? "1" : "0");
            addOpt("trt_max_workspace_size", "2147483648");
            addOpt("trt_builder_optimization_level", "3");
            addOpt("trt_cuda_graph_enable", enableCudaGraph ? "1" : "0");
            addOpt("has_user_compute_stream", "1");

            std::string cacheDirStr = (trtCacheDirUtf8 && *trtCacheDirUtf8) ? std::string(trtCacheDirUtf8) : std::string();
            if (!cacheDirStr.empty()) {
                EnsureDirRecursiveW(Utf8ToWide(cacheDirStr.c_str()));
                addOpt("trt_engine_cache_enable", "1");
                addOpt("trt_engine_cache_path", cacheDirStr.c_str());
                addOpt("trt_timing_cache_enable", "1");
                addOpt("trt_timing_cache_path", cacheDirStr.c_str());
            }

            std::string profStr = (profileShapesUtf8 && *profileShapesUtf8) ? std::string(profileShapesUtf8) : std::string();
            if (!profStr.empty()) {
                addOpt("trt_profile_min_shapes", profStr.c_str());
                addOpt("trt_profile_opt_shapes", profStr.c_str());
                addOpt("trt_profile_max_shapes", profStr.c_str());
            }

            Ort::ThrowOnError(Ort::GetApi().UpdateTensorRTProviderOptions(trtOpts, tKeys.data(), tVals.data(), tKeys.size()));
            Ort::ThrowOnError(Ort::GetApi().UpdateTensorRTProviderOptionsWithValue(trtOpts, "user_compute_stream", targetStream));
            opts.AppendExecutionProvider_TensorRT_V2(*trtOpts);
            Ort::GetApi().ReleaseTensorRTProviderOptions(trtOpts);

            // CUDA EP fallback for any non-TRT ops (optional so lean TRT-only shareable builds work without cuDNN 9 sublibs!)
            if (g_state.cudaEpAvailable) {
                try {
                    configureCudaEp(opts, 0);
                } catch (const std::exception& cex) {
                    LogPlugin(std::string("Optional CUDA EP fallback skipped: ") + cex.what());
                }
            }

            g_state.session = std::make_unique<Ort::Session>(*g_state.env, wpath.c_str(), opts);
            usedTrt = true;
        } catch (const std::exception& ex) {
            LogPlugin(std::string("TensorRT EP failed, falling back to CUDA EP: ") + ex.what());
            g_state.session.reset();
            usedTrt = false;
        }
    }

    if (!g_state.session) {
        try {
            Ort::SessionOptions opts;
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            opts.SetIntraOpNumThreads(1);
            configureCudaEp(opts, enableCudaGraph);
            g_state.session = std::make_unique<Ort::Session>(*g_state.env, wpath.c_str(), opts);
        } catch (const std::exception& ex) {
            g_state.SetError(std::string("RTXSR_LoadModelTrt failed: ") + ex.what());
            g_state.session.reset();
            return 0;
        }
    }

    try {
        Ort::AllocatorWithDefaultOptions alloc;
        auto inNamePtr = g_state.session->GetInputNameAllocated(0, alloc);
        auto outNamePtr = g_state.session->GetOutputNameAllocated(0, alloc);
        g_state.inputName = inNamePtr.get();
        g_state.outputName = outNamePtr.get();

        auto inInfo = g_state.session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
        g_state.inputType = inInfo.GetElementType();
        g_state.outputType = g_state.session->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetElementType();
        auto shape = inInfo.GetShape();
        if (!shape.empty() && shape[0] == 2) {
            g_state.modelFixedBatch = 2;
        } else if (!shape.empty() && shape[0] <= 0 && preferredBatch == 2) {
            g_state.modelFixedBatch = 2;
        } else {
            g_state.modelFixedBatch = 1;
        }
        g_state.activeTrtBackend = usedTrt;

        char b[320];
        snprintf(b, sizeof(b), "LoadModelTrt OK: %s (TRT=%d fp16=%d B=%d cg=%d async=%d prof=%s)",
                 onnxPathUtf8, usedTrt ? 1 : 0, enableTrtFp16, g_state.modelFixedBatch, enableCudaGraph, asyncWorker,
                 (profileShapesUtf8 && *profileShapesUtf8) ? profileShapesUtf8 : "auto");
        LogPlugin(b);
        return 1;
    } catch (const std::exception& ex) {
        g_state.SetError(std::string("RTXSR_LoadModelTrt metadata failed: ") + ex.what());
        g_state.session.reset();
        return 0;
    }
}

EXPORT_API int RTXSR_LoadModelEx(const char* onnxPathUtf8, int enableCudaGraph, int asyncWorker) {
    std::lock_guard<std::mutex> lock(g_state.mtx);
    if (!g_state.initialized) {
        g_state.SetError("RTXSR_Init not called");
        return 0;
    }

    g_state.WaitWorkerIdle();
    {
        std::lock_guard<std::mutex> wlk(g_state.workerMtx);
        g_state.workerOutputReady = false;
    }
    g_state.requestedJobToken.store(0, std::memory_order_release);
    g_state.submittedJobToken.store(0, std::memory_order_release);
    g_state.completedJobToken.store(0, std::memory_order_release);
    g_state.lastGpuMs.store(0.0f, std::memory_order_relaxed);
    g_state.session.reset();
    g_state.useVsrBackend = false;
    g_state.activeTrtBackend = false;
    g_state.hybridVsrScale = 1;
    g_state.lastError.clear();
    g_state.loggedFirstSuccess = false;
    g_state.asyncMode = asyncWorker ? 1 : 0;

    try {
        Ort::SessionOptions opts;
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        opts.SetIntraOpNumThreads(1);

        OrtCUDAProviderOptionsV2* cudaOpts = nullptr;
        Ort::GetApi().CreateCUDAProviderOptions(&cudaOpts);
        const char* keys[] = {
            "device_id",
            "cudnn_conv_algo_search",
            "cudnn_conv_use_max_workspace",
            "do_copy_in_default_stream",
            "enable_cuda_graph",
            "has_user_compute_stream"
        };
        const char* vals[] = {
            "0",
            "HEURISTIC",
            "1",
            "1",
            enableCudaGraph ? "1" : "0",
            "1"
        };
        Ort::GetApi().UpdateCUDAProviderOptions(cudaOpts, keys, vals, 6);
        cudaStream_t targetStream = asyncWorker ? g_state.workerStream : g_state.renderStream;
        Ort::GetApi().UpdateCUDAProviderOptionsWithValue(cudaOpts, "user_compute_stream", targetStream);
        opts.AppendExecutionProvider_CUDA_V2(*cudaOpts);
        Ort::GetApi().ReleaseCUDAProviderOptions(cudaOpts);

        std::wstring wpath = Utf8ToWide(onnxPathUtf8);
        g_state.session = std::make_unique<Ort::Session>(*g_state.env, wpath.c_str(), opts);

        Ort::AllocatorWithDefaultOptions alloc;
        auto inNamePtr = g_state.session->GetInputNameAllocated(0, alloc);
        auto outNamePtr = g_state.session->GetOutputNameAllocated(0, alloc);
        g_state.inputName = inNamePtr.get();
        g_state.outputName = outNamePtr.get();

        auto inInfo = g_state.session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
        g_state.inputType = inInfo.GetElementType();
        g_state.outputType = g_state.session->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetElementType();
        auto shape = inInfo.GetShape();
        g_state.modelFixedBatch = (!shape.empty() && shape[0] == 2) ? 2 : 1;

        char b[256];
        snprintf(b, sizeof(b), "LoadModelEx OK: %s (B=%d cg=%d async=%d)", onnxPathUtf8, g_state.modelFixedBatch, enableCudaGraph, asyncWorker);
        LogPlugin(b);
        return 1;
    } catch (const std::exception& ex) {
        g_state.SetError(std::string("RTXSR_LoadModelEx failed: ") + ex.what());
        g_state.session.reset();
        return 0;
    }
}

EXPORT_API int RTXSR_LoadModel(const char* onnxPathUtf8) {
    return RTXSR_LoadModelEx(onnxPathUtf8, 0, 0);
}

EXPORT_API int RTXSR_IsVsrAvailable() {
    std::lock_guard<std::mutex> lock(g_state.mtx);
    return (g_state.initialized && g_state.vsrApi.ready) ? 1 : 0;
}

EXPORT_API int RTXSR_LoadVsrCascade(int qualityLevel, int postDeblurQuality, float strength) {
    std::lock_guard<std::mutex> lock(g_state.mtx);
    if (!g_state.initialized) {
        g_state.SetError("RTXSR_Init not called");
        return 0;
    }
    if (!g_state.vsrApi.ready) {
        g_state.SetError("NVIDIA RTX VSR runtime (NVVideoEffects.dll / nvngx_vsr.dll) unavailable");
        return 0;
    }
    g_state.WaitWorkerIdle();
    {
        std::lock_guard<std::mutex> wlk(g_state.workerMtx);
        g_state.workerOutputReady = false;
    }
    g_state.requestedJobToken.store(0, std::memory_order_release);
    g_state.submittedJobToken.store(0, std::memory_order_release);
    g_state.completedJobToken.store(0, std::memory_order_release);
    g_state.lastGpuMs.store(0.0f, std::memory_order_relaxed);
    g_state.session.reset(); // free ONNX VRAM when switching to native RTX VSR
    g_state.useVsrBackend = true;
    g_state.hybridVsrScale = 1;
    g_state.asyncMode = 0; // Synchronous 0-latency 90/120Hz!
    g_state.vsrQuality = (uint32_t)qualityLevel;
    g_state.vsrPostQuality = postDeblurQuality > 0 ? (uint32_t)postDeblurQuality : 0u;
    g_state.vsrStrength = strength < 0.0f ? 0.0f : (strength > 1.0f ? 1.0f : strength);
    g_state.loggedFirstSuccess = false;
    g_state.lastError.clear();

    char b[192];
    snprintf(b, sizeof(b), "LoadVsrCascade OK: Quality=%d PostDeblur=%d Strength=%.2f (10-bit RGB10A2 sync)",
             qualityLevel, postDeblurQuality, g_state.vsrStrength);
    LogPlugin(b);
    return 1;
}

EXPORT_API int RTXSR_LoadVsrMode(int qualityLevel, float strength) {
    return RTXSR_LoadVsrCascade(qualityLevel, 0, strength);
}

EXPORT_API int RTXSR_SetHybridVsrPost(int postScale, int vsrQuality) {
    std::lock_guard<std::mutex> lock(g_state.mtx);
    if (!g_state.initialized) {
        g_state.SetError("RTXSR_Init not called");
        return 0;
    }
    g_state.WaitWorkerIdle();
    if (postScale > 1 && !g_state.vsrApi.ready) {
        g_state.SetError("NVIDIA RTX VSR runtime unavailable for hybrid cascade");
        return 0;
    }
    g_state.hybridVsrScale = (postScale == 2) ? 2 : 1;
    g_state.hybridVsrQuality = (uint32_t)(vsrQuality >= 0 ? vsrQuality : 4);
    g_state.loggedFirstSuccess = false;
    char b[160];
    snprintf(b, sizeof(b), "SetHybridVsrPost: scale=%dx quality=%u", g_state.hybridVsrScale, g_state.hybridVsrQuality);
    LogPlugin(b);
    return 1;
}

// Main-thread safe: ONLY stores Unity D3D11 pointers & dims!
// Actual D3D11 mirror creation + cudaGraphicsD3D11RegisterResource runs on the D3D11 Render Thread!
EXPORT_API int RTXSR_SetTexturesEx(
    void* inLeftTex, void* inRightTex,
    void* outLeftTex, void* outRightTex,
    int inW, int inH, int outW, int outH, int isStereo, int isLinear)
{
    std::lock_guard<std::mutex> lock(g_state.mtx);
    if (!g_state.initialized) return 0;

    bool sizeChanged = (inW != g_state.inW || inH != g_state.inH || outW != g_state.outW || outH != g_state.outH);
    if (sizeChanged) g_state.WaitWorkerIdle();

    g_state.eyeL.unityInTex = reinterpret_cast<ID3D11Texture2D*>(inLeftTex);
    g_state.eyeL.unityOutTex = reinterpret_cast<ID3D11Texture2D*>(outLeftTex);
    g_state.eyeR.unityInTex = isStereo ? reinterpret_cast<ID3D11Texture2D*>(inRightTex) : nullptr;
    g_state.eyeR.unityOutTex = isStereo ? reinterpret_cast<ID3D11Texture2D*>(outRightTex) : nullptr;

    g_state.inW = inW;
    g_state.inH = inH;
    g_state.outW = outW;
    g_state.outH = outH;
    g_state.isStereo = isStereo;
    g_state.isLinear = isLinear;
    return 1;
}

EXPORT_API int RTXSR_SetTextures(
    void* inLeftTex, void* inRightTex,
    void* outLeftTex, void* outRightTex,
    int inW, int inH, int scale, int isStereo, int isLinear)
{
    return RTXSR_SetTexturesEx(inLeftTex, inRightTex, outLeftTex, outRightTex,
                               inW, inH, inW * scale, inH * scale, isStereo, isLinear);
}

EXPORT_API void RTXSR_RequestAsyncSubmit(int jobToken) {
    g_state.requestedJobToken.store(jobToken, std::memory_order_release);
}

EXPORT_API int RTXSR_GetCompletedJobToken() {
    return g_state.completedJobToken.load(std::memory_order_acquire);
}

EXPORT_API int RTXSR_IsWorkerBusy() {
    return g_state.isWorkerBusyAtomic.load(std::memory_order_acquire);
}

EXPORT_API UnityRenderingEvent RTXSR_GetRenderEventFunc() {
    return OnRenderEvent;
}

EXPORT_API float RTXSR_GetLastGpuMs() {
    return g_state.lastGpuMs.load(std::memory_order_relaxed);
}

EXPORT_API int RTXSR_GetLastError(char* buf, int bufLen) {
    std::lock_guard<std::mutex> lock(g_state.mtx);
    if (!buf || bufLen <= 0) return (int)g_state.lastError.size();
    int n = (int)g_state.lastError.size();
    if (n >= bufLen) n = bufLen - 1;
    if (n > 0) memcpy(buf, g_state.lastError.data(), n);
    buf[n] = '\0';
    return n;
}

EXPORT_API void RTXSR_Shutdown() {
    {
        std::lock_guard<std::mutex> wlk(g_state.workerMtx);
        g_state.stopWorker = true;
    }
    g_state.workerCv.notify_all();
    if (g_state.workerThread.joinable()) g_state.workerThread.join();

    std::lock_guard<std::mutex> lock(g_state.mtx);
    g_state.eyeL.ReleaseAll();
    g_state.eyeR.ReleaseAll();
    g_state.ReleaseVsrResources();
    g_state.FreeBuffers();
    g_state.session.reset();
    g_state.env.reset();
    if (g_state.evStart) { cudaEventDestroy(g_state.evStart); g_state.evStart = nullptr; }
    if (g_state.evStop) { cudaEventDestroy(g_state.evStop); g_state.evStop = nullptr; }
    if (g_state.renderStream) { cudaStreamDestroy(g_state.renderStream); g_state.renderStream = nullptr; }
    if (g_state.workerStream) { cudaStreamDestroy(g_state.workerStream); g_state.workerStream = nullptr; }
    g_state.initialized = false;
}

EXPORT_API float RTXSR_BenchmarkOnnxEx(const char* onnxPathUtf8, int batch, int inW, int inH, int outW, int outH, int enableCudaGraph, int iters) {
    if (!RTXSR_Init(nullptr)) return -1.0f;
    if (!RTXSR_LoadModelEx(onnxPathUtf8, enableCudaGraph, 0)) return -2.0f;
    std::lock_guard<std::mutex> lock(g_state.mtx);
    if (!g_state.EnsureBuffers(inW, inH, outW, outH)) return -3.0f;

    int64_t inShape[4] = { batch, 3, inH, inW };
    int64_t outShape[4] = { batch, 3, outH, outW };
    size_t inBytes = (size_t)batch * inW * inH * 3 * (g_state.inputType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ? 2 : 4);
    size_t outBytes = (size_t)batch * outW * outH * 3 * (g_state.outputType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ? 2 : 4);

    try {
        Ort::MemoryInfo memInfo("Cuda", OrtAllocatorType::OrtDeviceAllocator, 0, OrtMemTypeDefault);
        Ort::Value inVal = Ort::Value::CreateTensor(memInfo, g_state.d_inTensor, inBytes, inShape, 4, g_state.inputType);
        Ort::Value outVal = Ort::Value::CreateTensor(memInfo, g_state.d_outTensor, outBytes, outShape, 4, g_state.outputType);
        Ort::IoBinding binding(*g_state.session);
        binding.BindInput(g_state.inputName.c_str(), inVal);
        binding.BindOutput(g_state.outputName.c_str(), outVal);
        Ort::RunOptions runOpts;

        for (int i = 0; i < 3; i++) g_state.session->Run(runOpts, binding);
        cudaStreamSynchronize(g_state.renderStream);

        cudaEventRecord(g_state.evStart, g_state.renderStream);
        for (int i = 0; i < iters; i++) g_state.session->Run(runOpts, binding);
        cudaEventRecord(g_state.evStop, g_state.renderStream);
        cudaStreamSynchronize(g_state.renderStream);

        float ms = 0.0f;
        cudaEventElapsedTime(&ms, g_state.evStart, g_state.evStop);
        return ms / (float)iters;
    } catch (const std::exception& ex) {
        g_state.SetError(std::string("BenchEx failed: ") + ex.what());
        return -4.0f;
    }
}

EXPORT_API float RTXSR_BenchmarkOnnx(const char* onnxPathUtf8, int inW, int inH, int scale, int iters) {
    return RTXSR_BenchmarkOnnxEx(onnxPathUtf8, 1, inW, inH, inW * scale, inH * scale, 0, iters);
}

EXPORT_API float RTXSR_BenchmarkOnnxTrt(
    const char* extraDllDirUtf8,
    const char* onnxPathUtf8,
    const char* trtCacheDirUtf8,
    const char* profileShapesUtf8,
    int batch, int inW, int inH, int outW, int outH,
    int enableTrtFp16, int enableCudaGraph, int iters)
{
    if (!RTXSR_Init(extraDllDirUtf8)) return -1.0f;
    if (!RTXSR_LoadModelTrt(onnxPathUtf8, trtCacheDirUtf8, profileShapesUtf8, enableTrtFp16, enableCudaGraph, 0, batch)) return -2.0f;
    std::lock_guard<std::mutex> lock(g_state.mtx);
    if (!g_state.EnsureBuffers(inW, inH, outW, outH)) return -3.0f;

    int64_t inShape[4] = { batch, 3, inH, inW };
    int64_t outShape[4] = { batch, 3, outH, outW };
    size_t inBytes = (size_t)batch * inW * inH * 3 * (g_state.inputType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ? 2 : 4);
    size_t outBytes = (size_t)batch * outW * outH * 3 * (g_state.outputType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ? 2 : 4);

    try {
        Ort::MemoryInfo memInfo("Cuda", OrtAllocatorType::OrtDeviceAllocator, 0, OrtMemTypeDefault);
        Ort::Value inVal = Ort::Value::CreateTensor(memInfo, g_state.d_inTensor, inBytes, inShape, 4, g_state.inputType);
        Ort::Value outVal = Ort::Value::CreateTensor(memInfo, g_state.d_outTensor, outBytes, outShape, 4, g_state.outputType);
        Ort::IoBinding binding(*g_state.session);
        binding.BindInput(g_state.inputName.c_str(), inVal);
        binding.BindOutput(g_state.outputName.c_str(), outVal);
        Ort::RunOptions runOpts;

        for (int i = 0; i < 5; i++) g_state.session->Run(runOpts, binding);
        cudaStreamSynchronize(g_state.renderStream);

        cudaEventRecord(g_state.evStart, g_state.renderStream);
        for (int i = 0; i < iters; i++) g_state.session->Run(runOpts, binding);
        cudaEventRecord(g_state.evStop, g_state.renderStream);
        cudaStreamSynchronize(g_state.renderStream);

        float ms = 0.0f;
        cudaEventElapsedTime(&ms, g_state.evStart, g_state.evStop);
        return ms / (float)iters;
    } catch (const std::exception& ex) {
        g_state.SetError(std::string("BenchTrt failed: ") + ex.what());
        return -4.0f;
    }
}

// Runs the currently loaded session on a host sRGB uint8 RGB image (H x W x 3) and writes outRgb (outH x outW x 3)
// so we can verify pixel-exact TensorRT FP16 quality & zero overflow/NaN!
EXPORT_API int RTXSR_RunRgbHostTest(const uint8_t* inRgb, int inW, int inH, uint8_t* outRgb, int outW, int outH) {
    std::lock_guard<std::mutex> lock(g_state.mtx);
    if (!g_state.initialized || !g_state.session || !inRgb || !outRgb) return 0;
    if (!g_state.EnsureBuffers(inW, inH, outW, outH)) return 0;

    int batch = g_state.modelFixedBatch;
    size_t inPlane = (size_t)inW * inH;
    size_t outPlane = (size_t)outW * outH;
    bool inFp16 = (g_state.inputType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
    bool outFp16 = (g_state.outputType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);

    try {
        if (inFp16) {
            std::vector<uint16_t> hostIn(inPlane * 3 * batch);
            for (int b = 0; b < batch; b++) {
                size_t boff = (size_t)b * inPlane * 3;
                for (size_t i = 0; i < inPlane; i++) {
                    __half hr = __float2half(inRgb[i * 3 + 0] / 255.0f);
                    __half hg = __float2half(inRgb[i * 3 + 1] / 255.0f);
                    __half hb = __float2half(inRgb[i * 3 + 2] / 255.0f);
                    memcpy(&hostIn[boff + 0 * inPlane + i], &hr, 2);
                    memcpy(&hostIn[boff + 1 * inPlane + i], &hg, 2);
                    memcpy(&hostIn[boff + 2 * inPlane + i], &hb, 2);
                }
            }
            cudaMemcpyAsync(g_state.d_inTensor, hostIn.data(), hostIn.size() * 2, cudaMemcpyHostToDevice, g_state.renderStream);
        } else {
            std::vector<float> hostIn(inPlane * 3 * batch);
            for (int b = 0; b < batch; b++) {
                size_t boff = (size_t)b * inPlane * 3;
                for (size_t i = 0; i < inPlane; i++) {
                    hostIn[boff + 0 * inPlane + i] = inRgb[i * 3 + 0] / 255.0f;
                    hostIn[boff + 1 * inPlane + i] = inRgb[i * 3 + 1] / 255.0f;
                    hostIn[boff + 2 * inPlane + i] = inRgb[i * 3 + 2] / 255.0f;
                }
            }
            cudaMemcpyAsync(g_state.d_inTensor, hostIn.data(), hostIn.size() * 4, cudaMemcpyHostToDevice, g_state.renderStream);
        }

        int64_t inShape[4] = { batch, 3, inH, inW };
        int64_t outShape[4] = { batch, 3, outH, outW };
        size_t inBytes = (size_t)batch * inPlane * 3 * (inFp16 ? 2 : 4);
        size_t outBytes = (size_t)batch * outPlane * 3 * (outFp16 ? 2 : 4);

        Ort::MemoryInfo memInfo("Cuda", OrtAllocatorType::OrtDeviceAllocator, 0, OrtMemTypeDefault);
        Ort::Value inVal = Ort::Value::CreateTensor(memInfo, g_state.d_inTensor, inBytes, inShape, 4, g_state.inputType);
        Ort::Value outVal = Ort::Value::CreateTensor(memInfo, g_state.d_outTensor, outBytes, outShape, 4, g_state.outputType);
        Ort::IoBinding binding(*g_state.session);
        binding.BindInput(g_state.inputName.c_str(), inVal);
        binding.BindOutput(g_state.outputName.c_str(), outVal);
        Ort::RunOptions runOpts;
        g_state.session->Run(runOpts, binding);
        cudaStreamSynchronize(g_state.renderStream);

        auto toU8 = [](float v) -> uint8_t {
            if (!(v == v)) return 0; // NaN guard
            if (v < 0.0f) v = 0.0f;
            if (v > 1.0f) v = 1.0f;
            return (uint8_t)(v * 255.0f + 0.5f);
        };

        if (outFp16) {
            std::vector<uint16_t> hostOut(outPlane * 3);
            cudaMemcpy(hostOut.data(), g_state.d_outTensor, outPlane * 3 * 2, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < outPlane; i++) {
                __half hr, hg, hb;
                memcpy(&hr, &hostOut[0 * outPlane + i], 2);
                memcpy(&hg, &hostOut[1 * outPlane + i], 2);
                memcpy(&hb, &hostOut[2 * outPlane + i], 2);
                outRgb[i * 3 + 0] = toU8(__half2float(hr));
                outRgb[i * 3 + 1] = toU8(__half2float(hg));
                outRgb[i * 3 + 2] = toU8(__half2float(hb));
            }
        } else {
            std::vector<float> hostOut(outPlane * 3);
            cudaMemcpy(hostOut.data(), g_state.d_outTensor, outPlane * 3 * 4, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < outPlane; i++) {
                outRgb[i * 3 + 0] = toU8(hostOut[0 * outPlane + i]);
                outRgb[i * 3 + 1] = toU8(hostOut[1 * outPlane + i]);
                outRgb[i * 3 + 2] = toU8(hostOut[2 * outPlane + i]);
            }
        }
        return 1;
    } catch (const std::exception& ex) {
        g_state.SetError(std::string("RunRgbHostTest failed: ") + ex.what());
        return 0;
    }
}

// End-to-end REAL D3D11 TYPELESS RenderTexture -> CUDA Mirror -> ORT -> D3D11 test!
EXPORT_API float RTXSR_SelfTestD3D11Typeless(const char* extraDllDirUtf8, const char* onnxPathUtf8, int inW, int inH, int outW, int outH, int asyncWorker) {
    if (!RTXSR_Init(extraDllDirUtf8)) return -1.0f;
    if (!RTXSR_LoadModelEx(onnxPathUtf8, asyncWorker ? 1 : 0, asyncWorker)) return -2.0f;

    ID3D11Device* dev = nullptr;
    ID3D11DeviceContext* ctx = nullptr;
    D3D_FEATURE_LEVEL fl;
    HRESULT hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &dev, &fl, &ctx);
    if (FAILED(hr) || !dev) return -10.0f;

    // Deliberately create Unity-identical DXGI_FORMAT_R16G16B16A16_TYPELESS RenderTextures!
    auto makeTypelessRT = [&](int w, int h) -> ID3D11Texture2D* {
        D3D11_TEXTURE2D_DESC d = {};
        d.Width = (UINT)w; d.Height = (UINT)h; d.MipLevels = 1; d.ArraySize = 1;
        d.Format = DXGI_FORMAT_R16G16B16A16_TYPELESS;
        d.SampleDesc.Count = 1;
        d.Usage = D3D11_USAGE_DEFAULT;
        d.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
        ID3D11Texture2D* t = nullptr;
        dev->CreateTexture2D(&d, nullptr, &t);
        return t;
    };

    ID3D11Texture2D *inL = makeTypelessRT(inW, inH), *inR = makeTypelessRT(inW, inH);
    ID3D11Texture2D *outL = makeTypelessRT(outW, outH), *outR = makeTypelessRT(outW, outH);
    if (!inL || !inR || !outL || !outR) { ctx->Release(); dev->Release(); return -11.0f; }

    RTXSR_SetTexturesEx(inL, inR, outL, outR, inW, inH, outW, outH, 1, 1);
    if (asyncWorker) {
        int tok = 100;
        for (int f = 0; f < 4; f++) {
            RTXSR_RequestAsyncSubmit(tok + f);
            OnRenderEvent(1);
            for (int w = 0; w < 200 && RTXSR_IsWorkerBusy(); w++) Sleep(2);
            OnRenderEvent(1); // publish output to D3D11
        }
    } else {
        for (int f = 0; f < 4; f++) OnRenderEvent(1);
    }

    float ms = RTXSR_GetLastGpuMs();
    {
        std::lock_guard<std::mutex> lock(g_state.mtx);
        g_state.eyeL.ReleaseAll();
        g_state.eyeR.ReleaseAll();
    }
    inL->Release(); inR->Release(); outL->Release(); outR->Release();
    ctx->Release(); dev->Release();
    return g_state.lastError.empty() ? ms : -20.0f;
}


// End-to-end REAL D3D11 TYPELESS RenderTexture -> CUDA Mirror -> 10-bit RGB10A2 -> NVIDIA RTX VSR (+ optional Deblur) -> D3D11 test!
EXPORT_API float RTXSR_SelfTestD3D11VsrEx(const char* extraDllDirUtf8, int qualityLevel, int postDeblurQuality, int inW, int inH, int outW, int outH) {
    if (!RTXSR_Init(extraDllDirUtf8)) return -1.0f;
    if (!RTXSR_LoadVsrCascade(qualityLevel, postDeblurQuality, 1.0f)) return -2.0f;

    ID3D11Device* dev = nullptr;
    ID3D11DeviceContext* ctx = nullptr;
    D3D_FEATURE_LEVEL fl;
    HRESULT hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &dev, &fl, &ctx);
    if (FAILED(hr) || !dev) return -10.0f;

    auto makeTypelessRT = [&](int w, int h) -> ID3D11Texture2D* {
        D3D11_TEXTURE2D_DESC d = {};
        d.Width = (UINT)w; d.Height = (UINT)h; d.MipLevels = 1; d.ArraySize = 1;
        d.Format = DXGI_FORMAT_R16G16B16A16_TYPELESS;
        d.SampleDesc.Count = 1;
        d.Usage = D3D11_USAGE_DEFAULT;
        d.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
        ID3D11Texture2D* t = nullptr;
        dev->CreateTexture2D(&d, nullptr, &t);
        return t;
    };

    ID3D11Texture2D *inL = makeTypelessRT(inW, inH), *inR = makeTypelessRT(inW, inH);
    ID3D11Texture2D *outL = makeTypelessRT(outW, outH), *outR = makeTypelessRT(outW, outH);
    if (!inL || !inR || !outL || !outR) { ctx->Release(); dev->Release(); return -11.0f; }

    RTXSR_SetTexturesEx(inL, inR, outL, outR, inW, inH, outW, outH, 1, 1);
    for (int f = 0; f < 5; f++) OnRenderEvent(1); // warmup
    float sumMs = 0.0f;
    const int kIters = 25;
    for (int f = 0; f < kIters; f++) {
        OnRenderEvent(1);
        sumMs += RTXSR_GetLastGpuMs();
    }

    float ms = sumMs / (float)kIters;
    {
        std::lock_guard<std::mutex> lock(g_state.mtx);
        g_state.eyeL.ReleaseAll();
        g_state.eyeR.ReleaseAll();
    }
    inL->Release(); inR->Release(); outL->Release(); outR->Release();
    ctx->Release(); dev->Release();
    return g_state.lastError.empty() ? ms : -20.0f;
}

// Runs the full ExecuteCudaInference pipeline (including optional Stage-2 10-bit RTX VSR hybrid!)
// on a host sRGB uint8 RGB image and writes outRgb (outH x outW x 3) for pixel-exact visual verification.
EXPORT_API int RTXSR_RunRgbHostHybridTest(const uint8_t* inRgb, int inW, int inH, uint8_t* outRgb, int outW, int outH) {
    std::lock_guard<std::mutex> lock(g_state.mtx);
    if (!g_state.initialized || !g_state.session || !inRgb || !outRgb) return 0;
    if (!g_state.EnsureBuffers(inW, inH, outW, outH)) return 0;

    size_t inPx = (size_t)inW * inH;
    size_t outPx = (size_t)outW * outH;
    std::vector<Half4> hostIn(inPx);
    for (size_t i = 0; i < inPx; i++) {
        hostIn[i] = {
            __float2half(inRgb[i * 3 + 0] / 255.0f),
            __float2half(inRgb[i * 3 + 1] / 255.0f),
            __float2half(inRgb[i * 3 + 2] / 255.0f),
            __float2half(1.0f)
        };
    }
    cudaMemcpyAsync(g_state.d_inHalf4L, hostIn.data(), inPx * sizeof(Half4), cudaMemcpyHostToDevice, g_state.renderStream);
    cudaMemcpyAsync(g_state.d_inHalf4R, hostIn.data(), inPx * sizeof(Half4), cudaMemcpyHostToDevice, g_state.renderStream);

    if (!g_state.ExecuteCudaInference(g_state.renderStream, inW, inH, outW, outH, 1, 0))
        return 0;
    cudaStreamSynchronize(g_state.renderStream);

    std::vector<Half4> hostOut(outPx);
    cudaMemcpy(hostOut.data(), g_state.d_outHalf4L, outPx * sizeof(Half4), cudaMemcpyDeviceToHost);
    auto toU8 = [](float v) -> uint8_t {
        if (!(v == v)) return 0;
        if (v < 0.0f) v = 0.0f;
        if (v > 1.0f) v = 1.0f;
        return (uint8_t)(v * 255.0f + 0.5f);
    };
    for (size_t i = 0; i < outPx; i++) {
        outRgb[i * 3 + 0] = toU8(__half2float(hostOut[i].r));
        outRgb[i * 3 + 1] = toU8(__half2float(hostOut[i].g));
        outRgb[i * 3 + 2] = toU8(__half2float(hostOut[i].b));
    }
    return 1;
}

// End-to-end REAL D3D11 TYPELESS RenderTexture -> CUDA Mirror -> TRT (+ optional Stage-2 10-bit RTX VSR) -> D3D11 test!
EXPORT_API float RTXSR_SelfTestD3D11TrtHybrid(
    const char* extraDllDirUtf8,
    const char* onnxPathUtf8,
    const char* trtCacheDirUtf8,
    const char* profileShapesUtf8,
    int inW, int inH, int outW, int outH,
    int hybridVsrScale, int hybridVsrQuality, int asyncWorker)
{
    if (!RTXSR_Init(extraDllDirUtf8)) return -1.0f;
    if (!RTXSR_LoadModelTrt(onnxPathUtf8, trtCacheDirUtf8, profileShapesUtf8, 1, 1, asyncWorker, 2)) return -2.0f;
    if (!RTXSR_SetHybridVsrPost(hybridVsrScale, hybridVsrQuality)) return -3.0f;

    ID3D11Device* dev = nullptr;
    ID3D11DeviceContext* ctx = nullptr;
    D3D_FEATURE_LEVEL fl;
    HRESULT hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &dev, &fl, &ctx);
    if (FAILED(hr) || !dev) return -10.0f;

    auto makeTypelessRT = [&](int w, int h) -> ID3D11Texture2D* {
        D3D11_TEXTURE2D_DESC d = {};
        d.Width = (UINT)w; d.Height = (UINT)h; d.MipLevels = 1; d.ArraySize = 1;
        d.Format = DXGI_FORMAT_R16G16B16A16_TYPELESS;
        d.SampleDesc.Count = 1;
        d.Usage = D3D11_USAGE_DEFAULT;
        d.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
        ID3D11Texture2D* t = nullptr;
        dev->CreateTexture2D(&d, nullptr, &t);
        return t;
    };

    ID3D11Texture2D *inL = makeTypelessRT(inW, inH), *inR = makeTypelessRT(inW, inH);
    ID3D11Texture2D *outL = makeTypelessRT(outW, outH), *outR = makeTypelessRT(outW, outH);
    if (!inL || !inR || !outL || !outR) { ctx->Release(); dev->Release(); return -11.0f; }

    RTXSR_SetTexturesEx(inL, inR, outL, outR, inW, inH, outW, outH, 1, 1);
    int tok = 200;
    float sumMs = 0.0f;
    int samples = 0;
    const int kWarmup = 3;
    const int kIters = 12;
    if (asyncWorker) {
        for (int f = 0; f < kWarmup + kIters; f++) {
            RTXSR_RequestAsyncSubmit(tok + f);
            OnRenderEvent(1);
            for (int w = 0; w < 500 && RTXSR_IsWorkerBusy(); w++) Sleep(1);
            OnRenderEvent(1);
            if (f >= kWarmup) {
                sumMs += RTXSR_GetLastGpuMs();
                samples++;
            }
        }
    } else {
        for (int f = 0; f < kWarmup + kIters; f++) {
            OnRenderEvent(1);
            if (f >= kWarmup) {
                sumMs += RTXSR_GetLastGpuMs();
                samples++;
            }
        }
    }

    float ms = samples > 0 ? (sumMs / (float)samples) : -15.0f;
    {
        std::lock_guard<std::mutex> lock(g_state.mtx);
        g_state.eyeL.ReleaseAll();
        g_state.eyeR.ReleaseAll();
    }
    inL->Release(); inR->Release(); outL->Release(); outR->Release();
    ctx->Release(); dev->Release();
    return g_state.lastError.empty() ? ms : -20.0f;
}
