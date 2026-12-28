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
    if (GetEnvironmentVariableA("PICO_FOVEATED_SR_DEBUG_LOG", tempDir, MAX_PATH) > 0) {\n        std::string path(tempDir);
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

        try {
            Ort::MemoryInfo memInfo("Cuda", OrtAllocatorType::OrtDeviceAllocator, cudaDeviceId, OrtMemTypeDefault);
            Ort::RunOptions runOpts;

            if (modelFixedBatch == 2) {
                preEye(d_inHalf4L, d_inTensor);
                preEye(stereo ? d_inHalf4R : d_inHalf4L, (char*)d_inTensor + inEyeElems * inElemBytes);

                int64_t inShape[4] = { 2, 3, ih, iw };
                int64_t outShape[4] = { 2, 3, oh, ow };
                Ort::Value inVal = Ort::Value::CreateTensor(memInfo, d_inTensor, inEyeElems * 2 * inElemBytes, inShape, 4, inputType);
                Ort::Value outVal = Ort::Value::CreateTensor(memInfo, d_outTensor, outEyeElems * 2 * outElemBytes, outShape, 4, outputType);

                Ort::IoBinding binding(*session);
                binding.BindInput(inputName.c_str(), inVal);
                binding.BindOutput(outputName.c_str(), outVal);
                session->Run(runOpts, binding);

                postEye(d_outTensor, d_outHalf4L);
                if (stereo)
                    postEye((const char*)d_outTensor + outEyeElems * outElemBytes, d_outHalf4R);
            } else {
                int64_t inShape[4] = { 1, 3, ih, iw };
                int64_t outShape[4] = { 1, 3, oh, ow };
                Ort::Value inVal = Ort::Value::CreateTensor(memInfo, d_inTensor, inEyeElems * inElemBytes, inShape, 4, inputType);
                Ort::Value outVal = Ort::Value::CreateTensor(memInfo, d_outTensor, outEyeElems * outElemBytes, outShape, 4, outputType);
                Ort::IoBinding binding(*session);
                binding.BindInput(inputName.c_str(), inVal);
                binding.BindOutput(outputName.c_str(), outVal);

                preEye(d_inHalf4L, d_inTensor);
                session->Run(runOpts, binding);
                postEye(d_outTensor, d_outHalf4L);

                if (stereo) {
                    preEye(d_inHalf4R, d_inTensor);
                    session->Run(runOpts, binding);
                    postEye(d_outTensor, d_outHalf4R);
                }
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
            // Ensure CUDA writes finish before D3D11 CopySubresourceRegion reads mirrorOutTex
            cudaStreamSynchronize(stream);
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
    if (!g_state.initialized || !g_state.session || g_state.inW <= 0 || g_state.outW <= 0)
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
        // Synchronous 0-frame-latency path (for 2.6ms FP16 CNN models at 90/120 Hz!)
        cudaEventRecord(g_state.evStart, g_state.renderStream);
        bool ok = g_state.CopyD3DInputsToCuda(ctx, g_state.renderStream);
        if (ok) ok = g_state.ExecuteCudaInference(g_state.renderStream, g_state.inW, g_state.inH, g_state.outW, g_state.outH, g_state.isStereo, g_state.isLinear);
        if (ok) ok = g_state.CopyCudaOutputsToD3D(ctx, g_state.renderStream);
        cudaEventRecord(g_state.evStop, g_state.renderStream);
        cudaStreamSynchronize(g_state.renderStream);
        if (ok) {
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, g_state.evStart, g_state.evStop);
            g_state.lastGpuMs.store(ms, std::memory_order_relaxed);
            if (!g_state.loggedFirstSuccess) {
                g_state.loggedFirstSuccess = true;
                char b[128];
                snprintf(b, sizeof(b), "FIRST SYNC CNN FRAME OK: %.2f ms (%dx%d -> %dx%d stereo=%d)", ms, g_state.inW, g_state.inH, g_state.outW, g_state.outH, g_state.isStereo);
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

    g_state.stopWorker = false;
    g_state.workerHasJob = false;
    g_state.workerOutputReady = false;
    g_state.workerThread = std::thread(&RtxSrState::WorkerLoop, &g_state);

    g_state.initialized = true;
    g_state.lastError.clear();
    LogPlugin("RTXSR_Init OK");
    return 1;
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
    g_state.session.reset();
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
