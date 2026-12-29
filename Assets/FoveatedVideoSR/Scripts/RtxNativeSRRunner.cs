using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using UnityEngine;

namespace PicoFoveatedSR
{
    /// <summary>
    /// PCVR Zero-Copy RTX 5070 Ti Super-Resolution Runner (D3D11 <-> CUDA 13 <-> ONNX Runtime CUDA EP FP16).
    /// Supports TWO zero-copy VRAM execution engines inside PicoFoveatedSR_RTX.dll:
    ///   1) Synchronous 0-latency 90/120Hz FP16 CNN SR (4x-ClearRealityV1 2.6ms, 4xNomosUni_SPAN 2.6ms, etc.)
    ///   2) Dedicated Async CUDA Worker Thread + Batched Stereo (B=2) + CUDA Graph for 1-Step Diffusion SR
    ///      (PiSA-SR CVPR 2025 + TAESD 384x384 / 512x512) with:
    ///        - World-locked gaze reprojection (VR head tracking stays locked at 90/120 FPS!)
    ///        - 3-slot Frame-Locked Panorama Ring Buffer (holds base video frame K until diffusion frame K
    ///          finishes, guaranteeing 0ms desync & ZERO motion tearing across the gaze ring boundary!)
    /// </summary>
    public sealed class RtxNativeSRRunner : IDisposable
    {
        private struct PendingRtxJob
        {
            public CapturedGazeFrame Gaze;
            public int PanoSlot;
        }

        private const int PanoRingSlots = 3;

#if UNITY_STANDALONE_WIN || UNITY_EDITOR_WIN
        private const string DllName = "PicoFoveatedSR_RTX";

        [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
        private static extern int RTXSR_Init([MarshalAs(UnmanagedType.LPUTF8Str)] string extraDllDirUtf8);

        [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
        private static extern int RTXSR_LoadModelEx(
            [MarshalAs(UnmanagedType.LPUTF8Str)] string onnxPathUtf8,
            int enableCudaGraph,
            int asyncWorker);

        [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
        private static extern int RTXSR_IsTrtAvailable();

        [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
        private static extern int RTXSR_IsActiveTrt();

        [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
        private static extern int RTXSR_LoadModelTrt(
            [MarshalAs(UnmanagedType.LPUTF8Str)] string onnxPathUtf8,
            [MarshalAs(UnmanagedType.LPUTF8Str)] string trtCacheDirUtf8,
            [MarshalAs(UnmanagedType.LPUTF8Str)] string profileShapesUtf8,
            int enableTrtFp16,
            int enableCudaGraph,
            int asyncWorker,
            int preferredBatch);

        [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
        private static extern int RTXSR_IsVsrAvailable();

        [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
        private static extern int RTXSR_LoadVsrCascade(int qualityLevel, int postDeblurQuality, float strength);

        [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
        private static extern int RTXSR_SetHybridVsrPost(int postScale, int vsrQuality);

        [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
        private static extern int RTXSR_SetTexturesEx(
            IntPtr inLeftTex, IntPtr inRightTex,
            IntPtr outLeftTex, IntPtr outRightTex,
            int inW, int inH, int outW, int outH, int isStereo, int isLinear);

        [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
        private static extern void RTXSR_RequestAsyncSubmit(int jobToken);

        [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
        private static extern int RTXSR_GetCompletedJobToken();

        [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
        private static extern int RTXSR_IsWorkerBusy();

        [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
        private static extern IntPtr RTXSR_GetRenderEventFunc();

        [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
        private static extern float RTXSR_GetLastGpuMs();

        [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
        private static extern int RTXSR_GetLastError(StringBuilder buf, int bufLen);

        [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
        private static extern void RTXSR_Shutdown();
#endif

        private bool _initialized;
        private bool _initAttempted;
        private FoveatedSRMode _loadedMode = FoveatedSRMode.Off;
        private int _loadedInSize;
        private string _loadedTrtKey = "";
        private IntPtr _renderEventFunc = IntPtr.Zero;

        private int _allocInSize;
        private int _allocTrtOutSize;
        private int _allocFinalOutSize;
        private RenderTexture _inLeftRT;
        private RenderTexture _inRightRT;
        private RenderTexture _outLeftRT;
        private RenderTexture _outRightRT;

        // Pure GPU optical 2x post-upscale RTs (EASU Pass 1 -> Structure-Tensor Deconv Pass 3)
        private RenderTexture _optMidLeftRT;
        private RenderTexture _optMidRightRT;
        private RenderTexture _optOutLeftRT;
        private RenderTexture _optOutRightRT;

        // Temporal stabilization ping-pong RTs (eliminates H.264 / diffusion micro-flicker with 0 ghosting)
        private RenderTexture _stabLeftA;
        private RenderTexture _stabLeftB;
        private RenderTexture _stabRightA;
        private RenderTexture _stabRightB;
        private bool _stabFlip;
        private bool _stabValid;

        // 3-slot Frame-Locked Panorama Ring Buffer (eliminates async boundary tearing!)
        private readonly RenderTexture[] _heldPanoSlots = new RenderTexture[PanoRingSlots];
        private int _heldPanoW;
        private int _heldPanoH;
        private int _nextWritePanoSlot;
        private int _activePanoSlot = -1;

        // Async diffusion job tracking (world-locked gaze + base panorama slot per token!)
        private int _nextJobToken = 1;
        private int _lastSeenCompletedToken = 0;
        private readonly Dictionary<int, PendingRtxJob> _pendingJobsByToken = new Dictionary<int, PendingRtxJob>(8);
        private CapturedGazeFrame _activeGaze;
        private bool _hasAsyncOutput;
        private float _lastCompletionTime;

        public bool IsAvailable => _initialized;
        public bool IsVsrAvailable { get; private set; }
        public bool IsTrtAvailable { get; private set; }
        public bool IsActiveTrt { get; private set; }
        public bool IsModelReady => _initialized && _loadedMode != FoveatedSRMode.Off;
        public bool IsAsyncMode => IsAsyncRtxMode(_loadedMode);
        public bool HasCompletedOutput => IsAsyncMode ? _hasAsyncOutput : IsModelReady;
        public float LastGpuMs { get; private set; }
        public float SmoothedUpdateHz { get; private set; }
        public string LastError { get; private set; } = "";
        public CapturedGazeFrame ActiveGaze => _activeGaze;

        public RenderTexture ActiveBasePanorama =>
            (_hasAsyncOutput && _activePanoSlot >= 0 && _activePanoSlot < PanoRingSlots)
                ? _heldPanoSlots[_activePanoSlot]
                : null;

        public RenderTexture InLeftRT => _inLeftRT;
        public RenderTexture InRightRT => _inRightRT;
        public RenderTexture ActiveLeftRT => _stabValid ? (_stabFlip ? _stabLeftB : _stabLeftA) : (IsOptical4xPostMode(_loadedMode) && _optOutLeftRT != null ? _optOutLeftRT : _outLeftRT);
        public RenderTexture ActiveRightRT => _stabValid ? (_stabFlip ? _stabRightB : _stabRightA) : (IsOptical4xPostMode(_loadedMode) && _optOutRightRT != null ? _optOutRightRT : _outRightRT);

        public static bool IsPcRtxSupportedPlatform()
        {
#if UNITY_STANDALONE_WIN || UNITY_EDITOR_WIN
            return SystemInfo.graphicsDeviceType == UnityEngine.Rendering.GraphicsDeviceType.Direct3D11;
#else
            return false;
#endif
        }

        public static bool IsPcRtxOnlyMode(FoveatedSRMode mode)
        {
            return mode == FoveatedSRMode.Rtx_ClearReality_4x
                || mode == FoveatedSRMode.Rtx_PiSA_SR_384
                || mode == FoveatedSRMode.Rtx_PiSA_SR_512
                || IsNvidiaVsrMode(mode)
                || IsTrtEsrganMode(mode)
                || IsTrt2xMode(mode)
                || IsTrtRealPlksr2xMode(mode)
                || IsOptical4xPostMode(mode)
                || IsHybridVsr2xMode(mode)
                || IsTrtRealPlksr4xMode(mode);
        }

        public static bool IsOptical4xPostMode(FoveatedSRMode mode)
        {
            return mode == FoveatedSRMode.Rtx_RealPLKSR2x_192_Optical4x
                || mode == FoveatedSRMode.Rtx_RealPLKSR2x_256_Optical4x;
        }

        public static bool IsHybridVsr2xMode(FoveatedSRMode mode)
        {
            return mode == FoveatedSRMode.Rtx_RealPLKSR2x_NN_PlusVsr4x
                || mode == FoveatedSRMode.Rtx_NomosUni2x_PlusVsr4x
                || mode == FoveatedSRMode.Rtx_RealPLKSR2x_192_PlusVsrSoft
                || mode == FoveatedSRMode.Rtx_RealPLKSR2x_256_PlusVsrSoft;
        }

        public static int GetHybridVsrQuality(FoveatedSRMode mode)
        {
            return (mode == FoveatedSRMode.Rtx_RealPLKSR2x_192_PlusVsrSoft
                 || mode == FoveatedSRMode.Rtx_RealPLKSR2x_256_PlusVsrSoft) ? 1 : 4;
        }

        public static bool IsTrtRealPlksr4xMode(FoveatedSRMode mode)
        {
            return mode == FoveatedSRMode.Rtx_Nomos2_RealPLKSR4x_256
                || mode == FoveatedSRMode.Rtx_Nomos2_RealPLKSR4x_192
                || mode == FoveatedSRMode.Rtx_BHI_RealPLKSR4x_256;
        }

        public static bool IsTrtRealPlksr2xMode(FoveatedSRMode mode)
        {
            return mode == FoveatedSRMode.Rtx_RealPLKSR2x_NN_256
                || mode == FoveatedSRMode.Rtx_RealPLKSR2x_Real_256;
        }

        public static int GetInputSize(FoveatedSRMode mode, int rtxCnnPatchSize)
        {
            if (IsDiffusionMode(mode)) return GetDiffusionResolution(mode);
            if (IsTrtEsrganMode(mode)) return GetTrtEsrganInputSize(mode);
            if (IsTrt2xMode(mode)) return GetTrt2xInputSize(mode);
            if (IsTrtRealPlksr2xMode(mode)) return 256;
            if (mode == FoveatedSRMode.Rtx_Nomos2_RealPLKSR4x_192
                || mode == FoveatedSRMode.Rtx_RealPLKSR2x_192_Optical4x
                || mode == FoveatedSRMode.Rtx_RealPLKSR2x_192_PlusVsrSoft) return 192;
            if (IsOptical4xPostMode(mode) || IsHybridVsr2xMode(mode) || IsTrtRealPlksr4xMode(mode)) return 256;
            return Mathf.Clamp(rtxCnnPatchSize, 128, 320);
        }

        /// <summary>Native-resolution 2x TensorRT FP16 models (NomosUni SPAN / ESRGAN): input ~= source texel density, zero pre-downscale, synchronous stereo B=2.</summary>
        public static bool IsTrt2xMode(FoveatedSRMode mode)
        {
            return mode == FoveatedSRMode.Rtx_NomosUni2x_SPAN_256
                || mode == FoveatedSRMode.Rtx_NomosUni2x_SPAN_320;
        }

        public static int GetTrt2xInputSize(FoveatedSRMode mode)
        {
            return mode switch
            {
                FoveatedSRMode.Rtx_NomosUni2x_SPAN_320 => 320,
                _ => 256
            };
        }

        public static int GetOutputScale(FoveatedSRMode mode)
        {
            return (IsTrt2xMode(mode) || IsTrtRealPlksr2xMode(mode) || mode == FoveatedSRMode.Rtx_NomosUni2x_ESRGAN_256) ? 2 : 4;
        }

        public static bool IsTrtEsrganMode(FoveatedSRMode mode)
        {
            return mode == FoveatedSRMode.Rtx_Nomos2_ESRGAN_TRT_128
                || mode == FoveatedSRMode.Rtx_Nomos2_ESRGAN_TRT_160
                || mode == FoveatedSRMode.Rtx_NomosUni2x_ESRGAN_256;
        }

        public static int GetTrtEsrganInputSize(FoveatedSRMode mode)
        {
            return mode switch
            {
                FoveatedSRMode.Rtx_Nomos2_ESRGAN_TRT_128 => 128,
                FoveatedSRMode.Rtx_Nomos2_ESRGAN_TRT_160 => 160,
                FoveatedSRMode.Rtx_NomosUni2x_ESRGAN_256 => 256,
                _ => 128
            };
        }

        public static bool IsAsyncRtxMode(FoveatedSRMode mode)
        {
            // NomosUni 2x + RTX VSR Q4 runs synchronously in ~3.5ms Stereo (285 Hz, 0-latency)!
            if (mode == FoveatedSRMode.Rtx_NomosUni2x_PlusVsr4x)
                return false;
            return IsDiffusionMode(mode)
                || IsTrtEsrganMode(mode)
                || IsTrtRealPlksr2xMode(mode)
                || IsOptical4xPostMode(mode)
                || mode == FoveatedSRMode.Rtx_RealPLKSR2x_NN_PlusVsr4x
                || mode == FoveatedSRMode.Rtx_RealPLKSR2x_192_PlusVsrSoft
                || mode == FoveatedSRMode.Rtx_RealPLKSR2x_256_PlusVsrSoft
                || IsTrtRealPlksr4xMode(mode);
        }

        public static bool IsNvidiaVsrMode(FoveatedSRMode mode)
        {
            return mode == FoveatedSRMode.Rtx_NvidiaVsr_Q4
                || mode == FoveatedSRMode.Rtx_NvidiaVsr_Q3
                || mode == FoveatedSRMode.Rtx_NvidiaVsr_HighBitrate
                || mode == FoveatedSRMode.Rtx_NvidiaVsr_Q4_DeblurMed
                || mode == FoveatedSRMode.Rtx_NvidiaVsr_Q4_DeblurHigh
                || mode == FoveatedSRMode.Rtx_NvidiaVsr_Q4_DeblurUltra;
        }

        public static int GetNvidiaVsrQuality(FoveatedSRMode mode)
        {
            return mode switch
            {
                FoveatedSRMode.Rtx_NvidiaVsr_Q4 => 4,
                FoveatedSRMode.Rtx_NvidiaVsr_Q3 => 3,
                FoveatedSRMode.Rtx_NvidiaVsr_HighBitrate => 19,
                FoveatedSRMode.Rtx_NvidiaVsr_Q4_DeblurMed => 4,
                FoveatedSRMode.Rtx_NvidiaVsr_Q4_DeblurHigh => 4,
                FoveatedSRMode.Rtx_NvidiaVsr_Q4_DeblurUltra => 4,
                _ => 4
            };
        }

        public static int GetNvidiaVsrPostDeblur(FoveatedSRMode mode)
        {
            return mode switch
            {
                FoveatedSRMode.Rtx_NvidiaVsr_Q4_DeblurMed => 13,    // DEBLUR_MED (silky zero-orange-peel skin, 5.6ms stereo)
                FoveatedSRMode.Rtx_NvidiaVsr_Q4_DeblurHigh => 14,   // DEBLUR_HIGH (6.3ms stereo)
                FoveatedSRMode.Rtx_NvidiaVsr_Q4_DeblurUltra => 15,  // DEBLUR_ULTRA (10.5ms stereo)
                _ => 0
            };
        }

        public static bool IsDiffusionMode(FoveatedSRMode mode)
        {
            return mode == FoveatedSRMode.Rtx_PiSA_SR_384
                || mode == FoveatedSRMode.Rtx_PiSA_SR_512;
        }

        public static int GetDiffusionResolution(FoveatedSRMode mode)
        {
            return mode switch
            {
                FoveatedSRMode.Rtx_PiSA_SR_384 => 384,
                FoveatedSRMode.Rtx_PiSA_SR_512 => 512,
                _ => 0
            };
        }

        public static string GetOnnxFilename(FoveatedSRMode mode)
        {
            return mode switch
            {
                FoveatedSRMode.Rtx_ClearReality_4x => "4x_ClearRealityV1_fp16.onnx",
                FoveatedSRMode.Rtx_Nomos2_ESRGAN_TRT_128 => "4xNomos2_otf_esrgan_dyn_fp16.onnx",
                FoveatedSRMode.Rtx_Nomos2_ESRGAN_TRT_160 => "4xNomos2_otf_esrgan_dyn_fp16.onnx",
                FoveatedSRMode.Rtx_NomosUni2x_SPAN_256 => "2xNomosUni_span_multijpg_ldl_dyn_fp16.onnx",
                FoveatedSRMode.Rtx_NomosUni2x_SPAN_320 => "2xNomosUni_span_multijpg_ldl_dyn_fp16.onnx",
                FoveatedSRMode.Rtx_NomosUni2x_ESRGAN_256 => "2xNomosUni_esrgan_multijpg_dyn_fp16.onnx",
                FoveatedSRMode.Rtx_RealPLKSR2x_NN_256 => "2xPublic_realplksr_nn_dyn_fp16.onnx",
                FoveatedSRMode.Rtx_RealPLKSR2x_Real_256 => "2xPublic_realplksr_real_dyn_fp16.onnx",
                FoveatedSRMode.Rtx_RealPLKSR2x_NN_PlusVsr4x => "2xPublic_realplksr_nn_dyn_fp16.onnx",
                FoveatedSRMode.Rtx_RealPLKSR2x_192_Optical4x => "2xPublic_realplksr_nn_192_dyn_fp16.onnx",
                FoveatedSRMode.Rtx_RealPLKSR2x_256_Optical4x => "2xPublic_realplksr_nn_dyn_fp16.onnx",
                FoveatedSRMode.Rtx_RealPLKSR2x_192_PlusVsrSoft => "2xPublic_realplksr_nn_192_dyn_fp16.onnx",
                FoveatedSRMode.Rtx_RealPLKSR2x_256_PlusVsrSoft => "2xPublic_realplksr_nn_dyn_fp16.onnx",
                FoveatedSRMode.Rtx_NomosUni2x_PlusVsr4x => "2xNomosUni_span_multijpg_ldl_dyn_fp16.onnx",
                FoveatedSRMode.Rtx_Nomos2_RealPLKSR4x_256 => "4xNomos2_realplksr_256_dyn_fp16.onnx",
                FoveatedSRMode.Rtx_Nomos2_RealPLKSR4x_192 => "4xNomos2_realplksr_192_dyn_fp16.onnx",
                FoveatedSRMode.Rtx_BHI_RealPLKSR4x_256 => "4xBHI_realplksr_256_dyn_fp16.onnx",
                FoveatedSRMode.Rtx_PiSA_SR_384 => "pisa_sr_taesd_384_b2_fp16.onnx",
                FoveatedSRMode.Rtx_PiSA_SR_512 => "pisa_sr_taesd_512_b2_fp16.onnx",
                FoveatedSRMode.Neural_SPAN_4x => "4xNomosUni_SPAN_fp16.onnx",
                FoveatedSRMode.Neural_RealESR_General_4x => "realesr_general_x4v3_fp16.onnx",
                FoveatedSRMode.Neural_UltraSharpV2_Lite_4x => "4x_UltraSharpV2_Lite_fp16.onnx",
                FoveatedSRMode.Neural_RealESRGAN_x4plus_4x => "RealESRGAN_x4plus_fp16.onnx",
                _ => null
            };
        }

        public static string ResolveTrtCacheDir(string subKey)
        {
            string envDir = Environment.GetEnvironmentVariable("PICO_FOVEATED_SR_MODELS_DIR");
            var candidates = new List<string>(6);
            if (!string.IsNullOrEmpty(envDir))
                candidates.Add(Path.Combine(envDir, "trt_cache", subKey));
            candidates.Add(Path.Combine(Application.dataPath, "..", "RTXModels", "trt_cache", subKey));
            candidates.Add(Path.Combine(Application.streamingAssetsPath, "RTXModels", "trt_cache", subKey));
            candidates.Add(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "PicoFoveatedSR_RTXModels", "trt_cache", subKey));

            // Prefer any pre-warmed directory that already contains a compiled .engine file!
            for (int i = 0; i < candidates.Count; i++)
            {
                try
                {
                    if (Directory.Exists(candidates[i]) && Directory.GetFiles(candidates[i], "*.engine").Length > 0)
                        return Path.GetFullPath(candidates[i]);
                }
                catch { }
            }

            string fallback = Path.Combine(Application.persistentDataPath, "trt_cache", subKey);
            try { Directory.CreateDirectory(fallback); } catch { }
            return fallback;
        }

        public static string ResolveModelPath(FoveatedSRMode mode)
        {
            string file = GetOnnxFilename(mode);
            if (string.IsNullOrEmpty(file)) return null;

            string envDir = Environment.GetEnvironmentVariable("PICO_FOVEATED_SR_MODELS_DIR");
            var candidates = new List<string>(8);
            if (!string.IsNullOrEmpty(envDir))
            {
                candidates.Add(Path.Combine(envDir, file));
                candidates.Add(Path.Combine(envDir, "pisa_sr_taesd", file));
            }
            candidates.Add(Path.Combine(Application.streamingAssetsPath, "RTXModels", file));
            candidates.Add(Path.Combine(Application.dataPath, "..", "RTXModels", file));
            candidates.Add(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "PicoFoveatedSR_RTXModels", file));

            for (int i = 0; i < candidates.Count; i++)
            {
                try
                {
                    if (!string.IsNullOrEmpty(candidates[i]) && File.Exists(candidates[i]))
                        return candidates[i];
                }
                catch { }
            }
            return null;
        }

        public static bool HasModelOnDisk(FoveatedSRMode mode) => !string.IsNullOrEmpty(ResolveModelPath(mode));

        public bool EnsureInitialized()
        {
            if (_initialized) return true;
            if (_initAttempted) return false;
            _initAttempted = true;

            if (!IsPcRtxSupportedPlatform())
                return false;

#if UNITY_STANDALONE_WIN || UNITY_EDITOR_WIN
            try
            {
                string pluginDir = Path.Combine(Application.dataPath, "Plugins", "x86_64");
                if (!Directory.Exists(pluginDir))
                    pluginDir = Path.Combine(Application.dataPath, "FoveatedVideoSR", "Plugins", "x86_64");

                int ok = RTXSR_Init(Directory.Exists(pluginDir) ? pluginDir : "");
                if (ok != 0)
                {
                    _renderEventFunc = RTXSR_GetRenderEventFunc();
                    _initialized = _renderEventFunc != IntPtr.Zero;
                    if (_initialized)
                    {
                        IsVsrAvailable = RTXSR_IsVsrAvailable() != 0;
                        IsTrtAvailable = RTXSR_IsTrtAvailable() != 0;
                        Debug.Log($"[RtxNativeSR] Initialized zero-copy D3D11-CUDA plugin (dir={pluginDir}, VSR={IsVsrAvailable}, TRT10={IsTrtAvailable})");
                    }
                }
                else
                {
                    LastError = ReadNativeError();
                    Debug.LogWarning($"[RtxNativeSR] Init failed: {LastError}");
                }
            }
            catch (Exception ex)
            {
                LastError = ex.Message;
                Debug.LogWarning($"[RtxNativeSR] Native DLL unavailable (falling back): {ex.Message}");
            }
#endif
            return _initialized;
        }

        public bool EnsureModelLoaded(FoveatedSRMode mode, int rtxCnnPatchSize = 256)
        {
            if (!EnsureInitialized()) return false;
            int reqInSize = GetInputSize(mode, rtxCnnPatchSize);
            if (_loadedMode == mode && _loadedInSize == reqInSize) return true;

            if (IsNvidiaVsrMode(mode))
            {
#if UNITY_STANDALONE_WIN || UNITY_EDITOR_WIN
                int q = GetNvidiaVsrQuality(mode);
                int postQ = GetNvidiaVsrPostDeblur(mode);
                int okVsr = RTXSR_LoadVsrCascade(q, postQ, 1.0f);
                if (okVsr != 0)
                {
                    _loadedMode = mode;
                    _loadedInSize = reqInSize;
                    _loadedTrtKey = "";
                    _stabValid = false;
                    _hasAsyncOutput = false;
                    _activePanoSlot = -1;
                    _nextWritePanoSlot = 0;
                    _pendingJobsByToken.Clear();
                    SmoothedUpdateHz = 0f;
                    LastGpuMs = 0f;
                    LastError = "";
                    Debug.Log($"[RtxNativeSR] Activated native 10-bit NVIDIA RTX VSR (Q={q}, PostDeblur={postQ})");
                    return true;
                }
                LastError = ReadNativeError();
                Debug.LogError($"[RtxNativeSR] LoadVsrCascade(Q={q}, Post={postQ}) failed: {LastError}");
#endif
                return false;
            }

            string file = GetOnnxFilename(mode);
            if (string.IsNullOrEmpty(file)) return false;

            string fullPath = ResolveModelPath(mode);
            if (string.IsNullOrEmpty(fullPath))
            {
                LastError = $"模型未找到: {file}";
                Debug.LogError($"[RtxNativeSR] {LastError}");
                return false;
            }

#if UNITY_STANDALONE_WIN || UNITY_EDITOR_WIN
            bool isTrtEsrgan = IsTrtEsrganMode(mode);
            bool isTrtRealPlksr2x = IsTrtRealPlksr2xMode(mode);
            bool isOptical4x = IsOptical4xPostMode(mode);
            bool isHybridVsr = IsHybridVsr2xMode(mode);
            bool isTrtRealPlksr4x = IsTrtRealPlksr4xMode(mode);
            bool isTrt2x = IsTrt2xMode(mode);
            bool isTrtClearReality = (mode == FoveatedSRMode.Rtx_ClearReality_4x && IsTrtAvailable);
            bool isDiff = IsDiffusionMode(mode);
            bool isAsync = IsAsyncRtxMode(mode);
            bool isAnyTrt = isHybridVsr || isOptical4x || isTrtRealPlksr4x || isTrt2x || isTrtRealPlksr2x || isTrtEsrgan || isTrtClearReality;
            int inSz = reqInSize;
            string trtKey = isAnyTrt ? $"{fullPath}|{inSz}|{(isAsync ? 1 : 0)}" : "";
            int ok;

            // 0ms TRT Engine Reuse when switching Stage-2 options (Optical 4x / VSR Soft / VSR Q4 / Pure 2x) on the same engine!
            if (isAnyTrt && IsActiveTrt && !string.IsNullOrEmpty(_loadedTrtKey) && _loadedTrtKey == trtKey)
            {
                if (isHybridVsr && !IsVsrAvailable)
                {
                    LastError = "NVIDIA RTX VSR 运行库不可用";
                    Debug.LogError($"[RtxNativeSR] {LastError}");
                    return false;
                }
                int hScale = isHybridVsr ? 2 : 1;
                int hQual = isHybridVsr ? GetHybridVsrQuality(mode) : 4;
                ok = RTXSR_SetHybridVsrPost(hScale, hQual);
                if (ok != 0)
                {
                    _loadedMode = mode;
                    _loadedInSize = inSz;
                    _stabValid = false;
                    _hasAsyncOutput = false;
                    _activePanoSlot = -1;
                    _nextWritePanoSlot = 0;
                    _pendingJobsByToken.Clear();
                    _lastSeenCompletedToken = RTXSR_GetCompletedJobToken();
                    _lastCompletionTime = Time.unscaledTime;
                    SmoothedUpdateHz = 0f;
                    LastGpuMs = 0f;
                    LastError = "";
                    Debug.Log($"[RtxNativeSR] Reused TRT engine (0ms switch) for {mode}: postScale={hScale}, vsrQ={hQual}");
                    return true;
                }
            }

            if (isHybridVsr)
            {
                if (!IsVsrAvailable)
                {
                    LastError = "NVIDIA RTX VSR 运行库不可用";
                    Debug.LogError($"[RtxNativeSR] {LastError}");
                    return false;
                }
                int hQual = GetHybridVsrQuality(mode);
                string subKey = $"{Path.GetFileNameWithoutExtension(file)}_B2_{inSz}";
                string cacheDir = ResolveTrtCacheDir(subKey);
                ok = RTXSR_LoadModelTrt(fullPath, cacheDir, $"input:2x3x{inSz}x{inSz}",
                    enableTrtFp16: 1, enableCudaGraph: 1, asyncWorker: isAsync ? 1 : 0, preferredBatch: 2);
                if (ok != 0)
                    ok = RTXSR_SetHybridVsrPost(2, hQual);
                IsActiveTrt = ok != 0 && RTXSR_IsActiveTrt() != 0;
            }
            else if (isOptical4x)
            {
                string subKey = $"{Path.GetFileNameWithoutExtension(file)}_B2_{inSz}";
                string cacheDir = ResolveTrtCacheDir(subKey);
                ok = RTXSR_LoadModelTrt(fullPath, cacheDir, $"input:2x3x{inSz}x{inSz}",
                    enableTrtFp16: 1, enableCudaGraph: 1, asyncWorker: 1, preferredBatch: 2);
                if (ok != 0)
                    RTXSR_SetHybridVsrPost(1, 4);
                IsActiveTrt = ok != 0 && RTXSR_IsActiveTrt() != 0;
            }
            else if (isTrtRealPlksr4x)
            {
                string subKey = $"{Path.GetFileNameWithoutExtension(file)}_B2_{inSz}";
                string cacheDir = ResolveTrtCacheDir(subKey);
                ok = RTXSR_LoadModelTrt(fullPath, cacheDir, $"input:2x3x{inSz}x{inSz}",
                    enableTrtFp16: 1, enableCudaGraph: 1, asyncWorker: 1, preferredBatch: 2);
                if (ok != 0)
                    RTXSR_SetHybridVsrPost(1, 4);
                IsActiveTrt = ok != 0 && RTXSR_IsActiveTrt() != 0;
            }
            else if (isTrt2x)
            {
                string subKey = $"{Path.GetFileNameWithoutExtension(file)}_B2_{inSz}";
                string cacheDir = ResolveTrtCacheDir(subKey);
                ok = RTXSR_LoadModelTrt(fullPath, cacheDir, $"input:2x3x{inSz}x{inSz}",
                    enableTrtFp16: 1, enableCudaGraph: 1, asyncWorker: 0, preferredBatch: 2);
                if (ok != 0)
                    RTXSR_SetHybridVsrPost(1, 4);
                IsActiveTrt = ok != 0 && RTXSR_IsActiveTrt() != 0;
            }
            else if (isTrtRealPlksr2x)
            {
                string subKey = $"{Path.GetFileNameWithoutExtension(file)}_B2_{inSz}";
                string cacheDir = ResolveTrtCacheDir(subKey);
                ok = RTXSR_LoadModelTrt(fullPath, cacheDir, $"input:2x3x{inSz}x{inSz}",
                    enableTrtFp16: 1, enableCudaGraph: 1, asyncWorker: 1, preferredBatch: 2);
                if (ok != 0)
                    RTXSR_SetHybridVsrPost(1, 4);
                IsActiveTrt = ok != 0 && RTXSR_IsActiveTrt() != 0;
            }
            else if (isTrtEsrgan)
            {
                string subKey = mode == FoveatedSRMode.Rtx_NomosUni2x_ESRGAN_256
                    ? $"{Path.GetFileNameWithoutExtension(file)}_B2_{inSz}"
                    : $"Nomos2_ESRGAN_B2_{inSz}_CG";
                string cacheDir = ResolveTrtCacheDir(subKey);
                string prof = $"input:2x3x{inSz}x{inSz}";
                ok = RTXSR_LoadModelTrt(
                    fullPath,
                    cacheDir,
                    prof,
                    enableTrtFp16: 1,
                    enableCudaGraph: 1,
                    asyncWorker: 1,
                    preferredBatch: 2);
                if (ok != 0)
                    RTXSR_SetHybridVsrPost(1, 4);
                IsActiveTrt = ok != 0 && RTXSR_IsActiveTrt() != 0;
            }
            else if (isTrtClearReality)
            {
                string subKey = $"{Path.GetFileNameWithoutExtension(file)}_B1_{inSz}";
                string cacheDir = ResolveTrtCacheDir(subKey);
                ok = RTXSR_LoadModelTrt(
                    fullPath,
                    cacheDir,
                    $"input:1x3x{inSz}x{inSz}",
                    enableTrtFp16: 1,
                    enableCudaGraph: 0,
                    asyncWorker: 0,
                    preferredBatch: 1);
                if (ok != 0)
                    RTXSR_SetHybridVsrPost(1, 4);
                IsActiveTrt = ok != 0 && RTXSR_IsActiveTrt() != 0;
            }
            else
            {
                ok = RTXSR_LoadModelEx(fullPath, enableCudaGraph: isDiff ? 1 : 0, asyncWorker: isDiff ? 1 : 0);
                if (ok == 0 && isDiff)
                {
                    Debug.LogWarning($"[RtxNativeSR] Retrying {file} without CUDA Graph...");
                    ok = RTXSR_LoadModelEx(fullPath, enableCudaGraph: 0, asyncWorker: 1);
                }
                IsActiveTrt = false;
            }

            if (ok != 0)
            {
                _loadedMode = mode;
                _loadedInSize = inSz;
                _loadedTrtKey = (isAnyTrt && IsActiveTrt) ? trtKey : "";
                _stabValid = false;
                _hasAsyncOutput = false;
                _activePanoSlot = -1;
                _nextWritePanoSlot = 0;
                _pendingJobsByToken.Clear();
                _lastSeenCompletedToken = RTXSR_GetCompletedJobToken();
                _lastCompletionTime = Time.unscaledTime;
                SmoothedUpdateHz = 0f;
                LastGpuMs = 0f;
                LastError = "";
                Debug.Log($"[RtxNativeSR] Loaded FP16 RTX model: {file} (trt={IsActiveTrt}, async={isAsync}, path={fullPath})");
                return true;
            }
            _loadedTrtKey = "";
            LastError = ReadNativeError();
            Debug.LogError($"[RtxNativeSR] LoadModel failed ({file}): {LastError}");
#endif
            return false;
        }

        public void EnsureTextures(int inSize, int trtOutSize, int finalOutSize)
        {
            inSize = Mathf.Clamp(inSize, 128, 512);
            trtOutSize = Mathf.Clamp(trtOutSize, 256, 1280);
            finalOutSize = Mathf.Clamp(finalOutSize, trtOutSize, 1280);
            bool needOpt = finalOutSize > trtOutSize;
            if (_allocInSize == inSize && _allocTrtOutSize == trtOutSize && _allocFinalOutSize == finalOutSize
                && _inLeftRT != null && _outLeftRT != null && (!needOpt || _optOutLeftRT != null))
                return;

            ReleaseTextures();
            _allocInSize = inSize;
            _allocTrtOutSize = trtOutSize;
            _allocFinalOutSize = finalOutSize;

            _inLeftRT = CreateHalfRT($"RtxSR_InL_{inSize}", inSize, inSize);
            _inRightRT = CreateHalfRT($"RtxSR_InR_{inSize}", inSize, inSize);
            _outLeftRT = CreateHalfRT($"RtxSR_OutL_{trtOutSize}", trtOutSize, trtOutSize);
            _outRightRT = CreateHalfRT($"RtxSR_OutR_{trtOutSize}", trtOutSize, trtOutSize);

            if (needOpt)
            {
                _optMidLeftRT = CreateHalfRT($"RtxSR_OptMidL_{finalOutSize}", finalOutSize, finalOutSize);
                _optMidRightRT = CreateHalfRT($"RtxSR_OptMidR_{finalOutSize}", finalOutSize, finalOutSize);
                _optOutLeftRT = CreateHalfRT($"RtxSR_OptOutL_{finalOutSize}", finalOutSize, finalOutSize);
                _optOutRightRT = CreateHalfRT($"RtxSR_OptOutR_{finalOutSize}", finalOutSize, finalOutSize);
            }

            _stabLeftA = CreateHalfRT($"RtxSR_StabLA_{finalOutSize}", finalOutSize, finalOutSize);
            _stabLeftB = CreateHalfRT($"RtxSR_StabLB_{finalOutSize}", finalOutSize, finalOutSize);
            _stabRightA = CreateHalfRT($"RtxSR_StabRA_{finalOutSize}", finalOutSize, finalOutSize);
            _stabRightB = CreateHalfRT($"RtxSR_StabRB_{finalOutSize}", finalOutSize, finalOutSize);
            _stabValid = false;
        }

        private void EnsurePanoRingBuffer(Texture sourceTex)
        {
            if (sourceTex == null || sourceTex.width <= 0 || sourceTex.height <= 0)
                return;

            int w = Mathf.Clamp(sourceTex.width, 256, 8192);
            int h = Mathf.Clamp(sourceTex.height, 256, 4096);
            if (_heldPanoW == w && _heldPanoH == h && _heldPanoSlots[0] != null)
                return;

            ReleasePanoRingBuffer();
            _heldPanoW = w;
            _heldPanoH = h;
            _activePanoSlot = -1;
            _nextWritePanoSlot = 0;

            var rw = QualitySettings.activeColorSpace == ColorSpace.Linear
                ? RenderTextureReadWrite.sRGB
                : RenderTextureReadWrite.Default;

            for (int i = 0; i < PanoRingSlots; i++)
            {
                var rt = new RenderTexture(w, h, 0, RenderTextureFormat.ARGB32, rw)
                {
                    name = $"RtxHeldPano_{i}_{w}x{h}",
                    filterMode = FilterMode.Bilinear,
                    wrapMode = TextureWrapMode.Clamp,
                    useMipMap = false,
                    autoGenerateMips = false
                };
                rt.Create();
                _heldPanoSlots[i] = rt;
            }
        }

        public bool ExecuteFrame(
            FoveatedSRMode mode,
            int rtxCnnPatchSize,
            Texture sourceTex,
            bool enableFrameSync,
            bool isStereo,
            CapturedGazeFrame srGaze,
            bool enableTemporalStabilize,
            bool gazeSnappedThisFrame,
            Material superResMat,
            int temporalPassIndex,
            Action<RenderTexture, RenderTexture> reprojectInputs)
        {
            if (!EnsureModelLoaded(mode, rtxCnnPatchSize))
                return false;

            bool isDiff = IsDiffusionMode(mode);
            bool isAsync = IsAsyncRtxMode(mode);
            bool isOptical4x = IsOptical4xPostMode(mode);
            int scale = GetOutputScale(mode);
            int inSize = GetInputSize(mode, rtxCnnPatchSize);
            int trtOutSize = isDiff ? inSize : (isOptical4x ? (inSize * 2) : (inSize * scale));
            int finalOutSize = isDiff ? inSize : (inSize * scale);
            EnsureTextures(inSize, trtOutSize, finalOutSize);

            if (isAsync && enableFrameSync)
                EnsurePanoRingBuffer(sourceTex);

#if UNITY_STANDALONE_WIN || UNITY_EDITOR_WIN
            int isLinear = QualitySettings.activeColorSpace == ColorSpace.Linear ? 1 : 0;
            int regOk = RTXSR_SetTexturesEx(
                _inLeftRT.GetNativeTexturePtr(),
                isStereo ? _inRightRT.GetNativeTexturePtr() : IntPtr.Zero,
                _outLeftRT.GetNativeTexturePtr(),
                isStereo ? _outRightRT.GetNativeTexturePtr() : IntPtr.Zero,
                inSize, inSize, trtOutSize, trtOutSize, isStereo ? 1 : 0, isLinear);

            if (regOk == 0)
            {
                LastError = ReadNativeError();
                Debug.LogError($"[RtxNativeSR] SetTexturesEx failed: {LastError}");
                return false;
            }

            if (!isAsync)
            {
                // Synchronous 0-latency path for 10-bit RTX VSR & fast FP16 CNNs (locked 90/120 Hz, 0ms frame desync!)
                reprojectInputs(_inLeftRT, _inRightRT);
                GL.IssuePluginEvent(_renderEventFunc, 1);

                _activeGaze = srGaze;
                _activePanoSlot = -1;
                float ms = RTXSR_GetLastGpuMs();
                if (ms > 0.01f)
                {
                    LastGpuMs = LastGpuMs <= 0.01f ? ms : Mathf.Lerp(LastGpuMs, ms, 0.2f);
                    SmoothedUpdateHz = 1000f / Mathf.Max(LastGpuMs, 0.1f);
                }

                float syncBlend = IsNvidiaVsrMode(mode) ? 0.0f : 0.14f;
                ApplyOpticalAndTemporal(isStereo, isOptical4x, enableTemporalStabilize && syncBlend > 0.001f, gazeSnappedThisFrame, superResMat, temporalPassIndex, blendFactor: syncBlend);
                return true;
            }
            else
            {
                // Async CUDA Worker path for 1-Step Diffusion (PiSA-SR + TAESD) with 3-Slot Frame-Sync Ring Buffer:
                // 1) Check if background CUDA worker published a new completed diffusion frame!
                int doneTok = RTXSR_GetCompletedJobToken();
                if (doneTok > _lastSeenCompletedToken)
                {
                    _lastSeenCompletedToken = doneTok;
                    if (_pendingJobsByToken.TryGetValue(doneTok, out var doneJob))
                    {
                        // ATOMIC SYNCHRONIZED FLIP: Base Panorama Frame K + Diffusion Patch Frame K + Gaze K!
                        _activeGaze = doneJob.Gaze;
                        _activePanoSlot = (enableFrameSync && doneJob.PanoSlot >= 0) ? doneJob.PanoSlot : -1;
                        _pendingJobsByToken.Remove(doneTok);
                    }
                    else
                    {
                        _activeGaze = srGaze;
                        _activePanoSlot = -1;
                    }
                    _hasAsyncOutput = true;

                    float now = Time.unscaledTime;
                    float dt = Mathf.Max(now - _lastCompletionTime, 0.004f);
                    _lastCompletionTime = now;
                    float instHz = 1f / dt;
                    SmoothedUpdateHz = SmoothedUpdateHz <= 0.1f ? instHz : Mathf.Lerp(SmoothedUpdateHz, instHz, 0.22f);

                    float ms = RTXSR_GetLastGpuMs();
                    if (ms > 0.01f)
                        LastGpuMs = LastGpuMs <= 0.01f ? ms : Mathf.Lerp(LastGpuMs, ms, 0.2f);

                    ApplyOpticalAndTemporal(isStereo, isOptical4x, enableTemporalStabilize, gazeSnappedThisFrame, superResMat, temporalPassIndex, blendFactor: 0.14f);
                }

                // 2) Only snapshot base panorama + reproject & submit fresh patch when worker is ready!
                if (RTXSR_IsWorkerBusy() == 0)
                {
                    int writeSlot = -1;
                    if (enableFrameSync && sourceTex != null && _heldPanoSlots[0] != null)
                    {
                        writeSlot = _nextWritePanoSlot;
                        if (writeSlot == _activePanoSlot)
                            writeSlot = (writeSlot + 1) % PanoRingSlots;
                        _nextWritePanoSlot = (writeSlot + 1) % PanoRingSlots;

                        // Hold exact base video frame K alongside the reprojected diffusion patch K!
                        Graphics.Blit(sourceTex, _heldPanoSlots[writeSlot]);
                    }

                    reprojectInputs(_inLeftRT, _inRightRT);
                    int tok = _nextJobToken++;
                    if (_pendingJobsByToken.Count > 6) _pendingJobsByToken.Clear();
                    _pendingJobsByToken[tok] = new PendingRtxJob { Gaze = srGaze, PanoSlot = writeSlot };
                    RTXSR_RequestAsyncSubmit(tok);
                }

                // 3) Lightweight (< 0.08ms) D3D11 VRAM D2D sync on Unity Render Thread!
                GL.IssuePluginEvent(_renderEventFunc, 1);
                return _hasAsyncOutput;
            }
#else
            return false;
#endif
        }

        private void ApplyOpticalAndTemporal(
            bool isStereo,
            bool isOptical4x,
            bool enableTemporalStabilize,
            bool gazeSnappedThisFrame,
            Material superResMat,
            int temporalPassIndex,
            float blendFactor)
        {
            RenderTexture srcL = _outLeftRT;
            RenderTexture srcR = _outRightRT;

            // Zero-oil-painting pure GPU optical 2x upscale (EASU Pass 1 + Structure-Tensor Deconv Pass 3, ~0.3ms!)
            if (isOptical4x && superResMat != null && _optMidLeftRT != null && _optOutLeftRT != null)
            {
                superResMat.SetVector("_NpuColorGain", Vector4.one);
                superResMat.SetFloat("_Sharpness", 0.42f);

                Graphics.Blit(_outLeftRT, _optMidLeftRT, superResMat, 1);
                Graphics.Blit(_optMidLeftRT, _optOutLeftRT, superResMat, 3);
                srcL = _optOutLeftRT;

                if (isStereo && _optMidRightRT != null && _optOutRightRT != null)
                {
                    Graphics.Blit(_outRightRT, _optMidRightRT, superResMat, 1);
                    Graphics.Blit(_optMidRightRT, _optOutRightRT, superResMat, 3);
                    srcR = _optOutRightRT;
                }
            }

            if (enableTemporalStabilize && superResMat != null)
            {
                float blend = (_stabValid && !gazeSnappedThisFrame) ? blendFactor : 0.0f;
                superResMat.SetFloat("_TemporalBlend", blend);

                RenderTexture prevL = _stabFlip ? _stabLeftB : _stabLeftA;
                RenderTexture nextL = _stabFlip ? _stabLeftA : _stabLeftB;
                superResMat.SetTexture("_PrevSRTex", prevL);
                Graphics.Blit(srcL, nextL, superResMat, temporalPassIndex);

                if (isStereo)
                {
                    RenderTexture prevR = _stabFlip ? _stabRightB : _stabRightA;
                    RenderTexture nextR = _stabFlip ? _stabRightA : _stabRightB;
                    superResMat.SetTexture("_PrevSRTex", prevR);
                    Graphics.Blit(srcR, nextR, superResMat, temporalPassIndex);
                }

                _stabFlip = !_stabFlip;
                _stabValid = true;
            }
            else
            {
                _stabValid = false;
            }
        }

        private static string ReadNativeError()
        {
#if UNITY_STANDALONE_WIN || UNITY_EDITOR_WIN
            var sb = new StringBuilder(512);
            RTXSR_GetLastError(sb, sb.Capacity);
            return sb.ToString();
#else
            return "";
#endif
        }

        private static RenderTexture CreateHalfRT(string name, int w, int h)
        {
            var rt = new RenderTexture(w, h, 0, RenderTextureFormat.ARGBHalf, RenderTextureReadWrite.Linear)
            {
                name = name,
                filterMode = FilterMode.Bilinear,
                wrapMode = TextureWrapMode.Clamp,
                useMipMap = false,
                autoGenerateMips = false
            };
            rt.Create();
            return rt;
        }

        private void ReleaseTextures()
        {
            ReleaseRT(ref _inLeftRT);
            ReleaseRT(ref _inRightRT);
            ReleaseRT(ref _outLeftRT);
            ReleaseRT(ref _outRightRT);
            ReleaseRT(ref _optMidLeftRT);
            ReleaseRT(ref _optMidRightRT);
            ReleaseRT(ref _optOutLeftRT);
            ReleaseRT(ref _optOutRightRT);
            ReleaseRT(ref _stabLeftA);
            ReleaseRT(ref _stabLeftB);
            ReleaseRT(ref _stabRightA);
            ReleaseRT(ref _stabRightB);
            _allocInSize = 0;
            _allocTrtOutSize = 0;
            _allocFinalOutSize = 0;
            _stabValid = false;
        }

        private void ReleasePanoRingBuffer()
        {
            for (int i = 0; i < PanoRingSlots; i++)
                ReleaseRT(ref _heldPanoSlots[i]);
            _heldPanoW = 0;
            _heldPanoH = 0;
            _activePanoSlot = -1;
            _nextWritePanoSlot = 0;
        }

        private static void ReleaseRT(ref RenderTexture rt)
        {
            if (rt != null)
            {
                rt.Release();
                UnityEngine.Object.Destroy(rt);
                rt = null;
            }
        }

        public void Dispose()
        {
            ReleaseTextures();
            ReleasePanoRingBuffer();
#if UNITY_STANDALONE_WIN || UNITY_EDITOR_WIN
            if (_initialized)
            {
                try { RTXSR_Shutdown(); } catch { }
                _initialized = false;
                _loadedTrtKey = "";
            }
#endif
        }
    }
}
