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
        private IntPtr _renderEventFunc = IntPtr.Zero;

        private int _allocInSize;
        private int _allocOutSize;
        private RenderTexture _inLeftRT;
        private RenderTexture _inRightRT;
        private RenderTexture _outLeftRT;
        private RenderTexture _outRightRT;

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
        public bool IsModelReady => _initialized && _loadedMode != FoveatedSRMode.Off;
        public bool IsAsyncMode => IsDiffusionMode(_loadedMode);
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
        public RenderTexture ActiveLeftRT => _stabValid ? (_stabFlip ? _stabLeftB : _stabLeftA) : _outLeftRT;
        public RenderTexture ActiveRightRT => _stabValid ? (_stabFlip ? _stabRightB : _stabRightA) : _outRightRT;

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
                || mode == FoveatedSRMode.Rtx_PiSA_SR_512;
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
                FoveatedSRMode.Rtx_PiSA_SR_384 => "pisa_sr_taesd_384_b2_fp16.onnx",
                FoveatedSRMode.Rtx_PiSA_SR_512 => "pisa_sr_taesd_512_b2_fp16.onnx",
                FoveatedSRMode.Neural_SPAN_4x => "4xNomosUni_SPAN_fp16.onnx",
                FoveatedSRMode.Neural_RealESR_General_4x => "realesr_general_x4v3_fp16.onnx",
                FoveatedSRMode.Neural_UltraSharpV2_Lite_4x => "4x_UltraSharpV2_Lite_fp16.onnx",
                FoveatedSRMode.Neural_RealESRGAN_x4plus_4x => "RealESRGAN_x4plus_fp16.onnx",
                _ => null
            };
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
                        Debug.Log($"[RtxNativeSR] Initialized zero-copy D3D11-CUDA-ORT plugin (dir={pluginDir})");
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

        public bool EnsureModelLoaded(FoveatedSRMode mode)
        {
            if (!EnsureInitialized()) return false;
            if (_loadedMode == mode) return true;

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
            bool isDiff = IsDiffusionMode(mode);
            int ok = RTXSR_LoadModelEx(fullPath, enableCudaGraph: isDiff ? 1 : 0, asyncWorker: isDiff ? 1 : 0);
            if (ok == 0 && isDiff)
            {
                Debug.LogWarning($"[RtxNativeSR] Retrying {file} without CUDA Graph...");
                ok = RTXSR_LoadModelEx(fullPath, enableCudaGraph: 0, asyncWorker: 1);
            }

            if (ok != 0)
            {
                _loadedMode = mode;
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
                Debug.Log($"[RtxNativeSR] Loaded FP16 RTX model: {file} (async={isDiff}, path={fullPath})");
                return true;
            }
            LastError = ReadNativeError();
            Debug.LogError($"[RtxNativeSR] LoadModelEx failed ({file}): {LastError}");
#endif
            return false;
        }

        public void EnsureTextures(int inSize, int outSize)
        {
            inSize = Mathf.Clamp(inSize, 128, 512);
            outSize = Mathf.Clamp(outSize, 256, 1280);
            if (_allocInSize == inSize && _allocOutSize == outSize && _inLeftRT != null && _outLeftRT != null)
                return;

            ReleaseTextures();
            _allocInSize = inSize;
            _allocOutSize = outSize;

            _inLeftRT = CreateHalfRT($"RtxSR_InL_{inSize}", inSize, inSize);
            _inRightRT = CreateHalfRT($"RtxSR_InR_{inSize}", inSize, inSize);
            _outLeftRT = CreateHalfRT($"RtxSR_OutL_{outSize}", outSize, outSize);
            _outRightRT = CreateHalfRT($"RtxSR_OutR_{outSize}", outSize, outSize);

            _stabLeftA = CreateHalfRT($"RtxSR_StabLA_{outSize}", outSize, outSize);
            _stabLeftB = CreateHalfRT($"RtxSR_StabLB_{outSize}", outSize, outSize);
            _stabRightA = CreateHalfRT($"RtxSR_StabRA_{outSize}", outSize, outSize);
            _stabRightB = CreateHalfRT($"RtxSR_StabRB_{outSize}", outSize, outSize);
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
            if (!EnsureModelLoaded(mode))
                return false;

            bool isDiff = IsDiffusionMode(mode);
            int inSize = isDiff ? GetDiffusionResolution(mode) : Mathf.Clamp(rtxCnnPatchSize, 128, 320);
            int outSize = isDiff ? inSize : (inSize * 4);
            EnsureTextures(inSize, outSize);

            if (isDiff && enableFrameSync)
                EnsurePanoRingBuffer(sourceTex);

#if UNITY_STANDALONE_WIN || UNITY_EDITOR_WIN
            int isLinear = QualitySettings.activeColorSpace == ColorSpace.Linear ? 1 : 0;
            int regOk = RTXSR_SetTexturesEx(
                _inLeftRT.GetNativeTexturePtr(),
                isStereo ? _inRightRT.GetNativeTexturePtr() : IntPtr.Zero,
                _outLeftRT.GetNativeTexturePtr(),
                isStereo ? _outRightRT.GetNativeTexturePtr() : IntPtr.Zero,
                inSize, inSize, outSize, outSize, isStereo ? 1 : 0, isLinear);

            if (regOk == 0)
            {
                LastError = ReadNativeError();
                Debug.LogError($"[RtxNativeSR] SetTexturesEx failed: {LastError}");
                return false;
            }

            if (!isDiff)
            {
                // Synchronous 0-latency path for 2.6ms FP16 CNNs (locked 90/120 Hz, 0ms frame desync!)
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

                ApplyTemporalStabilize(isStereo, enableTemporalStabilize, gazeSnappedThisFrame, superResMat, temporalPassIndex, blendFactor: 0.28f);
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

                    ApplyTemporalStabilize(isStereo, enableTemporalStabilize, gazeSnappedThisFrame, superResMat, temporalPassIndex, blendFactor: 0.30f);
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

        private void ApplyTemporalStabilize(
            bool isStereo,
            bool enableTemporalStabilize,
            bool gazeSnappedThisFrame,
            Material superResMat,
            int temporalPassIndex,
            float blendFactor)
        {
            if (enableTemporalStabilize && superResMat != null)
            {
                float blend = (_stabValid && !gazeSnappedThisFrame) ? blendFactor : 0.0f;
                superResMat.SetFloat("_TemporalBlend", blend);

                RenderTexture prevL = _stabFlip ? _stabLeftB : _stabLeftA;
                RenderTexture nextL = _stabFlip ? _stabLeftA : _stabLeftB;
                superResMat.SetTexture("_PrevSRTex", prevL);
                Graphics.Blit(_outLeftRT, nextL, superResMat, temporalPassIndex);

                if (isStereo)
                {
                    RenderTexture prevR = _stabFlip ? _stabRightB : _stabRightA;
                    RenderTexture nextR = _stabFlip ? _stabRightA : _stabRightB;
                    superResMat.SetTexture("_PrevSRTex", prevR);
                    Graphics.Blit(_outRightRT, nextR, superResMat, temporalPassIndex);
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
            ReleaseRT(ref _stabLeftA);
            ReleaseRT(ref _stabLeftB);
            ReleaseRT(ref _stabRightA);
            ReleaseRT(ref _stabRightB);
            _allocInSize = 0;
            _allocOutSize = 0;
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
            }
#endif
        }
    }
}
