using System.IO;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.Video;

namespace PicoFoveatedSR
{
    public enum FoveatedSRMode
    {
        Off = 0,
        EdgeDirectedEASU_RCAS = 1,
        NeuralLumaSR_RCAS = 2,
        ArtCNN_C4F16_DS_2x = 3,
        ArtCNN_DS_Neutral_4x = 4,
        Neural_SPAN_4x = 5,
        Neural_RealESR_General_4x = 6,
        Neural_UltraSharpV2_Lite_4x = 7,
        Neural_RealESRGAN_x4plus_4x = 8,
        Npu_RealESR_x4v3_W8A8 = 9,
        Npu_SESR_M5_W8A8 = 10,
        Npu_QuickSRNet_W8A8 = 11,
        Npu_SPAN_128_FP16 = 12,
        Npu_SPAN_192_FP16 = 13,
        Npu_SPAN_256_FP16 = 14,
        Npu_RealESR_x4v3_FP16 = 15,
        Npu_LiveAction_2x_288 = 16,
        Npu_MoSR_HQ_128 = 17,
        Npu_MoSR_HQ_160 = 18,
        Npu_UltraSharpV2_Lite_128 = 19,
        Npu_SPAN_LDL_2x_288 = 20,
        Npu_Compact_2x_288 = 21,
        Npu_Compact_2x_256_W8A8 = 22,
        Npu_Compact_2x_288_W8A8 = 23,
        Npu_SPAN_LDL_2x_256_W8A8 = 24,
        Npu_LiveAction_2x_256_W8A8 = 25,
        Npu_LSDIR_C3_4x_192_W8A8 = 26,
        Npu_LSDIR_C3_4x_224_W8A8 = 27,
        Npu_LSDIR_C3_4x_256_W8A8 = 28,
        Npu_ClearReality_4x_192_FP16 = 29,
        Npu_Compact_2x_320_W8A8 = 30,
        Npu_ClearReality_4x_192_W8A16 = 31,
        Npu_ClearReality_4x_160_W8A16 = 32,
        Npu_ClearReality_4x_144_W8A16 = 33,
        Npu_ClearReality_4x_160_FP16 = 34,
        Npu_ClearReality_4x_144_FP16 = 35,
        Rtx_ClearReality_4x = 36,
        Rtx_PiSA_SR_384 = 37,
        Rtx_PiSA_SR_512 = 38,
        Rtx_NvidiaVsr_Q4 = 39,
        Rtx_NvidiaVsr_Q3 = 40,
        Rtx_NvidiaVsr_HighBitrate = 41,
        Rtx_NvidiaVsr_Q4_DeblurHigh = 42,
        Rtx_NvidiaVsr_Q4_DeblurUltra = 43,
        Rtx_NvidiaVsr_Q4_DeblurMed = 44,
        Rtx_Nomos2_ESRGAN_TRT_128 = 45,
        Rtx_Nomos2_ESRGAN_TRT_160 = 46,
        Rtx_NomosUni2x_SPAN_256 = 47,
        Rtx_NomosUni2x_SPAN_320 = 48,
        Rtx_NomosUni2x_ESRGAN_256 = 49,
        Rtx_RealPLKSR2x_NN_256 = 50,
        Rtx_RealPLKSR2x_Real_256 = 51,
        Rtx_RealPLKSR2x_NN_320 = 52,
        Rtx_RealPLKSR2x_NN_PlusVsr4x = 53,
        Rtx_NomosUni2x_PlusVsr4x = 54,
        Rtx_Nomos2_RealPLKSR4x_256 = 55,
        Rtx_Nomos2_RealPLKSR4x_192 = 56,
        Rtx_BHI_RealPLKSR4x_256 = 57,
        Rtx_RealPLKSR2x_192_Optical4x = 58,
        Rtx_RealPLKSR2x_256_Optical4x = 59,
        Rtx_RealPLKSR2x_192_PlusVsrSoft = 60,
        Rtx_RealPLKSR2x_256_PlusVsrSoft = 61
    }

    public enum PanoramicVideoLayout
    {
        Mono360 = 0,
        Stereo180_SBS = 1,
        Stereo360_OverUnder = 2
    }

    /// <summary>
    /// End-to-end Foveated Video Super-Resolution pipeline for PICO Space Pro:
    ///   - Fast single-frame GPU shader modes (EASU 2x, Neural-Luma 4x)
    ///   - Real trained ONNX/Sentis 4x neural models via Unity.InferenceEngine GPUCompute:
    ///       4xNomosUni_SPAN (1.6MB), realesr-general-x4v3 (4.7MB),
    ///       4x-UltraSharpV2_Lite (28.4MB RealPLKSR), RealESRGAN_x4plus (64MB RRDBNet)
    ///   - Time-sliced async scheduling + gaze-locked double buffering keeps VR head tracking smooth!
    /// </summary>
    public class FoveatedVideoSRPipeline : MonoBehaviour
    {
        public const int SRModeCount = 62;

        [Header("Core References")]
        public EyeGazeProvider gazeProvider;
        public Renderer panoramaSphereRenderer;
        public VideoPlayer videoPlayer;
        public VideoFileBrowserUI fileBrowser;

        [Header("Shaders")]
        public Shader reprojectShader;
        public Shader superResShader;
        public Shader compositeShader;

        [Header("Video Source")]
        [Tooltip("Optional local path or file name in StreamingAssets / /sdcard/Movies/. Leave blank to auto-search or use built-in test chart.")]
        public string videoFilePath = "";
        public PanoramicVideoLayout videoLayout = PanoramicVideoLayout.Mono360;
        public bool useTestChart = false;
        public bool HasSelectedMedia { get; private set; }

        [Header("Foveated SR Parameters")]
        public FoveatedSRMode srMode = FoveatedSRMode.ArtCNN_DS_Neutral_4x;

        [Tooltip("Shader-mode input reprojected foveal patch width/height (EASU / Neural-Luma).")]
        [Range(256, 768)]
        public int fovealPatchSize = 512;

        [Tooltip("Input patch size for fused 90 FPS ArtCNN compute shaders (256->512 for 2x, 192->768 for 4x).")]
        public int artCnn2xPatchSize = 256;
        public int artCnn4xPatchSize = 192;

        [Tooltip("Adreno Vulkan-safe input resolution for ONNX neural models (96->384, 128->512, 160->640; keeps compute groups < 65535).")]
        public int neuralPatchSize = 128;

        [Tooltip("PCVR RTX 5070 Ti input resolution for zero-copy FP16 neural models (192->768, 256->1024, 320->1280).")]
        public int rtxPatchSize = 256;

        [Header("Anti-Shimmering & Frame Sync (VR Stability)")]
        [Tooltip("Snaps gaze reprojection to discrete source-video texel steps with deadzone hysteresis to kill eye-jitter boiling.")]
        public bool enableTexelSnap = true;
        [Tooltip("Neighborhood-clamped temporal EMA (FSR2/DLSS style) to eliminate H.264 compression flicker with zero ghosting.")]
        public bool enableTemporalStabilize = true;
        [Tooltip("Frame-locked 3-slot panorama ring buffer: holds base video frame K until NPU SR frame K finishes, guaranteeing 0ms desync across the ring boundary!")]
        public bool enableFrameSync = true;
        [Tooltip("Perceptual luma-only 2-scale detail & RCAS clarity boost (0=Off, 0.25=Natural, 0.60=Crisp, 0.95=Aggressive).")]
        [Range(0f, 1f)]
        public float npuMicroContrast = 0.60f;
        [Tooltip("OpenXR eye-texture supersampling scale on standalone Android (unlocks PICO Space Pro's 4K Micro-OLED panel sharpness!).")]
        [Range(1.0f, 1.8f)]
        public float androidEyeResolutionScale = 1.45f;

        [Tooltip("Angular FOV (degrees) covered by the super-resolved foveal patch. 24-28 deg gives solid saccade margin.")]
        [Range(16f, 45f)]
        public float fovealFovDeg = 26f;

        [Tooltip("Angular FOV (degrees) for 128->512 Hexagon NPU modes (22 deg default balances spacious ring & crisp detail).")]
        [Range(12f, 34f)]
        public float npuFovDeg = 22f;

        [Tooltip("Suppresses H.265/AV1 compression blocking before shader upscale.")]
        [Range(0f, 1f)]
        public float deblockStrength = 0.25f;

        [Tooltip("RCAS / Neural-Luma shader sharpness strength.")]
        [Range(0f, 1f)]
        public float sharpness = 0.70f;

        [Range(0.15f, 0.46f)]
        public float featherInnerRadius = 0.24f;

        [Range(0.25f, 0.50f)]
        public float featherOuterRadius = 0.49f;

        [Header("Debug & Comparison")]
        public bool showFovealRing = false;
        public bool splitABCompare = false;
        public bool useBicubicReprojection = true;

        [Header("Stereo Ring & Convergence Depth")]
        [Tooltip("Perceived stereo depth (meters) of the gaze ring & per-eye 3D convergence. Lower to 0.5m for close-up VR180 scenes.")]
        [Range(0.4f, 15.0f)]
        public float ringDepthMeters = 1.5f;

        [Tooltip("Assumed IPD / VR180 camera stereo baseline in meters (typical ~0.064m).")]
        [Range(0.050f, 0.075f)]
        public float stereoBaselineMeters = 0.064f;

        public float SmoothedFps { get; private set; }
        public string ActiveMediaLabel { get; private set; } = "内置 4K/8K 模拟测试图";
        public bool IsPlayingVideo => !useTestChart && videoPlayer != null && videoPlayer.isPrepared;
        public bool IsVideoPaused => videoPlayer != null && !videoPlayer.isPlaying;
        public double VideoCurrentTime => (videoPlayer != null && videoPlayer.isPrepared) ? videoPlayer.time : 0.0;
        public double VideoDuration => (videoPlayer != null && videoPlayer.isPrepared) ? videoPlayer.length : 0.0;
        public bool IsPointerOverHud { get; set; }

        public bool IsCurrentModeNeural => NeuralSRInferenceRunner.IsNeuralMode(srMode);
        public bool IsCurrentModePcRtx => IsUsingPcRtx && (IsCurrentModeNeural || RtxNativeSRRunner.IsPcRtxOnlyMode(srMode));
        public bool IsCurrentModeRtxDiffusion => RtxNativeSRRunner.IsDiffusionMode(srMode);
        public bool IsCurrentModeRtxTrt => RtxNativeSRRunner.IsTrtEsrganMode(srMode);
        public bool IsCurrentModeRtxAsync => RtxNativeSRRunner.IsAsyncRtxMode(srMode);
        public bool IsCurrentModeArtCNN => srMode == FoveatedSRMode.ArtCNN_C4F16_DS_2x || srMode == FoveatedSRMode.ArtCNN_DS_Neutral_4x;
        public bool IsCurrentModeNpu => QualcommNpuSrRunner.IsNpuMode(srMode);
        public float ActiveFovDeg => IsCurrentModeNpu ? npuFovDeg : fovealFovDeg;
        public bool IsUsingPcRtx => _rtxRunner != null && _rtxRunner.IsAvailable;
        public bool IsRtxVsrAvailable => _rtxRunner != null && _rtxRunner.IsVsrAvailable;
        public float RtxLastGpuMs => _rtxRunner != null ? _rtxRunner.LastGpuMs : 0f;
        public float RtxUpdateHz => _rtxRunner != null ? _rtxRunner.SmoothedUpdateHz : 0f;
        public string RtxError => _rtxRunner != null ? _rtxRunner.LastError : "";

        public bool NpuIsLoading => _npuRunner != null && _npuRunner.IsLoading;
        public bool NpuIsFullAccel => _npuRunner != null && _npuRunner.IsFullAccel;
        public float NpuLastMs => _npuRunner != null ? _npuRunner.LastNpuMs : 0f;
        public float NpuUpdateHz => _npuRunner != null ? _npuRunner.SmoothedUpdateHz : 0f;
        public bool NpuHasOutput => _npuRunner != null && _npuRunner.HasCompletedOutput;
        public string NpuError => _npuRunner != null ? _npuRunner.LastError : "";

        public int ActiveInputPatchSize => srMode switch
        {
            FoveatedSRMode.ArtCNN_C4F16_DS_2x => artCnn2xPatchSize,
            FoveatedSRMode.ArtCNN_DS_Neutral_4x => artCnn4xPatchSize,
            _ => IsCurrentModeNpu ? QualcommNpuSrRunner.GetInputSize(srMode)
               : (IsCurrentModeNeural ? (IsUsingPcRtx ? rtxPatchSize : neuralPatchSize) : fovealPatchSize)
        };
        public int ActiveUpscaleFactor => srMode switch
        {
            FoveatedSRMode.Off => 1,
            FoveatedSRMode.EdgeDirectedEASU_RCAS => 2,
            FoveatedSRMode.ArtCNN_C4F16_DS_2x => 2,
            FoveatedSRMode.Npu_LiveAction_2x_288 => 2,
            FoveatedSRMode.Npu_SPAN_LDL_2x_288 => 2,
            FoveatedSRMode.Npu_Compact_2x_288 => 2,
            FoveatedSRMode.Npu_Compact_2x_256_W8A8 => 2,
            FoveatedSRMode.Npu_Compact_2x_288_W8A8 => 2,
            FoveatedSRMode.Npu_SPAN_LDL_2x_256_W8A8 => 2,
            FoveatedSRMode.Npu_LiveAction_2x_256_W8A8 => 2,
            FoveatedSRMode.Npu_Compact_2x_320_W8A8 => 2,
            _ => 4
        };

        public float NeuralUpdateHz => _neuralRunner != null ? _neuralRunner.SmoothedUpdateHz : 0f;
        public float NeuralLastJobMs => _neuralRunner != null ? _neuralRunner.LastJobMs : 0f;
        public float NeuralProgress01 => _neuralRunner != null ? _neuralRunner.CurrentJobProgress01 : 0f;
        public bool NeuralHasOutput => (IsUsingPcRtx && _rtxRunner.IsModelReady) || (_neuralRunner != null && _neuralRunner.HasCompletedOutput);
        public string NeuralError => IsUsingPcRtx ? RtxError : (_neuralRunner != null ? _neuralRunner.LastError : "");

        private NeuralSRInferenceRunner _neuralRunner;
        private RtxNativeSRRunner _rtxRunner;
        private ArtCNNComputeRunner _artCnnRunner;
        private QualcommNpuSrRunner _npuRunner;
        private FoveatedSRMode _lastActiveSRMode = FoveatedSRMode.Npu_SPAN_192_FP16;
        private RenderTexture _artCnnInRT;
        private int _allocArtCnnInSize;

        // Fixation-anchored deadzone state (prevents eye-tracker micro-jitter from boiling static/video frames!)
        private bool _hasSnappedGaze;
        private Vector3 _snappedGazeDir = Vector3.forward;

        private string _pendingVideoLabel = "";
        private bool _prevLeftSecondaryBtn;
        private bool _prevLeftTriggerBtn;
        private float _nextLeftSeekTime;

        private Material _reprojectMat;
        private Material _superResMat;
        private Material _compositeMat;

        private RenderTexture _patchRT;
        private RenderTexture _deblockRT;
        private RenderTexture _sr2xRT;
        private RenderTexture _sr4xTempRT;
        private RenderTexture _srOutLeftRT;
        private RenderTexture _srOutRightRT;

        private Texture2D _testChartTexture;
        private int _allocatedPatchSize;
        private int _allocatedScale;

        // XR button debounce state
        private bool _prevPrimaryBtn;
        private bool _prevSecondaryBtn;
        private bool _prevGripBtn;
        private bool _prevRightStickClick;
        private bool _prevLeftStickClick;

        private static readonly int[] NeuralPatchPresets = { 96, 128, 160 };
        private static readonly float[] RingDepthPresets = { 0.5f, 0.8f, 1.5f, 3.0f, 8.0f };

        private static readonly int PropMainTex = Shader.PropertyToID("_MainTex");
        private static readonly int PropFovealSRTexL = Shader.PropertyToID("_FovealSRTexL");
        private static readonly int PropFovealSRTexR = Shader.PropertyToID("_FovealSRTexR");
        private static readonly int PropGazeForward = Shader.PropertyToID("_GazeForward");
        private static readonly int PropGazeRight = Shader.PropertyToID("_GazeRight");
        private static readonly int PropGazeUp = Shader.PropertyToID("_GazeUp");
        private static readonly int PropGazeForwardL = Shader.PropertyToID("_GazeForwardL");
        private static readonly int PropGazeRightL = Shader.PropertyToID("_GazeRightL");
        private static readonly int PropGazeUpL = Shader.PropertyToID("_GazeUpL");
        private static readonly int PropGazeForwardR = Shader.PropertyToID("_GazeForwardR");
        private static readonly int PropGazeRightR = Shader.PropertyToID("_GazeRightR");
        private static readonly int PropGazeUpR = Shader.PropertyToID("_GazeUpR");
        private static readonly int PropTanHalfFov = Shader.PropertyToID("_TanHalfFov");
        private static readonly int PropSRGazeForward = Shader.PropertyToID("_SRGazeForward");
        private static readonly int PropSRGazeRight = Shader.PropertyToID("_SRGazeRight");
        private static readonly int PropSRGazeUp = Shader.PropertyToID("_SRGazeUp");
        private static readonly int PropSRGazeForwardL = Shader.PropertyToID("_SRGazeForwardL");
        private static readonly int PropSRGazeRightL = Shader.PropertyToID("_SRGazeRightL");
        private static readonly int PropSRGazeUpL = Shader.PropertyToID("_SRGazeUpL");
        private static readonly int PropSRGazeForwardR = Shader.PropertyToID("_SRGazeForwardR");
        private static readonly int PropSRGazeRightR = Shader.PropertyToID("_SRGazeRightR");
        private static readonly int PropSRGazeUpR = Shader.PropertyToID("_SRGazeUpR");
        private static readonly int PropSRTanHalfFov = Shader.PropertyToID("_SRTanHalfFov");
        private static readonly int PropVideoLayout = Shader.PropertyToID("_VideoLayout");
        private static readonly int PropEyeIndex = Shader.PropertyToID("_EyeIndex");
        private static readonly int PropUseBicubicInput = Shader.PropertyToID("_UseBicubicInput");
        private static readonly int PropUseEquirectCrop = Shader.PropertyToID("_UseEquirectCrop");
        private static readonly int PropCropRect = Shader.PropertyToID("_CropRect");
        private static readonly int PropCropStride = Shader.PropertyToID("_CropStride");
        private static readonly int PropSRUseEquirectCrop = Shader.PropertyToID("_SRUseEquirectCrop");
        private static readonly int PropSRCropRectL = Shader.PropertyToID("_SRCropRectL");
        private static readonly int PropSRCropRectR = Shader.PropertyToID("_SRCropRectR");
        private static readonly int PropDeblockStrength = Shader.PropertyToID("_DeblockStrength");
        private static readonly int PropSharpness = Shader.PropertyToID("_Sharpness");
        private static readonly int PropEnableSR = Shader.PropertyToID("_EnableSR");
        private static readonly int PropInnerRadius = Shader.PropertyToID("_InnerRadius");
        private static readonly int PropOuterRadius = Shader.PropertyToID("_OuterRadius");
        private static readonly int PropShowFovealRing = Shader.PropertyToID("_ShowFovealRing");
        private static readonly int PropSplitCompare = Shader.PropertyToID("_SplitCompare");

        private void Awake()
        {
            if (gazeProvider == null)
                gazeProvider = GetComponent<EyeGazeProvider>();

            _neuralRunner = new NeuralSRInferenceRunner();
            _artCnnRunner = new ArtCNNComputeRunner();
            _rtxRunner = new RtxNativeSRRunner();
            _npuRunner = new QualcommNpuSrRunner();

            if (_rtxRunner.EnsureInitialized())
            {
                // PCVR RTX 5070 Ti mode: default to 10-bit 2-Pass NVIDIA RTX VSR Q4 + Neural Deblur High
                // (4-5x sharper human detail than Q4 alone, zero grid/color artifacts, ~2.3ms stereo 90/120Hz!)
                // Default PCVR mode: Prefer zero-oil-painting RealPLKSR 2x (192->384) + pure GPU Optical 2x (768)
                // (~65-70 Hz smooth stereo, crisp natural lashes, zero brushstrokes!) with safe fallbacks.
                if (_rtxRunner.IsTrtAvailable && RtxNativeSRRunner.HasModelOnDisk(FoveatedSRMode.Rtx_RealPLKSR2x_192_Optical4x))
                    srMode = FoveatedSRMode.Rtx_RealPLKSR2x_192_Optical4x;
                else if (_rtxRunner.IsTrtAvailable && RtxNativeSRRunner.HasModelOnDisk(FoveatedSRMode.Rtx_RealPLKSR2x_256_Optical4x))
                    srMode = FoveatedSRMode.Rtx_RealPLKSR2x_256_Optical4x;
                else if (_rtxRunner.IsTrtAvailable && _rtxRunner.IsVsrAvailable && RtxNativeSRRunner.HasModelOnDisk(FoveatedSRMode.Rtx_RealPLKSR2x_NN_PlusVsr4x))
                    srMode = FoveatedSRMode.Rtx_RealPLKSR2x_NN_PlusVsr4x;
                else if (_rtxRunner.IsTrtAvailable && RtxNativeSRRunner.HasModelOnDisk(FoveatedSRMode.Rtx_Nomos2_RealPLKSR4x_256))
                    srMode = FoveatedSRMode.Rtx_Nomos2_RealPLKSR4x_256;
                else if (_rtxRunner.IsTrtAvailable && RtxNativeSRRunner.HasModelOnDisk(FoveatedSRMode.Rtx_RealPLKSR2x_NN_256))
                    srMode = FoveatedSRMode.Rtx_RealPLKSR2x_NN_256;
                else if (_rtxRunner.IsTrtAvailable && RtxNativeSRRunner.HasModelOnDisk(FoveatedSRMode.Rtx_NomosUni2x_SPAN_256))
                    srMode = FoveatedSRMode.Rtx_NomosUni2x_SPAN_256;
                else if (_rtxRunner.IsTrtAvailable && RtxNativeSRRunner.HasModelOnDisk(FoveatedSRMode.Rtx_Nomos2_ESRGAN_TRT_128))
                    srMode = FoveatedSRMode.Rtx_Nomos2_ESRGAN_TRT_128;
                else if (_rtxRunner.IsVsrAvailable)
                    srMode = FoveatedSRMode.Rtx_NvidiaVsr_Q4_DeblurMed;
                else
                    srMode = FoveatedSRMode.Rtx_ClearReality_4x;
                rtxPatchSize = 256;
                fovealFovDeg = 24f;
                enableFrameSync = true;
                enableTemporalStabilize = true;
            }
            else if (Application.platform == RuntimePlatform.Android)
            {
                // Unlock PICO Space Pro's 4K Micro-OLED center sharpness + OpenXR Hardware Foveated Rendering
                // (Combined with MSAA=1 + analytical SDF AA UI, drops FrmGpu from ~9ms -> ~4.5ms for rock-solid 90 FPS!)
                UnityEngine.XR.XRSettings.eyeTextureResolutionScale = androidEyeResolutionScale;
                EnableHardwareFoveatedRendering();

                // Default to W8A16 4x-ClearRealityV1 (192->768, 466KB INT8 weights + INT16 activations + zero-GC UINT8 I/O!)
                srMode = FoveatedSRMode.Npu_ClearReality_4x_192_W8A16;
                neuralPatchSize = 128;
                npuFovDeg = 22f;
                featherInnerRadius = 0.24f;
                featherOuterRadius = 0.49f;
                enableFrameSync = true;
                enableTemporalStabilize = true;
                npuMicroContrast = 0.45f;
                Debug.Log($"[FoveatedSR] Android ClearReality Turbo: EyeScale={UnityEngine.XR.XRSettings.eyeTextureResolutionScale:F2}, Mode={srMode}, Clarity={npuMicroContrast:F2}");
            }
            else
            {
                // Non-RTX Editor fallback: start in fused FP16 ArtCNN 4x
                srMode = FoveatedSRMode.ArtCNN_DS_Neutral_4x;
                neuralPatchSize = 128;
            }

            if (srMode != FoveatedSRMode.Off)
                _lastActiveSRMode = srMode;

            EnsureShadersAndMaterials();
            AllocateShaderRenderTargets();
            InitMediaSource();
        }

        private static void EnableHardwareFoveatedRendering()
        {
            try
            {
                var displays = new System.Collections.Generic.List<UnityEngine.XR.XRDisplaySubsystem>();
                SubsystemManager.GetSubsystems(displays);
                for (int i = 0; i < displays.Count; i++)
                {
                    if (displays[i] != null && displays[i].running)
                    {
                        displays[i].foveatedRenderingFlags = UnityEngine.XR.XRDisplaySubsystem.FoveatedRenderingFlags.GazeAllowed;
                        displays[i].foveatedRenderingLevel = 0.55f;
                        Debug.Log("[FoveatedSR] Enabled OpenXR Hardware Foveated Rendering (level=0.55, GazeAllowed).");
                    }
                }
            }
            catch (System.Exception ex)
            {
                Debug.LogWarning($"[FoveatedSR] Hardware Foveated Rendering setup skipped: {ex.Message}");
            }
        }

        private void OnDestroy()
        {
            _rtxRunner?.Dispose();
            _rtxRunner = null;

            _npuRunner?.Dispose();
            _npuRunner = null;

            _neuralRunner?.Dispose();
            _neuralRunner = null;

            _artCnnRunner?.Dispose();
            _artCnnRunner = null;
            ReleaseRT(ref _artCnnInRT);
            _allocArtCnnInSize = 0;

            ReleaseShaderRenderTargets();
            if (_reprojectMat != null) Destroy(_reprojectMat);
            if (_superResMat != null) Destroy(_superResMat);
            if (_compositeMat != null) Destroy(_compositeMat);
            if (_testChartTexture != null) Destroy(_testChartTexture);
        }

        private void EnsureShadersAndMaterials()
        {
            if (reprojectShader == null) reprojectShader = Shader.Find("PicoFoveatedSR/FoveatedReproject");
            if (superResShader == null) superResShader = Shader.Find("PicoFoveatedSR/FoveatedSuperRes");
            if (compositeShader == null) compositeShader = Shader.Find("PicoFoveatedSR/FoveatedPanoramaComposite");

            if (reprojectShader != null) _reprojectMat = new Material(reprojectShader);
            if (superResShader != null) _superResMat = new Material(superResShader);
            if (compositeShader != null)
            {
                _compositeMat = new Material(compositeShader);
                if (panoramaSphereRenderer != null)
                    panoramaSphereRenderer.sharedMaterial = _compositeMat;
            }
        }

        private void AllocateShaderRenderTargets()
        {
            int patchSz = Mathf.Clamp(fovealPatchSize, 256, 768);
            int scale = (srMode == FoveatedSRMode.NeuralLumaSR_RCAS) ? 4 : 2;
            if (_allocatedPatchSize == patchSz && _allocatedScale == scale && _patchRT != null)
                return;

            ReleaseShaderRenderTargets();
            _allocatedPatchSize = patchSz;
            _allocatedScale = scale;

            int sr2x = patchSz * 2;
            int srOut = patchSz * scale;

            RenderTextureFormat fmt = RenderTextureFormat.ARGB32;
            _patchRT = CreateRT("FovealPatch_1x", patchSz, patchSz, fmt);
            _deblockRT = CreateRT("FovealDeblock_1x", patchSz, patchSz, fmt);
            _sr2xRT = CreateRT("FovealSR_2x", sr2x, sr2x, fmt);
            _sr4xTempRT = (scale == 4) ? CreateRT("FovealSR_4xTemp", srOut, srOut, fmt) : null;
            _srOutLeftRT = CreateRT($"FovealSR_OutL_{scale}x", srOut, srOut, fmt);
            _srOutRightRT = CreateRT($"FovealSR_OutR_{scale}x", srOut, srOut, fmt);
        }

        private RenderTexture CreateRT(string rtName, int w, int h, RenderTextureFormat fmt)
        {
            var rt = new RenderTexture(w, h, 0, fmt, RenderTextureReadWrite.Default)
            {
                name = rtName,
                filterMode = FilterMode.Bilinear,
                wrapMode = TextureWrapMode.Clamp,
                useMipMap = false,
                autoGenerateMips = false
            };
            rt.Create();
            return rt;
        }

        private void ReleaseShaderRenderTargets()
        {
            ReleaseRT(ref _patchRT);
            ReleaseRT(ref _deblockRT);
            ReleaseRT(ref _sr2xRT);
            ReleaseRT(ref _sr4xTempRT);
            ReleaseRT(ref _srOutLeftRT);
            ReleaseRT(ref _srOutRightRT);
        }

        private static void ReleaseRT(ref RenderTexture rt)
        {
            if (rt != null)
            {
                rt.Release();
                Destroy(rt);
                rt = null;
            }
        }

        private void InitMediaSource()
        {
            if (videoPlayer == null)
                videoPlayer = GetComponent<VideoPlayer>();

            if (videoPlayer != null)
            {
                videoPlayer.prepareCompleted += OnVideoPrepared;
                videoPlayer.errorReceived += OnVideoError;
            }

            if (fileBrowser == null)
                fileBrowser = FindFirstObjectByType<VideoFileBrowserUI>();

            ConfigureIdleBackdropCamera();

            // Only auto-play if the user/inspector explicitly specified an existing videoFilePath.
            // Otherwise, start cleanly with no test video playing and show the folder browser!
            if (!string.IsNullOrEmpty(videoFilePath))
            {
                string explicitPath = ResolveExplicitVideoPath();
                if (!string.IsNullOrEmpty(explicitPath) && videoPlayer != null)
                {
                    LoadAndPlayVideo(explicitPath, Path.GetFileName(explicitPath), autoDetectLayout: true);
                    return;
                }
            }

            useTestChart = false;
            HasSelectedMedia = false;
            ActiveMediaLabel = "请选择本地视频";
            if (panoramaSphereRenderer != null)
                panoramaSphereRenderer.enabled = false;
        }

        private void ConfigureIdleBackdropCamera()
        {
            Camera cam = gazeProvider != null && gazeProvider.xrCamera != null ? gazeProvider.xrCamera : Camera.main;
            if (cam != null)
            {
                cam.clearFlags = CameraClearFlags.SolidColor;
                cam.backgroundColor = new Color(0.11f, 0.13f, 0.17f, 1f);
            }
        }

        private void EnsureTestChartTexture()
        {
            if (_testChartTexture == null)
                _testChartTexture = ProceduralVRTestPattern.CreateEquirectangularChart(4096, 2048);
        }

        private void OnVideoPrepared(VideoPlayer vp)
        {
            vp.Play();
            useTestChart = false;
            HasSelectedMedia = true;
            if (panoramaSphereRenderer != null)
                panoramaSphereRenderer.enabled = true;
            string label = string.IsNullOrEmpty(_pendingVideoLabel) ? "Video" : _pendingVideoLabel;
            ActiveMediaLabel = $"{label} ({vp.width}x{vp.height})";
        }

        private void OnVideoError(VideoPlayer vp, string message)
        {
            Debug.LogWarning($"[FoveatedSR] VideoPlayer error: {message}");
            ActiveMediaLabel = $"加载失败: {message}";
            useTestChart = false;
            HasSelectedMedia = false;
            if (panoramaSphereRenderer != null)
                panoramaSphereRenderer.enabled = false;
            if (fileBrowser != null && !fileBrowser.IsOpen)
                fileBrowser.SetOpen(true);
        }

        public void LoadAndPlayVideo(string pathOrUri, string displayName = null, bool autoDetectLayout = true)
        {
            if (videoPlayer == null || string.IsNullOrEmpty(pathOrUri))
                return;

            if (autoDetectLayout)
            {
                videoLayout = GuessLayoutFromFilename(displayName ?? pathOrUri);
            }

            _pendingVideoLabel = string.IsNullOrEmpty(displayName) ? Path.GetFileName(pathOrUri) : displayName;
            ActiveMediaLabel = $"正在加载: {_pendingVideoLabel}...";
            useTestChart = false;
            HasSelectedMedia = true;

            videoPlayer.Stop();
            videoPlayer.source = VideoSource.Url;
            videoPlayer.url = pathOrUri;
            videoPlayer.isLooping = true;
            videoPlayer.renderMode = VideoRenderMode.APIOnly;
            videoPlayer.audioOutputMode = VideoAudioOutputMode.Direct;
            videoPlayer.Prepare();
        }

        public void SelectBuiltInTestChart()
        {
            if (videoPlayer != null && videoPlayer.isPlaying)
                videoPlayer.Pause();

            EnsureTestChartTexture();
            useTestChart = true;
            HasSelectedMedia = true;
            videoLayout = PanoramicVideoLayout.Mono360;
            if (panoramaSphereRenderer != null)
                panoramaSphereRenderer.enabled = true;
            ActiveMediaLabel = "内置 4K 模拟 8K 全景测试图";
        }

        public void TogglePlayPause()
        {
            if (videoPlayer == null || !videoPlayer.isPrepared || useTestChart) return;
            if (videoPlayer.isPlaying) videoPlayer.Pause();
            else videoPlayer.Play();
        }

        public void SeekRelative(double deltaSeconds)
        {
            if (videoPlayer == null || !videoPlayer.isPrepared || useTestChart || !videoPlayer.canSetTime) return;
            double next = System.Math.Max(0.0, System.Math.Min(videoPlayer.length - 0.5, videoPlayer.time + deltaSeconds));
            videoPlayer.time = next;
        }

        public void SeekNormalized(float normalized01)
        {
            if (videoPlayer == null || !videoPlayer.isPrepared || useTestChart || !videoPlayer.canSetTime) return;
            if (videoPlayer.length <= 0.1) return;
            double target = Mathf.Clamp01(normalized01) * (videoPlayer.length - 0.25);
            videoPlayer.time = System.Math.Max(0.0, target);
        }

        public void SeekBack15() => SeekRelative(-15.0);
        public void SeekForward15() => SeekRelative(15.0);
        public void ToggleSplitAB() => splitABCompare = !splitABCompare;
        public void ToggleFovealRing() => showFovealRing = !showFovealRing;

        public void CycleRingDepth()
        {
            for (int i = 0; i < RingDepthPresets.Length; i++)
            {
                if (ringDepthMeters < RingDepthPresets[i] - 0.08f)
                {
                    ringDepthMeters = RingDepthPresets[i];
                    return;
                }
            }
            ringDepthMeters = RingDepthPresets[0];
        }

        public void CycleNeuralPatchSize()
        {
            for (int i = 0; i < NeuralPatchPresets.Length; i++)
            {
                if (neuralPatchSize < NeuralPatchPresets[i])
                {
                    neuralPatchSize = NeuralPatchPresets[i];
                    return;
                }
            }
            neuralPatchSize = NeuralPatchPresets[0];
        }

        private static PanoramicVideoLayout GuessLayoutFromFilename(string name)
        {
            if (string.IsNullOrEmpty(name)) return PanoramicVideoLayout.Mono360;
            string upper = name.ToUpperInvariant();
            if (upper.Contains("180") || upper.Contains("SBS") || upper.Contains("_LR") || upper.Contains("3DH") || upper.Contains("FISHEYE"))
                return PanoramicVideoLayout.Stereo180_SBS;
            if (upper.Contains("TB") || upper.Contains("_OU") || upper.Contains("OVERUNDER") || upper.Contains("3DV"))
                return PanoramicVideoLayout.Stereo360_OverUnder;
            return PanoramicVideoLayout.Mono360;
        }

        private string ResolveExplicitVideoPath()
        {
            if (!string.IsNullOrEmpty(videoFilePath))
            {
                if (File.Exists(videoFilePath)) return videoFilePath;
                string inStreaming = Path.Combine(Application.streamingAssetsPath, videoFilePath);
                if (File.Exists(inStreaming)) return inStreaming;
            }
            return null;
        }

        private void Update()
        {
            float fps = 1f / Mathf.Max(Time.unscaledDeltaTime, 0.0001f);
            SmoothedFps = SmoothedFps <= 0.01f ? fps : Mathf.Lerp(SmoothedFps, fps, 0.08f);

            HandleControls();
        }

        private void LateUpdate()
        {
            if (_reprojectMat == null || _superResMat == null || _compositeMat == null)
                return;

            // 1. Sample latest gaze pose right before rendering to minimize latency
            if (gazeProvider != null)
                gazeProvider.SampleGaze();

            if (panoramaSphereRenderer != null && gazeProvider != null && gazeProvider.xrCamera != null)
                panoramaSphereRenderer.transform.position = gazeProvider.xrCamera.transform.position;

            if (!HasSelectedMedia)
            {
                if (panoramaSphereRenderer != null && panoramaSphereRenderer.enabled)
                    panoramaSphereRenderer.enabled = false;
                return;
            }

            Texture sourceTex = GetActiveSourceTexture();
            if (sourceTex == null)
                return;

            // 2. Build center and stereo-converged Left/Right gaze tangent bases in sphere local space
            Vector3 worldGaze = gazeProvider != null ? gazeProvider.WorldGazeDirection : Vector3.forward;
            Transform sphereTf = panoramaSphereRenderer != null ? panoramaSphereRenderer.transform : transform;
            Vector3 gazeFwd = sphereTf.InverseTransformDirection(worldGaze).normalized;

            Vector3 refUp = Mathf.Abs(Vector3.Dot(gazeFwd, Vector3.up)) > 0.985f ? Vector3.forward : Vector3.up;
            Vector3 gazeRight = Vector3.Normalize(Vector3.Cross(refUp, gazeFwd));
            Vector3 gazeUp = Vector3.Normalize(Vector3.Cross(gazeFwd, gazeRight));
            float tanHalfFov = Mathf.Tan(Mathf.Deg2Rad * ActiveFovDeg * 0.5f);

            float depth = Mathf.Clamp(ringDepthMeters, 0.4f, 15.0f);
            float halfIpd = stereoBaselineMeters * 0.5f;

            Vector3 gazeFwdL = Vector3.Normalize(gazeFwd * depth + gazeRight * halfIpd);
            Vector3 gazeRightL = Vector3.Normalize(Vector3.Cross(refUp, gazeFwdL));
            Vector3 gazeUpL = Vector3.Normalize(Vector3.Cross(gazeFwdL, gazeRightL));

            Vector3 gazeFwdR = Vector3.Normalize(gazeFwd * depth - gazeRight * halfIpd);
            Vector3 gazeRightR = Vector3.Normalize(Vector3.Cross(refUp, gazeFwdR));
            Vector3 gazeUpR = Vector3.Normalize(Vector3.Cross(gazeFwdR, gazeRightR));

            bool isStereo = videoLayout != PanoramicVideoLayout.Mono360;
            bool srEnabled = srMode != FoveatedSRMode.Off;

            Texture compositeBaseTex = sourceTex;
            Texture compositeTexL = _srOutLeftRT;
            Texture compositeTexR = isStereo ? _srOutRightRT : _srOutLeftRT;

            CapturedGazeFrame liveGaze = new CapturedGazeFrame
            {
                Fwd = gazeFwd, Right = gazeRight, Up = gazeUp,
                FwdL = gazeFwdL, RightL = gazeRightL, UpL = gazeUpL,
                FwdR = gazeFwdR, RightR = gazeRightR, UpR = gazeUpR,
                TanHalfFov = tanHalfFov,
                IsStereo = isStereo,
                Valid = true
            };
            // Fixation-Anchored Deadzone:
            // On integer-texel equirectangular crop modes (PCVR), a tight ±0.65° deadzone suppresses eye-tracker
            // sensor noise while keeping gaze responsive, and every shift snaps by exact integer stride pixels (ZERO warping!).
            // On tangent-plane modes, a wider ±2.6° deadzone stabilizes the patch.
            bool gazeSnappedThisFrame = false;
            Vector3 srBaseFwd = gazeFwd;
            if (enableTexelSnap && srEnabled)
            {
                float deadzoneDeg = IsCurrentModePcRtx ? 0.65f : Mathf.Clamp(ActiveFovDeg * 0.12f, 2.0f, 3.2f);
                const float snapStepDeg = 0.50f;

                if (!_hasSnappedGaze || Vector3.Angle(_snappedGazeDir, gazeFwd) > deadzoneDeg)
                {
                    float lonDeg = Mathf.Atan2(gazeFwd.x, gazeFwd.z) * Mathf.Rad2Deg;
                    float latDeg = Mathf.Asin(Mathf.Clamp(gazeFwd.y, -1f, 1f)) * Mathf.Rad2Deg;
                    float sLon = Mathf.Round(lonDeg / snapStepDeg) * snapStepDeg * Mathf.Deg2Rad;
                    float sLat = Mathf.Clamp(Mathf.Round(latDeg / snapStepDeg) * snapStepDeg, -85f, 85f) * Mathf.Deg2Rad;
                    _snappedGazeDir = new Vector3(
                        Mathf.Cos(sLat) * Mathf.Sin(sLon),
                        Mathf.Sin(sLat),
                        Mathf.Cos(sLat) * Mathf.Cos(sLon)).normalized;
                    _hasSnappedGaze = true;
                    gazeSnappedThisFrame = true;
                }

                srBaseFwd = _snappedGazeDir;
            }
            else
            {
                _hasSnappedGaze = false;
            }

            Vector3 srRefUp = Mathf.Abs(Vector3.Dot(srBaseFwd, Vector3.up)) > 0.985f ? Vector3.forward : Vector3.up;
            Vector3 srBaseRight = Vector3.Normalize(Vector3.Cross(srRefUp, srBaseFwd));
            Vector3 srBaseUp = Vector3.Normalize(Vector3.Cross(srBaseFwd, srBaseRight));

            Vector3 srFwdL = Vector3.Normalize(srBaseFwd * depth + srBaseRight * halfIpd);
            Vector3 srRightL = Vector3.Normalize(Vector3.Cross(srRefUp, srFwdL));
            Vector3 srUpL = Vector3.Normalize(Vector3.Cross(srFwdL, srRightL));

            Vector3 srFwdR = Vector3.Normalize(srBaseFwd * depth - srBaseRight * halfIpd);
            Vector3 srRightR = Vector3.Normalize(Vector3.Cross(srRefUp, srFwdR));
            Vector3 srUpR = Vector3.Normalize(Vector3.Cross(srFwdR, srRightR));

            CapturedGazeFrame srGaze = new CapturedGazeFrame
            {
                Fwd = srBaseFwd, Right = srBaseRight, Up = srBaseUp,
                FwdL = srFwdL, RightL = srRightL, UpL = srUpL,
                FwdR = srFwdR, RightR = srRightR, UpR = srUpR,
                TanHalfFov = tanHalfFov,
                IsStereo = isStereo,
                Valid = true
            };

            // Compute integer-source-texel-locked equirectangular crop rect for PCVR RTX modes
            // (100% shift-equivariant input grid for |lat| < 60°, eliminates paused-frame warping/jitter!)
            if (srEnabled && IsCurrentModePcRtx)
            {
                int srInSize = RtxNativeSRRunner.GetInputSize(srMode, rtxPatchSize);
                int strideR = 1;
                Vector4 cropRectR = Vector4.zero;
                bool okL = ComputeEquirectCropRect(srGaze.FwdL, 0, sourceTex.width, sourceTex.height, srInSize, ActiveFovDeg, out Vector4 cropRectL, out int strideL);
                bool okR = !isStereo || ComputeEquirectCropRect(srGaze.FwdR, 1, sourceTex.width, sourceTex.height, srInSize, ActiveFovDeg, out cropRectR, out strideR);
                if (okL && okR && (!isStereo || strideL == strideR))
                {
                    srGaze.UseEquirectCrop = true;
                    srGaze.CropRectL = cropRectL;
                    srGaze.CropRectR = isStereo ? cropRectR : cropRectL;
                    srGaze.CropStride = strideL;
                    // Align debug ring & A/B divider angular radius to the actual equirect crop vertical FOV
                    float eyeScaleV = (videoLayout == PanoramicVideoLayout.Stereo360_OverUnder) ? 0.5f : 1.0f;
                    float cropTanHalf = Mathf.Tan(0.5f * (cropRectL.w / eyeScaleV) * Mathf.PI);
                    liveGaze.TanHalfFov = cropTanHalf;
                    srGaze.TanHalfFov = cropTanHalf;
                }
            }

            // 3. Execute PCVR RTX 5070 Ti, OR Hexagon HTP v81 NPU, OR Fused ArtCNN, OR Android ONNX, OR Classic Shader
            // Keep NPU model warm in memory when toggling to Off via A button (0ms instant A/B resume!)
            if (srMode != FoveatedSRMode.Off && !IsCurrentModeNpu && _npuRunner != null && (_npuRunner.IsReady || _npuRunner.IsLoading))
                _npuRunner.Unload();

            if (IsCurrentModeNpu && _npuRunner != null)
            {
                if (_neuralRunner != null && _neuralRunner.IsLoaded)
                    _neuralRunner.UnloadModel();

                long videoFrameIdx = (!useTestChart && videoPlayer != null && videoPlayer.isPrepared)
                    ? videoPlayer.frame
                    : 0L;

                _npuRunner.Step(
                    srMode,
                    sourceTex,
                    enableFrameSync,
                    videoFrameIdx,
                    srGaze,
                    npuMicroContrast,
                    enableTemporalStabilize,
                    gazeSnappedThisFrame,
                    _superResMat,
                    3, // Pass 3: Noise-adaptive RCAS micro-contrast polish
                    5, // Pass 5: Neighborhood-clamped Temporal Stabilization
                    (inLeftRT, inRightRT) =>
                    {
                        if (!isStereo)
                        {
                            BlitReproject(sourceTex, srGaze.Fwd, srGaze.Right, srGaze.Up, srGaze.TanHalfFov, 0, inLeftRT,
                                srGaze.UseEquirectCrop, srGaze.CropRectL, srGaze.CropStride);
                        }
                        else
                        {
                            BlitReproject(sourceTex, srGaze.FwdL, srGaze.RightL, srGaze.UpL, srGaze.TanHalfFov, 0, inLeftRT,
                                srGaze.UseEquirectCrop, srGaze.CropRectL, srGaze.CropStride);
                            BlitReproject(sourceTex, srGaze.FwdR, srGaze.RightR, srGaze.UpR, srGaze.TanHalfFov, 1, inRightRT,
                                srGaze.UseEquirectCrop, srGaze.CropRectR, srGaze.CropStride);
                        }
                    });

                if (_npuRunner.HasCompletedOutput)
                {
                    if (enableFrameSync && _npuRunner.ActiveBasePanorama != null)
                        compositeBaseTex = _npuRunner.ActiveBasePanorama;

                    compositeTexL = _npuRunner.ActiveLeftTexture;
                    compositeTexR = isStereo ? _npuRunner.ActiveRightTexture : _npuRunner.ActiveLeftTexture;
                    srGaze = _npuRunner.ActiveGaze;
                }
                else
                {
                    // While NPU compiles or before first result arrives, display clean raw video
                    srEnabled = false;
                }
            }
            else if (IsCurrentModePcRtx)
            {
                if (_neuralRunner != null && _neuralRunner.IsLoaded)
                    _neuralRunner.UnloadModel();

                bool rtxOk = _rtxRunner.ExecuteFrame(
                    srMode,
                    rtxPatchSize,
                    sourceTex,
                    enableFrameSync,
                    isStereo,
                    srGaze,
                    enableTemporalStabilize,
                    gazeSnappedThisFrame,
                    _superResMat,
                    5, // Pass 5: Neighborhood-clamped Temporal Stabilization
                    (inLeftRT, inRightRT) =>
                    {
                        if (!isStereo)
                        {
                            BlitReproject(sourceTex, srGaze.Fwd, srGaze.Right, srGaze.Up, srGaze.TanHalfFov, 0, inLeftRT,
                                srGaze.UseEquirectCrop, srGaze.CropRectL, srGaze.CropStride);
                        }
                        else
                        {
                            BlitReproject(sourceTex, srGaze.FwdL, srGaze.RightL, srGaze.UpL, srGaze.TanHalfFov, 0, inLeftRT,
                                srGaze.UseEquirectCrop, srGaze.CropRectL, srGaze.CropStride);
                            BlitReproject(sourceTex, srGaze.FwdR, srGaze.RightR, srGaze.UpR, srGaze.TanHalfFov, 1, inRightRT,
                                srGaze.UseEquirectCrop, srGaze.CropRectR, srGaze.CropStride);
                        }
                    });

                if (rtxOk)
                {
                    if (_rtxRunner.IsAsyncMode && enableFrameSync && _rtxRunner.ActiveBasePanorama != null)
                        compositeBaseTex = _rtxRunner.ActiveBasePanorama;

                    compositeTexL = _rtxRunner.ActiveLeftRT;
                    compositeTexR = isStereo ? _rtxRunner.ActiveRightRT : _rtxRunner.ActiveLeftRT;
                    if (_rtxRunner.IsAsyncMode && _rtxRunner.ActiveGaze.Valid)
                        srGaze = _rtxRunner.ActiveGaze;
                }
                else
                {
                    srEnabled = false;
                }
            }
            else if (IsCurrentModeArtCNN && _artCnnRunner != null && _artCnnRunner.IsSupported)
            {
                if (_neuralRunner != null && _neuralRunner.IsLoaded)
                    _neuralRunner.UnloadModel();

                bool is4x = srMode == FoveatedSRMode.ArtCNN_DS_Neutral_4x;
                int inSz = is4x ? artCnn4xPatchSize : artCnn2xPatchSize;
                int scale = is4x ? 4 : 2;

                if (_allocArtCnnInSize != inSz || _artCnnInRT == null)
                {
                    ReleaseRT(ref _artCnnInRT);
                    _allocArtCnnInSize = inSz;
                    _artCnnInRT = CreateRT($"ArtCNN_In_{inSz}", inSz, inSz, RenderTextureFormat.ARGB32);
                }
                _artCnnRunner.EnsureOutputs(inSz, scale);

                if (!isStereo)
                {
                    BlitReproject(sourceTex, srGaze.Fwd, srGaze.Right, srGaze.Up, tanHalfFov, 0, _artCnnInRT);
                    if (is4x) _artCnnRunner.Execute4xCascade(_artCnnInRT, inSz, _artCnnRunner.OutLeftRT);
                    else _artCnnRunner.Execute2x(_artCnnInRT, inSz, _artCnnRunner.OutLeftRT, useDS: true);
                }
                else
                {
                    BlitReproject(sourceTex, srGaze.FwdL, srGaze.RightL, srGaze.UpL, tanHalfFov, 0, _artCnnInRT);
                    if (is4x) _artCnnRunner.Execute4xCascade(_artCnnInRT, inSz, _artCnnRunner.OutLeftRT);
                    else _artCnnRunner.Execute2x(_artCnnInRT, inSz, _artCnnRunner.OutLeftRT, useDS: true);

                    BlitReproject(sourceTex, srGaze.FwdR, srGaze.RightR, srGaze.UpR, tanHalfFov, 1, _artCnnInRT);
                    if (is4x) _artCnnRunner.Execute4xCascade(_artCnnInRT, inSz, _artCnnRunner.OutRightRT);
                    else _artCnnRunner.Execute2x(_artCnnInRT, inSz, _artCnnRunner.OutRightRT, useDS: true);
                }

                compositeTexL = _artCnnRunner.OutLeftRT;
                compositeTexR = isStereo ? _artCnnRunner.OutRightRT : _artCnnRunner.OutLeftRT;
            }
            else if (IsCurrentModeNeural && _neuralRunner != null)
            {
                _neuralRunner.Step(
                    srMode,
                    neuralPatchSize,
                    liveGaze,
                    (inLeftRT, inRightRT) =>
                    {
                        if (!isStereo)
                        {
                            BlitReproject(sourceTex, gazeFwd, gazeRight, gazeUp, tanHalfFov, 0, inLeftRT);
                        }
                        else
                        {
                            BlitReproject(sourceTex, gazeFwdL, gazeRightL, gazeUpL, tanHalfFov, 0, inLeftRT);
                            BlitReproject(sourceTex, gazeFwdR, gazeRightR, gazeUpR, tanHalfFov, 1, inRightRT);
                        }
                    },
                    _superResMat,
                    4); // Pass 4: Exact sRGB -> Linear conversion

                if (_neuralRunner.HasCompletedOutput)
                {
                    compositeTexL = _neuralRunner.ActiveLeftRT;
                    compositeTexR = isStereo ? _neuralRunner.ActiveRightRT : _neuralRunner.ActiveLeftRT;
                    srGaze = _neuralRunner.ActiveGaze;
                }
                else
                {
                    // Until the very first neural frame completes, keep displaying clean raw video (no black circle!)
                    srEnabled = false;
                }
            }
            else
            {
                if (srMode != FoveatedSRMode.Off && _neuralRunner != null && _neuralRunner.IsLoaded)
                    _neuralRunner.UnloadModel();

                if (srEnabled)
                {
                    AllocateShaderRenderTargets();
                    if (!isStereo)
                    {
                        RunShaderFovealEyePass(sourceTex, gazeFwd, gazeRight, gazeUp, tanHalfFov, 0, _srOutLeftRT);
                    }
                    else
                    {
                        RunShaderFovealEyePass(sourceTex, gazeFwdL, gazeRightL, gazeUpL, tanHalfFov, 0, _srOutLeftRT);
                        RunShaderFovealEyePass(sourceTex, gazeFwdR, gazeRightR, gazeUpR, tanHalfFov, 1, _srOutRightRT);
                    }
                    compositeTexL = _srOutLeftRT;
                    compositeTexR = isStereo ? _srOutRightRT : _srOutLeftRT;
                }
            }

            // 4. Bind Stage 3 panoramic composite uniforms (frame-locked BasePano + FovealSR when FrameSync is active!)
            _compositeMat.SetTexture(PropMainTex, compositeBaseTex);
            _compositeMat.SetTexture(PropFovealSRTexL, compositeTexL != null ? (Texture)compositeTexL : sourceTex);
            _compositeMat.SetTexture(PropFovealSRTexR, compositeTexR != null ? (Texture)compositeTexR : sourceTex);

            // Live gaze for ring & A/B split
            _compositeMat.SetVector(PropGazeForward, liveGaze.Fwd);
            _compositeMat.SetVector(PropGazeRight, liveGaze.Right);
            _compositeMat.SetVector(PropGazeUp, liveGaze.Up);
            _compositeMat.SetVector(PropGazeForwardL, liveGaze.FwdL);
            _compositeMat.SetVector(PropGazeRightL, liveGaze.RightL);
            _compositeMat.SetVector(PropGazeUpL, liveGaze.UpL);
            _compositeMat.SetVector(PropGazeForwardR, liveGaze.FwdR);
            _compositeMat.SetVector(PropGazeRightR, liveGaze.RightR);
            _compositeMat.SetVector(PropGazeUpR, liveGaze.UpR);
            _compositeMat.SetFloat(PropTanHalfFov, liveGaze.TanHalfFov);

            // World-locked captured gaze for the active SR patch
            _compositeMat.SetVector(PropSRGazeForward, srGaze.Fwd);
            _compositeMat.SetVector(PropSRGazeRight, srGaze.Right);
            _compositeMat.SetVector(PropSRGazeUp, srGaze.Up);
            _compositeMat.SetVector(PropSRGazeForwardL, srGaze.FwdL);
            _compositeMat.SetVector(PropSRGazeRightL, srGaze.RightL);
            _compositeMat.SetVector(PropSRGazeUpL, srGaze.UpL);
            _compositeMat.SetVector(PropSRGazeForwardR, srGaze.FwdR);
            _compositeMat.SetVector(PropSRGazeRightR, srGaze.RightR);
            _compositeMat.SetVector(PropSRGazeUpR, srGaze.UpR);
            _compositeMat.SetFloat(PropSRTanHalfFov, srGaze.TanHalfFov);
            _compositeMat.SetFloat(PropSRUseEquirectCrop, srGaze.UseEquirectCrop ? 1f : 0f);
            _compositeMat.SetVector(PropSRCropRectL, srGaze.CropRectL);
            _compositeMat.SetVector(PropSRCropRectR, srGaze.CropRectR);

            _compositeMat.SetInt(PropVideoLayout, (int)videoLayout);
            _compositeMat.SetFloat(PropEnableSR, srEnabled ? 1f : 0f);
            _compositeMat.SetFloat(PropInnerRadius, Mathf.Min(featherInnerRadius, featherOuterRadius - 0.02f));
            _compositeMat.SetFloat(PropOuterRadius, featherOuterRadius);
            _compositeMat.SetFloat(PropShowFovealRing, showFovealRing ? 1f : 0f);
            _compositeMat.SetFloat(PropSplitCompare, splitABCompare ? 1f : 0f);
        }

        private bool ComputeEquirectCropRect(
            Vector3 dir, int eyeIndex, int texW, int texH, int inSize, float fovDeg,
            out Vector4 cropRect, out int stride)
        {
            cropRect = Vector4.zero;
            stride = 1;
            if (texW < 256 || texH < 256 || inSize < 64)
                return false;

            float lat = Mathf.Asin(Mathf.Clamp(dir.y, -1f, 1f));
            if (Mathf.Abs(lat) > 60f * Mathf.Deg2Rad)
                return false;

            int eyeW, eyeH;
            float eyeOffU, eyeOffV, eyeScaleU, eyeScaleV;
            if (videoLayout == PanoramicVideoLayout.Stereo180_SBS)
            {
                eyeW = texW / 2; eyeH = texH;
                eyeScaleU = 0.5f; eyeScaleV = 1.0f;
                eyeOffU = (eyeIndex == 0) ? 0.0f : 0.5f; eyeOffV = 0.0f;
            }
            else if (videoLayout == PanoramicVideoLayout.Stereo360_OverUnder)
            {
                eyeW = texW; eyeH = texH / 2;
                eyeScaleU = 1.0f; eyeScaleV = 0.5f;
                eyeOffU = 0.0f; eyeOffV = (eyeIndex == 0) ? 0.5f : 0.0f;
            }
            else
            {
                eyeW = texW; eyeH = texH;
                eyeScaleU = 1.0f; eyeScaleV = 1.0f;
                eyeOffU = 0.0f; eyeOffV = 0.0f;
            }

            float lon = Mathf.Atan2(dir.x, dir.z);
            float uEye, vEye;
            if (videoLayout == PanoramicVideoLayout.Stereo180_SBS)
            {
                uEye = (lon / Mathf.PI) + 0.5f;
                vEye = (lat / Mathf.PI) + 0.5f;
                if (uEye < 0.01f || uEye > 0.99f)
                    return false;
            }
            else
            {
                uEye = Mathf.Repeat((lon / (2f * Mathf.PI)) + 0.5f, 1f);
                vEye = (lat / Mathf.PI) + 0.5f;
            }

            float desiredPx = (fovDeg / 180f) * eyeH;
            stride = Mathf.Clamp(Mathf.RoundToInt(desiredPx / inSize), 1, 4);
            int spanPx = inSize * stride;
            if (spanPx >= eyeW || spanPx >= eyeH)
                return false;

            int rawIx0 = Mathf.RoundToInt((uEye * eyeW - spanPx * 0.5f) / stride) * stride;
            int rawIy0 = Mathf.RoundToInt((vEye * eyeH - spanPx * 0.5f) / stride) * stride;

            if (videoLayout != PanoramicVideoLayout.Stereo180_SBS)
            {
                // Avoid crossing the 360° equirectangular wrap seam; fall back cleanly to tangent-plane reproject
                if (rawIx0 < 0 || rawIx0 + spanPx > eyeW)
                    return false;
            }

            int ix0 = Mathf.Clamp(rawIx0, 0, eyeW - spanPx);
            ix0 = (ix0 / stride) * stride;
            int iy0 = Mathf.Clamp(rawIy0, 0, eyeH - spanPx);
            iy0 = (iy0 / stride) * stride;

            cropRect = new Vector4(
                eyeOffU + (ix0 / (float)eyeW) * eyeScaleU,
                eyeOffV + (iy0 / (float)eyeH) * eyeScaleV,
                (spanPx / (float)eyeW) * eyeScaleU,
                (spanPx / (float)eyeH) * eyeScaleV);
            return true;
        }

        private void BlitReproject(
            Texture sourceTex,
            Vector3 gazeFwd, Vector3 gazeRight, Vector3 gazeUp,
            float tanHalfFov,
            int eyeIndex,
            RenderTexture targetRT,
            bool useEquirectCrop = false,
            Vector4 cropRect = default,
            float cropStride = 1f)
        {
            _reprojectMat.SetVector(PropGazeForward, gazeFwd);
            _reprojectMat.SetVector(PropGazeRight, gazeRight);
            _reprojectMat.SetVector(PropGazeUp, gazeUp);
            _reprojectMat.SetFloat(PropTanHalfFov, tanHalfFov);
            _reprojectMat.SetInt(PropVideoLayout, (int)videoLayout);
            _reprojectMat.SetInt(PropEyeIndex, eyeIndex);
            _reprojectMat.SetInt(PropUseBicubicInput, useBicubicReprojection ? 1 : 0);
            _reprojectMat.SetFloat(PropUseEquirectCrop, useEquirectCrop ? 1f : 0f);
            _reprojectMat.SetVector(PropCropRect, cropRect);
            _reprojectMat.SetFloat(PropCropStride, cropStride);
            Graphics.Blit(sourceTex, targetRT, _reprojectMat, 0);
        }

        private void RunShaderFovealEyePass(
            Texture sourceTex,
            Vector3 gazeFwd, Vector3 gazeRight, Vector3 gazeUp,
            float tanHalfFov,
            int eyeIndex,
            RenderTexture outputSR)
        {
            BlitReproject(sourceTex, gazeFwd, gazeRight, gazeUp, tanHalfFov, eyeIndex, _patchRT);

            _superResMat.SetFloat(PropDeblockStrength, deblockStrength);
            _superResMat.SetFloat(PropSharpness, sharpness);
            Graphics.Blit(_patchRT, _deblockRT, _superResMat, 0);

            if (srMode == FoveatedSRMode.NeuralLumaSR_RCAS && _sr4xTempRT != null)
            {
                _superResMat.SetFloat(PropSharpness, sharpness);
                Graphics.Blit(_deblockRT, _sr2xRT, _superResMat, 2);

                _superResMat.SetFloat(PropSharpness, sharpness * 0.72f);
                Graphics.Blit(_sr2xRT, _sr4xTempRT, _superResMat, 2);

                _superResMat.SetFloat(PropSharpness, sharpness * 0.75f);
                Graphics.Blit(_sr4xTempRT, outputSR, _superResMat, 3);
            }
            else
            {
                Graphics.Blit(_deblockRT, _sr2xRT, _superResMat, 1);
                Graphics.Blit(_sr2xRT, outputSR, _superResMat, 3);
            }
        }

        private Texture GetActiveSourceTexture()
        {
            if (!HasSelectedMedia)
                return null;
            if (!useTestChart && videoPlayer != null && videoPlayer.isPrepared && videoPlayer.texture != null)
                return videoPlayer.texture;
            if (useTestChart)
            {
                EnsureTestChartTexture();
                return _testChartTexture;
            }
            return null;
        }

        private void HandleControls()
        {
            if (fileBrowser != null && fileBrowser.IsOpen)
                return;

            // Keyboard controls (Unity Editor testing)
            if (Keyboard.current != null)
            {
                if (Keyboard.current.spaceKey.wasPressedThisFrame) ToggleActiveSRModel();
                if (Keyboard.current.digit1Key.wasPressedThisFrame) srMode = FoveatedSRMode.Off;
                if (Keyboard.current.digit2Key.wasPressedThisFrame) srMode = FoveatedSRMode.EdgeDirectedEASU_RCAS;
                if (Keyboard.current.digit3Key.wasPressedThisFrame) srMode = FoveatedSRMode.NeuralLumaSR_RCAS;
                if (Keyboard.current.digit4Key.wasPressedThisFrame) srMode = FoveatedSRMode.ArtCNN_C4F16_DS_2x;
                if (Keyboard.current.digit5Key.wasPressedThisFrame) srMode = FoveatedSRMode.ArtCNN_DS_Neutral_4x;
                if (Keyboard.current.digit6Key.wasPressedThisFrame) srMode = FoveatedSRMode.Neural_SPAN_4x;
                if (Keyboard.current.digit7Key.wasPressedThisFrame) srMode = FoveatedSRMode.Neural_RealESR_General_4x;
                if (Keyboard.current.digit8Key.wasPressedThisFrame) srMode = FoveatedSRMode.Neural_UltraSharpV2_Lite_4x;
                if (Keyboard.current.digit9Key.wasPressedThisFrame) srMode = FoveatedSRMode.Neural_RealESRGAN_x4plus_4x;
                if (Keyboard.current.nKey.wasPressedThisFrame) CycleNeuralPatchSize();
                if (Keyboard.current.rKey.wasPressedThisFrame) showFovealRing = !showFovealRing;
                if (Keyboard.current.cKey.wasPressedThisFrame) splitABCompare = !splitABCompare;
                if (Keyboard.current.lKey.wasPressedThisFrame) CycleVideoLayout();
                if (Keyboard.current.vKey.wasPressedThisFrame) ToggleTestChart();
                if (Keyboard.current.pKey.wasPressedThisFrame) TogglePlayPause();
                if (Keyboard.current.leftArrowKey.wasPressedThisFrame) SeekRelative(-10.0);
                if (Keyboard.current.rightArrowKey.wasPressedThisFrame) SeekRelative(10.0);
                if (Keyboard.current.leftBracketKey.isPressed)
                    ringDepthMeters = Mathf.Clamp(ringDepthMeters * Mathf.Pow(0.45f, Time.unscaledDeltaTime), 0.4f, 15.0f);
                if (Keyboard.current.rightBracketKey.isPressed)
                    ringDepthMeters = Mathf.Clamp(ringDepthMeters * Mathf.Pow(2.2f, Time.unscaledDeltaTime), 0.4f, 15.0f);
                if (Keyboard.current.upArrowKey.isPressed)
                    fovealFovDeg = Mathf.Clamp(fovealFovDeg + 20f * Time.unscaledDeltaTime, 16f, 45f);
                if (Keyboard.current.downArrowKey.isPressed)
                    fovealFovDeg = Mathf.Clamp(fovealFovDeg - 20f * Time.unscaledDeltaTime, 16f, 45f);
            }

            var input = XRControllerInput.Instance;

            bool leftY = input.LeftSecondaryDown;
            bool leftTrigger = input.LeftTriggerDown;
            bool leftStickClick = input.LeftStickClickDown;
            Vector2 leftStick = input.LeftStick;

            if ((leftY && !_prevLeftSecondaryBtn) || (leftStickClick && !_prevLeftStickClick))
                TogglePlayPause();
            if (leftTrigger && !_prevLeftTriggerBtn)
                splitABCompare = !splitABCompare;

            _prevLeftSecondaryBtn = leftY;
            _prevLeftTriggerBtn = leftTrigger;
            _prevLeftStickClick = leftStickClick;

            if (Mathf.Abs(leftStick.y) > 0.25f)
            {
                float expFactor = Mathf.Exp(leftStick.y * 1.1f * Time.unscaledDeltaTime);
                ringDepthMeters = Mathf.Clamp(ringDepthMeters * expFactor, 0.4f, 15.0f);
            }

            if (Time.unscaledTime >= _nextLeftSeekTime)
            {
                if (leftStick.x > 0.65f)
                {
                    SeekRelative(10.0);
                    _nextLeftSeekTime = Time.unscaledTime + 0.35f;
                }
                else if (leftStick.x < -0.65f)
                {
                    SeekRelative(-10.0);
                    _nextLeftSeekTime = Time.unscaledTime + 0.35f;
                }
            }

            bool primary = input.RightPrimaryDown;
            bool secondary = input.RightSecondaryDown;
            bool grip = input.RightGripDown;
            bool rightStickClick = input.RightStickClickDown;
            Vector2 stick = input.RightStick;

            if (primary && !_prevPrimaryBtn) ToggleActiveSRModel();
            if (secondary && !_prevSecondaryBtn) showFovealRing = !showFovealRing;
            if (grip && !_prevGripBtn) CycleVideoLayout();
            if (rightStickClick && !_prevRightStickClick) TogglePlayPause();

            if (Mathf.Abs(stick.y) > 0.25f)
            {
                if (IsCurrentModeNpu)
                    npuFovDeg = Mathf.Clamp(npuFovDeg + stick.y * 18f * Time.unscaledDeltaTime, 12f, 34f);
                else
                    fovealFovDeg = Mathf.Clamp(fovealFovDeg + stick.y * 22f * Time.unscaledDeltaTime, 16f, 45f);
            }
            if (Mathf.Abs(stick.x) > 0.25f)
            {
                if (IsCurrentModeNpu)
                    npuMicroContrast = Mathf.Clamp01(npuMicroContrast + stick.x * 0.6f * Time.unscaledDeltaTime);
                else
                    sharpness = Mathf.Clamp01(sharpness + stick.x * 0.6f * Time.unscaledDeltaTime);
            }

            _prevPrimaryBtn = primary;
            _prevSecondaryBtn = secondary;
            _prevGripBtn = grip;
            _prevRightStickClick = rightStickClick;
        }

        public void ToggleActiveSRModel()
        {
            if (srMode != FoveatedSRMode.Off)
            {
                _lastActiveSRMode = srMode;
                srMode = FoveatedSRMode.Off;
            }
            else
            {
                srMode = _lastActiveSRMode != FoveatedSRMode.Off
                    ? _lastActiveSRMode
                    : (IsUsingPcRtx
                        ? (_rtxRunner != null && _rtxRunner.IsTrtAvailable && RtxNativeSRRunner.HasModelOnDisk(FoveatedSRMode.Rtx_RealPLKSR2x_192_Optical4x)
                            ? FoveatedSRMode.Rtx_RealPLKSR2x_192_Optical4x
                            : (_rtxRunner != null && _rtxRunner.IsTrtAvailable && RtxNativeSRRunner.HasModelOnDisk(FoveatedSRMode.Rtx_RealPLKSR2x_256_Optical4x)
                                ? FoveatedSRMode.Rtx_RealPLKSR2x_256_Optical4x
                                : (_rtxRunner != null && _rtxRunner.IsTrtAvailable && _rtxRunner.IsVsrAvailable && RtxNativeSRRunner.HasModelOnDisk(FoveatedSRMode.Rtx_RealPLKSR2x_NN_PlusVsr4x)
                                    ? FoveatedSRMode.Rtx_RealPLKSR2x_NN_PlusVsr4x
                                    : (_rtxRunner != null && _rtxRunner.IsTrtAvailable && RtxNativeSRRunner.HasModelOnDisk(FoveatedSRMode.Rtx_Nomos2_RealPLKSR4x_256)
                                        ? FoveatedSRMode.Rtx_Nomos2_RealPLKSR4x_256
                                        : (_rtxRunner != null && _rtxRunner.IsTrtAvailable && RtxNativeSRRunner.HasModelOnDisk(FoveatedSRMode.Rtx_RealPLKSR2x_NN_256)
                                            ? FoveatedSRMode.Rtx_RealPLKSR2x_NN_256
                                            : (_rtxRunner != null && _rtxRunner.IsTrtAvailable && RtxNativeSRRunner.HasModelOnDisk(FoveatedSRMode.Rtx_NomosUni2x_SPAN_256)
                                                ? FoveatedSRMode.Rtx_NomosUni2x_SPAN_256
                                                : (_rtxRunner != null && _rtxRunner.IsVsrAvailable ? FoveatedSRMode.Rtx_NvidiaVsr_Q4_DeblurMed : FoveatedSRMode.Rtx_ClearReality_4x)))))))
                        : FoveatedSRMode.Npu_ClearReality_4x_192_W8A16);
            }
        }

        public void CycleSRMode()
        {
            srMode = (FoveatedSRMode)(((int)srMode + 1) % SRModeCount);
            if (srMode != FoveatedSRMode.Off)
                _lastActiveSRMode = srMode;
        }

        public void SetSRMode(int modeIndex)
        {
            if (modeIndex >= 0 && modeIndex < SRModeCount)
            {
                srMode = (FoveatedSRMode)modeIndex;
                if (srMode != FoveatedSRMode.Off)
                    _lastActiveSRMode = srMode;
            }
        }

        public void SetNpuFov(float fovDeg)
        {
            npuFovDeg = Mathf.Clamp(fovDeg, 12f, 34f);
        }

        public void SetNpuDetailBoost(float level)
        {
            npuMicroContrast = Mathf.Clamp01(level);
        }

        public void SetNeuralPatchSize(int size)
        {
            if (IsUsingPcRtx)
                rtxPatchSize = Mathf.Clamp(size, 192, 320);
            else
                neuralPatchSize = Mathf.Clamp(size, 96, 160);
        }

        public void ToggleFrameSync()
        {
            enableFrameSync = !enableFrameSync;
        }

        public void ToggleAntiShimmer()
        {
            bool next = !(enableTexelSnap && enableTemporalStabilize);
            enableTexelSnap = next;
            enableTemporalStabilize = next;
            _hasSnappedGaze = false;
        }

        public void SetVideoLayout(int layoutIndex)
        {
            if (layoutIndex >= 0 && layoutIndex < 3)
                videoLayout = (PanoramicVideoLayout)layoutIndex;
        }

        public void StepRingDepthCloser()
        {
            for (int i = RingDepthPresets.Length - 1; i >= 0; i--)
            {
                if (ringDepthMeters > RingDepthPresets[i] + 0.05f)
                {
                    ringDepthMeters = RingDepthPresets[i];
                    return;
                }
            }
            ringDepthMeters = RingDepthPresets[0];
        }

        public void StepRingDepthFarther()
        {
            for (int i = 0; i < RingDepthPresets.Length; i++)
            {
                if (ringDepthMeters < RingDepthPresets[i] - 0.05f)
                {
                    ringDepthMeters = RingDepthPresets[i];
                    return;
                }
            }
            ringDepthMeters = RingDepthPresets[RingDepthPresets.Length - 1];
        }

        public void CycleVideoLayout()
        {
            videoLayout = (PanoramicVideoLayout)(((int)videoLayout + 1) % 3);
        }

        public void ToggleTestChart()
        {
            if (videoPlayer != null && videoPlayer.isPrepared)
                useTestChart = !useTestChart;
        }
    }
}
