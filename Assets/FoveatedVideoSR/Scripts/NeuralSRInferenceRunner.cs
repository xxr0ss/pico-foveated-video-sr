using System;
using System.Collections;
using System.Diagnostics;
using Unity.InferenceEngine;
using UnityEngine;
using Debug = UnityEngine.Debug;

namespace PicoFoveatedSR
{
    public struct CapturedGazeFrame
    {
        public Vector3 Fwd, Right, Up;
        public Vector3 FwdL, RightL, UpL;
        public Vector3 FwdR, RightR, UpR;
        public float TanHalfFov;
        public bool IsStereo;
        public bool Valid;
        public bool UseEquirectCrop;
        public Vector4 CropRectL; // (minU, minV, sizeU, sizeV) in full sourceTex UV space
        public Vector4 CropRectR;
        public float CropStride;  // exact integer source texels per SR input pixel
    }

    /// <summary>
    /// Time-sliced, gaze-locked GPUCompute neural super-resolution runner built on Unity.InferenceEngine.
    /// Runs 4 real trained ONNX/Sentis 4x models without blocking VR head tracking:
    ///   - 4xNomosUni_SPAN (1.6MB FP32 -> 0.8MB FP16)
    ///   - realesr_general_x4v3 (4.7MB FP32 -> 2.3MB FP16, dn=0.5)
    ///   - 4x_UltraSharpV2_Lite (28.4MB FP32 -> 14.2MB FP16, RealPLKSR 2025/26 SOTA)
    ///   - RealESRGAN_x4plus (64MB FP32 -> 32MB FP16, RRDBNet)
    /// </summary>
    public sealed class NeuralSRInferenceRunner : IDisposable
    {
        private enum JobState
        {
            Idle,
            RunningEye0,
            RunningEye1
        }

        private FoveatedSRMode _loadedMode = FoveatedSRMode.Off;
        private ModelAsset _loadedAsset;
        private Worker _worker;
        private Tensor<float> _inputTensor;
        private IEnumerator _scheduleIter;
        private JobState _state = JobState.Idle;

        private int _allocatedInSize;
        private RenderTexture _inLeftRT;
        private RenderTexture _inRightRT;
        private RenderTexture _uavStagingLeftRT;
        private RenderTexture _uavStagingRightRT;
        private RenderTexture _activeLeftRT;
        private RenderTexture _activeRightRT;

        private CapturedGazeFrame _pendingGaze;
        private CapturedGazeFrame _activeGaze;

        private readonly Stopwatch _frameWatch = new Stopwatch();
        private readonly Stopwatch _jobWatch = new Stopwatch();
        private int _totalLayers;
        private int _completedLayersInEye;
        private int _layersPerFrame = 32;
        private float _cpuBudgetMs = 4.0f;

        public bool HasCompletedOutput => _activeGaze.Valid && _activeLeftRT != null;
        public bool IsLoaded => _worker != null;
        public string LastError { get; private set; } = "";
        public float SmoothedUpdateHz { get; private set; }
        public float LastJobMs { get; private set; }
        public int CurrentModelLayers => _totalLayers;
        public float CurrentJobProgress01
        {
            get
            {
                if (_totalLayers <= 0 || _state == JobState.Idle) return 1f;
                float eyeFrac = Mathf.Clamp01((float)_completedLayersInEye / _totalLayers);
                if (!_pendingGaze.IsStereo) return eyeFrac;
                return _state == JobState.RunningEye0 ? eyeFrac * 0.5f : 0.5f + eyeFrac * 0.5f;
            }
        }

        public RenderTexture ActiveLeftRT => _activeLeftRT;
        public RenderTexture ActiveRightRT => _activeRightRT;
        public CapturedGazeFrame ActiveGaze => _activeGaze;
        public RenderTexture InputLeftRT => _inLeftRT;
        public RenderTexture InputRightRT => _inRightRT;

        public static bool IsNeuralMode(FoveatedSRMode mode)
        {
            return mode == FoveatedSRMode.Neural_SPAN_4x
                || mode == FoveatedSRMode.Neural_RealESR_General_4x
                || mode == FoveatedSRMode.Neural_UltraSharpV2_Lite_4x
                || mode == FoveatedSRMode.Neural_RealESRGAN_x4plus_4x;
        }

        public static string GetModelResourcePath(FoveatedSRMode mode)
        {
            return mode switch
            {
                FoveatedSRMode.Neural_SPAN_4x => "Models/4xNomosUni_SPAN",
                FoveatedSRMode.Neural_RealESR_General_4x => "Models/realesr_general_x4v3",
                FoveatedSRMode.Neural_UltraSharpV2_Lite_4x => "Models/4x_UltraSharpV2_Lite",
                FoveatedSRMode.Neural_RealESRGAN_x4plus_4x => "Models/RealESRGAN_x4plus",
                _ => null
            };
        }

        public bool EnsureModelLoaded(FoveatedSRMode mode)
        {
            if (!IsNeuralMode(mode))
            {
                UnloadModel();
                return false;
            }

            if (_loadedMode == mode && _worker != null)
                return true;

            UnloadModel();
            _loadedMode = mode;
            LastError = "";

            string resPath = GetModelResourcePath(mode);
            try
            {
                _loadedAsset = Resources.Load<ModelAsset>(resPath);
                if (_loadedAsset == null)
                {
                    LastError = $"模型未找到: Resources/{resPath}";
                    Debug.LogError($"[NeuralSR] {LastError}");
                    return false;
                }

                Model runtimeModel = ModelLoader.Load(_loadedAsset);
                _totalLayers = runtimeModel.layers != null ? runtimeModel.layers.Count : 64;

                BackendType backend = SystemInfo.supportsComputeShaders ? BackendType.GPUCompute : BackendType.CPU;
                _worker = new Worker(runtimeModel, backend);

                // Tune GPU time-slicing per model for Adreno Vulkan so VR head tracking stays at 72-90 FPS!
                // (In GPUCompute, ScheduleIterable queues GPU dispatches immediately, so small layer slices keep FrmGpu <= 4-5ms.)
                switch (mode)
                {
                    case FoveatedSRMode.Neural_SPAN_4x:
                        _layersPerFrame = 8;    // 62 layers -> ~8 frames/eye (~3-4ms GPU/frame!)
                        _cpuBudgetMs = 3.0f;
                        break;
                    case FoveatedSRMode.Neural_RealESR_General_4x:
                        _layersPerFrame = 6;    // 138 layers -> smooth ~3-4ms GPU/frame
                        _cpuBudgetMs = 3.0f;
                        break;
                    case FoveatedSRMode.Neural_UltraSharpV2_Lite_4x:
                        _layersPerFrame = 4;    // 654 layers -> smooth ~4ms GPU/frame
                        _cpuBudgetMs = 2.5f;
                        break;
                    case FoveatedSRMode.Neural_RealESRGAN_x4plus_4x:
                        _layersPerFrame = 3;    // 1024 layers -> smooth ~4ms GPU/frame
                        _cpuBudgetMs = 2.5f;
                        break;
                }

                Debug.Log($"[NeuralSR] Loaded {resPath} ({_totalLayers} layers, backend={backend}, slice={_layersPerFrame}/frame)");
                return true;
            }
            catch (Exception ex)
            {
                LastError = $"模型加载失败: {ex.Message}";
                Debug.LogError($"[NeuralSR] Failed to load {resPath}: {ex}");
                UnloadModel();
                _loadedMode = mode; // Don't retry every frame until mode changes
                return false;
            }
        }

        public void EnsureTextures(int inSize, FoveatedSRMode activeMode)
        {
            // Keep 4x output <= 640x640 (51,200 compute groups) so Adreno Vulkan never exceeds maxComputeWorkGroupCount=65535!
            inSize = Mathf.Clamp(inSize, 96, 160);
            if (_allocatedInSize == inSize && _inLeftRT != null && _inputTensor != null)
                return;

            // If a ScheduleIterable was in-flight when resolution changed, recreate Worker cleanly so
            // ModelStorage.DisposeOnExecute() never hits stale null tensors!
            if (_scheduleIter != null || _state != JobState.Idle)
            {
                UnloadModel();
                EnsureModelLoaded(activeMode);
            }

            _scheduleIter = null;
            _state = JobState.Idle;
            _activeGaze.Valid = false;

            ReleaseTextures();
            _allocatedInSize = inSize;
            int outSize = inSize * 4;

            // Inputs use Default (sRGB in Linear project) so TextureConverter.ToTensor converts Linear->sRGB [0,1]
            _inLeftRT = CreateRT($"NeuralInL_{inSize}", inSize, inSize, RenderTextureReadWrite.Default, randomWrite: false);
            _inRightRT = CreateRT($"NeuralInR_{inSize}", inSize, inSize, RenderTextureReadWrite.Default, randomWrite: false);

            // UAV staging uses Linear (R8G8B8A8_UNORM + enableRandomWrite) for 100% legal Vulkan compute writes
            _uavStagingLeftRT = CreateRT($"NeuralStageL_{outSize}", outSize, outSize, RenderTextureReadWrite.Linear, randomWrite: true);
            _uavStagingRightRT = CreateRT($"NeuralStageR_{outSize}", outSize, outSize, RenderTextureReadWrite.Linear, randomWrite: true);

            // Active compositing RTs use Default (sRGB) after Pass 4 exact sRGB->Linear conversion
            _activeLeftRT = CreateRT($"NeuralActiveL_{outSize}", outSize, outSize, RenderTextureReadWrite.Default, randomWrite: false);
            _activeRightRT = CreateRT($"NeuralActiveR_{outSize}", outSize, outSize, RenderTextureReadWrite.Default, randomWrite: false);

            _inputTensor = new Tensor<float>(new TensorShape(1, 3, inSize, inSize));
        }

        /// <summary>
        /// Advances the time-sliced neural SR pipeline.
        /// Calls captureInputs() only when starting a new inference job so the captured gaze matches the input patch.
        /// </summary>
        public void Step(
            FoveatedSRMode mode,
            int inSize,
            CapturedGazeFrame currentGaze,
            Action<RenderTexture, RenderTexture> captureInputs,
            Material colorConvertMat,
            int colorConvertPass)
        {
            if (!EnsureModelLoaded(mode))
                return;

            EnsureTextures(inSize, mode);

            if (_worker == null || _inputTensor == null)
                return;

            // 1. Start a fresh job if idle
            if (_state == JobState.Idle)
            {
                _pendingGaze = currentGaze;
                _pendingGaze.Valid = true;
                captureInputs(_inLeftRT, _inRightRT);

                TextureConverter.ToTensor(_inLeftRT, _inputTensor);
                _scheduleIter = _worker.ScheduleIterable(_inputTensor);
                _completedLayersInEye = 0;
                _state = JobState.RunningEye0;
                _jobWatch.Restart();
            }

            // 2. Execute a frame-budgeted slice of layers
            _frameWatch.Restart();
            int layersThisFrame = 0;
            bool finishedEye = false;

            try
            {
                while (layersThisFrame < _layersPerFrame && _frameWatch.Elapsed.TotalMilliseconds < _cpuBudgetMs)
                {
                    if (_scheduleIter == null || !_scheduleIter.MoveNext())
                    {
                        finishedEye = true;
                        break;
                    }
                    layersThisFrame++;
                    _completedLayersInEye++;
                }
            }
            catch (Exception ex)
            {
                LastError = $"推理异常: {ex.Message}";
                Debug.LogError($"[NeuralSR] Inference exception in {mode}: {ex}");
                // Recreate worker cleanly on next frame so ModelStorage never gets stuck in null-dispose loop
                UnloadModel();
                return;
            }

            if (!finishedEye)
                return;

            // 3. Eye finished -> copy GPU tensor straight into UAV staging RenderTexture (zero CPU readback!)
            var outTensor = _worker.PeekOutput() as Tensor<float>;
            if (outTensor == null)
            {
                LastError = "模型输出非 Float 张量";
                _state = JobState.Idle;
                return;
            }

            if (_state == JobState.RunningEye0)
            {
                TextureConverter.RenderToTexture(outTensor, _uavStagingLeftRT);

                if (_pendingGaze.IsStereo)
                {
                    TextureConverter.ToTensor(_inRightRT, _inputTensor);
                    _scheduleIter = _worker.ScheduleIterable(_inputTensor);
                    _completedLayersInEye = 0;
                    _state = JobState.RunningEye1;
                    return;
                }
                else
                {
                    CommitCompletedOutputs(colorConvertMat, colorConvertPass, isStereo: false);
                }
            }
            else if (_state == JobState.RunningEye1)
            {
                TextureConverter.RenderToTexture(outTensor, _uavStagingRightRT);
                CommitCompletedOutputs(colorConvertMat, colorConvertPass, isStereo: true);
            }
        }

        private void CommitCompletedOutputs(Material colorConvertMat, int colorConvertPass, bool isStereo)
        {
            // Exact sRGB -> Linear transfer into active sRGB RTs so there is ZERO gamma seam with _MainTex
            if (colorConvertMat != null)
            {
                Graphics.Blit(_uavStagingLeftRT, _activeLeftRT, colorConvertMat, colorConvertPass);
                if (isStereo)
                    Graphics.Blit(_uavStagingRightRT, _activeRightRT, colorConvertMat, colorConvertPass);
            }
            else
            {
                Graphics.Blit(_uavStagingLeftRT, _activeLeftRT);
                if (isStereo)
                    Graphics.Blit(_uavStagingRightRT, _activeRightRT);
            }

            _activeGaze = _pendingGaze;
            _activeGaze.Valid = true;

            _jobWatch.Stop();
            float ms = Mathf.Max((float)_jobWatch.Elapsed.TotalMilliseconds, 0.5f);
            LastJobMs = LastJobMs <= 0.1f ? ms : Mathf.Lerp(LastJobMs, ms, 0.25f);
            float hz = 1000f / Mathf.Max(LastJobMs, 1f);
            SmoothedUpdateHz = SmoothedUpdateHz <= 0.1f ? hz : Mathf.Lerp(SmoothedUpdateHz, hz, 0.25f);

            _scheduleIter = null;
            _state = JobState.Idle;
        }

        public void UnloadModel()
        {
            _scheduleIter = null;
            _state = JobState.Idle;
            _activeGaze.Valid = false;
            SmoothedUpdateHz = 0f;
            LastJobMs = 0f;
            _totalLayers = 0;

            if (_worker != null)
            {
                _worker.Dispose();
                _worker = null;
            }

            if (_loadedAsset != null)
            {
                Resources.UnloadAsset(_loadedAsset);
                _loadedAsset = null;
            }

            _loadedMode = FoveatedSRMode.Off;
        }

        private static RenderTexture CreateRT(string name, int w, int h, RenderTextureReadWrite rw, bool randomWrite)
        {
            var rt = new RenderTexture(w, h, 0, RenderTextureFormat.ARGB32, rw)
            {
                name = name,
                filterMode = FilterMode.Bilinear,
                wrapMode = TextureWrapMode.Clamp,
                useMipMap = false,
                autoGenerateMips = false,
                enableRandomWrite = randomWrite
            };
            rt.Create();
            return rt;
        }

        private void ReleaseTextures()
        {
            ReleaseRT(ref _inLeftRT);
            ReleaseRT(ref _inRightRT);
            ReleaseRT(ref _uavStagingLeftRT);
            ReleaseRT(ref _uavStagingRightRT);
            ReleaseRT(ref _activeLeftRT);
            ReleaseRT(ref _activeRightRT);

            if (_inputTensor != null)
            {
                _inputTensor.Dispose();
                _inputTensor = null;
            }
            _allocatedInSize = 0;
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
            UnloadModel();
            ReleaseTextures();
        }
    }
}
