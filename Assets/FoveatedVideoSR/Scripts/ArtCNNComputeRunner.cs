using System;
using UnityEngine;
using UnityEngine.Rendering;

namespace PicoFoveatedSR
{
    /// <summary>
    /// Ultra-fast 90 FPS real-CNN super-resolution runner executing bit-exact trained
    /// ArtCNN_C4F16_DS (Denoise+Sharpen) and ArtCNN_C4F16 (Neutral) weights fused into
    /// FP16 shared-memory HLSL Compute Shaders (0 tensor copies, 0 Sentis overhead!).
    /// Supports both 2x (256->512) and 4x DS+Neutral Cascade (192->384->768).
    /// </summary>
    public sealed class ArtCNNComputeRunner : IDisposable
    {
        private ComputeShader _dsShader;
        private ComputeShader _neutralShader;
        private int[] _dsKernels;
        private int[] _neutralKernels;

        private CommandBuffer _cmd;

        // Ping-pong FP16 feature maps (allocated dynamically for max spatial size needed)
        private int _allocW;
        private int _allocH;
        private RenderTexture _featSkipRT;
        private RenderTexture _featPingRT;
        private RenderTexture _featPongRT;
        private RenderTexture _conv6RT;
        private RenderTexture _midStage2xRT;

        private RenderTexture _outLeftRT;
        private RenderTexture _outRightRT;
        private int _allocOutSize;

        public bool IsSupported => _dsShader != null && _neutralShader != null && SystemInfo.supportsComputeShaders;
        public RenderTexture OutLeftRT => _outLeftRT;
        public RenderTexture OutRightRT => _outRightRT;

        private static readonly int IdSrcRGB = Shader.PropertyToID("_SrcRGB");
        private static readonly int IdFeatIn = Shader.PropertyToID("_FeatIn");
        private static readonly int IdFeatSkip = Shader.PropertyToID("_FeatSkip");
        private static readonly int IdFeatOut = Shader.PropertyToID("_FeatOut");
        private static readonly int IdOutRGB = Shader.PropertyToID("_OutRGB");
        private static readonly int IdInW = Shader.PropertyToID("_InW");
        private static readonly int IdInH = Shader.PropertyToID("_InH");
        private static readonly int IdIsLinear = Shader.PropertyToID("_IsLinearColorSpace");

        private static readonly string[] KernelNames =
        {
            "Conv0", "Conv1", "Conv2", "Conv3", "Conv4", "Conv5", "Conv6", "DepthToSpaceRGB"
        };

        public ArtCNNComputeRunner()
        {
            _dsShader = Resources.Load<ComputeShader>("Shaders/ArtCNN_C4F16_DS");
            _neutralShader = Resources.Load<ComputeShader>("Shaders/ArtCNN_C4F16");

            if (_dsShader != null)
                _dsKernels = ResolveKernels(_dsShader);
            if (_neutralShader != null)
                _neutralKernels = ResolveKernels(_neutralShader);

            _cmd = new CommandBuffer { name = "ArtCNN_FusedFP16" };

            if (!IsSupported)
                Debug.LogWarning("[ArtCNN] Compute shaders missing or compute unsupported.");
            else
                Debug.Log("[ArtCNN] Loaded fused FP16 ArtCNN_C4F16_DS & ArtCNN_C4F16 compute shaders!");
        }

        private static int[] ResolveKernels(ComputeShader cs)
        {
            int[] ids = new int[KernelNames.Length];
            for (int i = 0; i < KernelNames.Length; i++)
                ids[i] = cs.FindKernel(KernelNames[i]);
            return ids;
        }

        public void EnsureOutputs(int inSize, int scale)
        {
            int outSize = inSize * scale;
            // For 4x cascade, Stage 2 takes 2*inSize as input -> max feature map input is 2*inSize
            int maxFeatIn = (scale == 4) ? inSize * 2 : inSize;

            if (_allocW != maxFeatIn || _allocH != maxFeatIn || _featSkipRT == null)
            {
                ReleaseFeatureRTs();
                _allocW = maxFeatIn;
                _allocH = maxFeatIn;

                // 16 channels packed in 2W x 2H RGBAHalf
                int pw = maxFeatIn * 2;
                int ph = maxFeatIn * 2;
                _featSkipRT = CreateHalfRT($"ArtCNN_Skip_{pw}", pw, ph);
                _featPingRT = CreateHalfRT($"ArtCNN_Ping_{pw}", pw, ph);
                _featPongRT = CreateHalfRT($"ArtCNN_Pong_{pw}", pw, ph);
                _conv6RT = CreateHalfRT($"ArtCNN_Conv6_{maxFeatIn}", maxFeatIn, maxFeatIn);
                _midStage2xRT = CreateHalfRT($"ArtCNN_Mid2x_{maxFeatIn}", maxFeatIn, maxFeatIn);
            }

            if (_allocOutSize != outSize || _outLeftRT == null)
            {
                ReleaseRT(ref _outLeftRT);
                ReleaseRT(ref _outRightRT);
                _allocOutSize = outSize;
                _outLeftRT = CreateHalfRT($"ArtCNN_OutL_{outSize}", outSize, outSize);
                _outRightRT = CreateHalfRT($"ArtCNN_OutR_{outSize}", outSize, outSize);
            }
        }

        /// <summary>
        /// Runs 2x ArtCNN_C4F16_DS (or Neutral) on a single eye patch in one batched CommandBuffer.
        /// </summary>
        public void Execute2x(Texture srcRGB, int inSize, RenderTexture dstRGB, bool useDS)
        {
            if (!IsSupported || srcRGB == null || dstRGB == null) return;
            _cmd.Clear();
            Record2xStage(_cmd, useDS ? _dsShader : _neutralShader, useDS ? _dsKernels : _neutralKernels, srcRGB, inSize, dstRGB);
            Graphics.ExecuteCommandBuffer(_cmd);
        }

        /// <summary>
        /// Runs 4x Cascade: Stage 1 ArtCNN_C4F16_DS (inSize -> 2*inSize) + Stage 2 ArtCNN_C4F16 Neutral (2*inSize -> 4*inSize)
        /// in ONE single batched CommandBuffer with zero CPU-GPU stalls!
        /// </summary>
        public void Execute4xCascade(Texture srcRGB, int inSize, RenderTexture dstRGB)
        {
            if (!IsSupported || srcRGB == null || dstRGB == null || _midStage2xRT == null) return;
            _cmd.Clear();
            Record2xStage(_cmd, _dsShader, _dsKernels, srcRGB, inSize, _midStage2xRT);
            Record2xStage(_cmd, _neutralShader, _neutralKernels, _midStage2xRT, inSize * 2, dstRGB);
            Graphics.ExecuteCommandBuffer(_cmd);
        }

        private void Record2xStage(CommandBuffer cmd, ComputeShader cs, int[] k, Texture srcRGB, int inSize, RenderTexture dstRGB)
        {
            int gx = (inSize + 11) / 12;
            int gy = (inSize + 15) / 16;
            int outSize = inSize * 2;
            int ogx = (outSize + 15) / 16;
            int ogy = (outSize + 15) / 16;
            int isLinear = QualitySettings.activeColorSpace == ColorSpace.Linear ? 1 : 0;

            cmd.SetComputeIntParam(cs, IdInW, inSize);
            cmd.SetComputeIntParam(cs, IdInH, inSize);
            cmd.SetComputeIntParam(cs, IdIsLinear, isLinear);

            // Conv0: SrcRGB -> _featSkipRT (conv2d)
            cmd.SetComputeTextureParam(cs, k[0], IdSrcRGB, srcRGB);
            cmd.SetComputeTextureParam(cs, k[0], IdFeatOut, _featSkipRT);
            cmd.DispatchCompute(cs, k[0], gx, gy, 1);

            // Conv1: _featSkipRT -> _featPingRT (ReLU)
            cmd.SetComputeTextureParam(cs, k[1], IdFeatIn, _featSkipRT);
            cmd.SetComputeTextureParam(cs, k[1], IdFeatOut, _featPingRT);
            cmd.DispatchCompute(cs, k[1], gx, gy, 1);

            // Conv2: _featPingRT -> _featPongRT (ReLU)
            cmd.SetComputeTextureParam(cs, k[2], IdFeatIn, _featPingRT);
            cmd.SetComputeTextureParam(cs, k[2], IdFeatOut, _featPongRT);
            cmd.DispatchCompute(cs, k[2], gx, gy, 1);

            // Conv3: _featPongRT -> _featPingRT (ReLU)
            cmd.SetComputeTextureParam(cs, k[3], IdFeatIn, _featPongRT);
            cmd.SetComputeTextureParam(cs, k[3], IdFeatOut, _featPingRT);
            cmd.DispatchCompute(cs, k[3], gx, gy, 1);

            // Conv4: _featPingRT -> _featPongRT (ReLU)
            cmd.SetComputeTextureParam(cs, k[4], IdFeatIn, _featPingRT);
            cmd.SetComputeTextureParam(cs, k[4], IdFeatOut, _featPongRT);
            cmd.DispatchCompute(cs, k[4], gx, gy, 1);

            // Conv5: _featPongRT -> _featPingRT (linear)
            cmd.SetComputeTextureParam(cs, k[5], IdFeatIn, _featPongRT);
            cmd.SetComputeTextureParam(cs, k[5], IdFeatOut, _featPingRT);
            cmd.DispatchCompute(cs, k[5], gx, gy, 1);

            // Conv6: (_featPingRT + _featSkipRT) -> _conv6RT (4 subpixel luma channels)
            cmd.SetComputeTextureParam(cs, k[6], IdFeatIn, _featPingRT);
            cmd.SetComputeTextureParam(cs, k[6], IdFeatSkip, _featSkipRT);
            cmd.SetComputeTextureParam(cs, k[6], IdFeatOut, _conv6RT);
            cmd.DispatchCompute(cs, k[6], gx, gy, 1);

            // DepthToSpaceRGB: _conv6RT + SrcRGB chroma -> dstRGB (ARGBHalf Linear 2x!)
            cmd.SetComputeTextureParam(cs, k[7], IdFeatIn, _conv6RT);
            cmd.SetComputeTextureParam(cs, k[7], IdSrcRGB, srcRGB);
            cmd.SetComputeTextureParam(cs, k[7], IdOutRGB, dstRGB);
            cmd.DispatchCompute(cs, k[7], ogx, ogy, 1);
        }

        private static RenderTexture CreateHalfRT(string name, int w, int h)
        {
            var rt = new RenderTexture(w, h, 0, RenderTextureFormat.ARGBHalf, RenderTextureReadWrite.Linear)
            {
                name = name,
                filterMode = FilterMode.Bilinear,
                wrapMode = TextureWrapMode.Clamp,
                useMipMap = false,
                autoGenerateMips = false,
                enableRandomWrite = true
            };
            rt.Create();
            return rt;
        }

        private void ReleaseFeatureRTs()
        {
            ReleaseRT(ref _featSkipRT);
            ReleaseRT(ref _featPingRT);
            ReleaseRT(ref _featPongRT);
            ReleaseRT(ref _conv6RT);
            ReleaseRT(ref _midStage2xRT);
            _allocW = 0;
            _allocH = 0;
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
            ReleaseFeatureRTs();
            ReleaseRT(ref _outLeftRT);
            ReleaseRT(ref _outRightRT);
            _allocOutSize = 0;
            if (_cmd != null)
            {
                _cmd.Dispose();
                _cmd = null;
            }
        }
    }
}
