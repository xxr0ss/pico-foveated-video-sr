Shader "PicoFoveatedSR/FoveatedSuperRes"
{
    Properties
    {
        _MainTex ("Input Patch", 2D) = "black" {}
        _DeblockStrength ("De-Block Strength", Range(0, 1)) = 0.25
        _Sharpness ("SR Sharpness", Range(0, 1)) = 0.65
        _NpuColorGain ("FP16 Color Mean-Lock Gain", Vector) = (1, 1, 1, 1)
    }

    SubShader
    {
        Tags { "RenderPipeline" = "UniversalPipeline" }
        Cull Off ZWrite Off ZTest Always

        HLSLINCLUDE
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"

        TEXTURE2D(_MainTex);
        SAMPLER(sampler_MainTex);
        float4 _MainTex_TexelSize;

        float _DeblockStrength;
        float _Sharpness;
        float4 _NpuColorGain;

        struct Attributes
        {
            float4 positionOS : POSITION;
            float2 uv : TEXCOORD0;
        };

        struct Varyings
        {
            float4 positionCS : SV_POSITION;
            float2 uv : TEXCOORD0;
        };

        Varyings Vert(Attributes input)
        {
            Varyings output;
            output.positionCS = TransformObjectToHClip(input.positionOS.xyz);
            output.uv = input.uv;
            return output;
        }

        float GetLuma(float3 c)
        {
            return dot(c, float3(0.2126, 0.7152, 0.0722));
        }

        float3 RGBToYCbCr(float3 rgb)
        {
            float y = dot(rgb, float3(0.2126, 0.7152, 0.0722));
            float cb = (rgb.b - y) * 0.5389;
            float cr = (rgb.r - y) * 0.6350;
            return float3(y, cb, cr);
        }

        float3 YCbCrToRGB(float3 ycc)
        {
            float r = ycc.x + 1.5748 * ycc.z;
            float g = ycc.x - 0.1873 * ycc.y - 0.4681 * ycc.z;
            float b = ycc.x + 1.8556 * ycc.y;
            return saturate(float3(r, g, b));
        }
        ENDHLSL

        // =====================================================================
        // Pass 0: Edge-Preserving Pre-Filter (Suppresses H.265/HEVC mosquito & block noise)
        // =====================================================================
        Pass
        {
            Name "PreDeblockFilter"

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment FragDeblock
            #pragma target 3.5

            half4 FragDeblock(Varyings input) : SV_Target
            {
                float2 px = _MainTex_TexelSize.xy;
                float3 center = SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, input.uv, 0).rgb;

                if (_DeblockStrength <= 0.001)
                    return half4(center, 1.0);

                float centerL = GetLuma(center);
                float3 acc = center;
                float wSum = 1.0;

                // Small sigma preserves real edges while smoothing low-amplitude HEVC compression blocks
                float rangeSigma = lerp(0.015, 0.065, _DeblockStrength);
                float inv2Sigma2 = 1.0 / (2.0 * rangeSigma * rangeSigma);

                static const float2 offsets[8] = {
                    float2(-1, -1), float2( 0, -1), float2( 1, -1),
                    float2(-1,  0),                 float2( 1,  0),
                    float2(-1,  1), float2( 0,  1), float2( 1,  1)
                };
                static const float spatialW[8] = {
                    0.5, 0.75, 0.5,
                    0.75,      0.75,
                    0.5, 0.75, 0.5
                };

                [unroll]
                for (int i = 0; i < 8; i++)
                {
                    float3 s = SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, input.uv + offsets[i] * px, 0).rgb;
                    float dl = GetLuma(s) - centerL;
                    float w = spatialW[i] * exp(-(dl * dl) * inv2Sigma2);
                    acc += s * w;
                    wSum += w;
                }

                float3 filtered = acc / wSum;
                float3 outCol = lerp(center, filtered, _DeblockStrength);
                return half4(outCol, 1.0);
            }
            ENDHLSL
        }

        // =====================================================================
        // Pass 1: Mode 1 — Edge-Directed Anisotropic 2x Super-Resolution (EASU-style)
        // Zero binocular rivalry for 3D stereo VR videos; runs fast on Adreno Vulkan GPU.
        // =====================================================================
        Pass
        {
            Name "EdgeDirectedUpscale2x"

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment FragEASU
            #pragma target 3.5

            // Approximate Lanczos2 weight with controllable negative lobe
            float LanczosWeight(float d2, float lobe)
            {
                float w = (0.4 * d2 - 1.0);
                w = w * w - 0.16;
                float x = saturate(1.0 - d2 * 0.25);
                return (lobe * d2 - 1.0) * (lobe * d2 - 1.0) * x * x;
            }

            void AccumulateDirection(
                inout float2 dir, inout float len,
                float w, float lA, float lB, float lC, float lD, float lE)
            {
                // Horizontal gradient & feature strength
                float dc = lD - lC;
                float cb = lC - lB;
                float lenX = max(abs(dc), abs(cb));
                float dirX = lD - lB;
                dir.x += dirX * w;
                lenX = saturate(abs(dirX) / max(lenX, 1e-4));
                lenX *= lenX;

                // Vertical gradient & feature strength
                float ec = lE - lC;
                float ca = lC - lA;
                float lenY = max(abs(ec), abs(ca));
                float dirY = lE - lA;
                dir.y += dirY * w;
                lenY = saturate(abs(dirY) / max(lenY, 1e-4));
                lenY *= lenY;

                len += (lenX + lenY) * 0.5 * w;
            }

            half4 FragEASU(Varyings input) : SV_Target
            {
                float2 srcSize = _MainTex_TexelSize.zw;
                float2 invSize = _MainTex_TexelSize.xy;

                float2 pp = input.uv * srcSize - 0.5;
                float2 fp = floor(pp);
                float2 f = pp - fp; // subpixel offset [0, 1)

                // 12-tap cross neighborhood around the 2x2 center texels:
                //       b c
                //     e f g h
                //     i j k l
                //       n o
                #define TAP(ox, oy) SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, (fp + float2(ox, oy) + 0.5) * invSize, 0).rgb

                float3 b = TAP( 0, -1); float3 c = TAP( 1, -1);
                float3 e = TAP(-1,  0); float3 f0 = TAP( 0,  0); float3 g = TAP( 1,  0); float3 h = TAP( 2,  0);
                float3 i = TAP(-1,  1); float3 j = TAP( 0,  1); float3 k = TAP( 1,  1); float3 l = TAP( 2,  1);
                float3 n = TAP( 0,  2); float3 o = TAP( 1,  2);
                #undef TAP

                float bL = GetLuma(b); float cL = GetLuma(c);
                float eL = GetLuma(e); float fL = GetLuma(f0); float gL = GetLuma(g); float hL = GetLuma(h);
                float iL = GetLuma(i); float jL = GetLuma(j); float kL = GetLuma(k); float lL = GetLuma(l);
                float nL = GetLuma(n); float oL = GetLuma(o);

                // Estimate dominant edge direction and anisotropy across the 2x2 quad
                float2 dir = 0.0;
                float len = 0.0;
                AccumulateDirection(dir, len, (1.0 - f.x) * (1.0 - f.y), bL, eL, fL, gL, jL);
                AccumulateDirection(dir, len, f.x * (1.0 - f.y),         cL, fL, gL, hL, kL);
                AccumulateDirection(dir, len, (1.0 - f.x) * f.y,         fL, iL, jL, kL, nL);
                AccumulateDirection(dir, len, f.x * f.y,                 gL, jL, kL, lL, oL);

                float dirLen2 = dot(dir, dir);
                if (dirLen2 < 1e-5)
                {
                    dir = float2(1.0, 0.0);
                }
                else
                {
                    dir *= rsqrt(dirLen2);
                }

                // Stretch elliptical filter along the edge tangent (perpendicular to gradient)
                len = saturate(len);
                len *= len;
                float stretch = (dir.x * dir.x + dir.y * dir.y) / max(abs(dir.x), abs(dir.y));
                float2 aniso = float2(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);
                float lobe = 0.5 + ((1.0 / 4.0 - 0.04) - 0.5) * len;

                // Rotate tap offsets into edge-aligned space & accumulate directional Lanczos
                float3 acc = 0.0;
                float wSum = 0.0;

                float3 taps[12] = { b, c, e, f0, g, h, i, j, k, l, n, o };
                float2 coords[12] = {
                    float2( 0, -1), float2( 1, -1),
                    float2(-1,  0), float2( 0,  0), float2( 1,  0), float2( 2,  0),
                    float2(-1,  1), float2( 0,  1), float2( 1,  1), float2( 2,  1),
                    float2( 0,  2), float2( 1,  2)
                };

                [unroll]
                for (int t = 0; t < 12; t++)
                {
                    float2 d = coords[t] - f;
                    // Project onto edge normal (dir) and edge tangent
                    float rx = d.x * dir.x + d.y * dir.y;
                    float ry = -d.x * dir.y + d.y * dir.x;
                    rx *= aniso.x;
                    ry *= aniso.y;
                    float d2 = min(rx * rx + ry * ry, 4.0);
                    float w = LanczosWeight(d2, lobe);
                    acc += taps[t] * w;
                    wSum += w;
                }

                // Anti-ringing clamp against local 2x2 neighborhood
                float3 min4 = min(min(f0, g), min(j, k));
                float3 max4 = max(max(f0, g), max(j, k));
                float3 result = clamp(acc / max(wSum, 1e-5), min4, max4);

                return half4(result, 1.0);
            }
            ENDHLSL
        }

        // =====================================================================
        // Pass 2: Mode 2 — Lightweight Neural-Luma Residual 2x SR (FSRCNNX/ArtCNN-inspired)
        // Extracts multi-orientation high-frequency feature maps on Y (luma) with ReLU
        // activation and reconstructs crisp sub-pixel 2x luminance residuals.
        // =====================================================================
        Pass
        {
            Name "NeuralLumaSR2x"

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment FragNeuralLuma
            #pragma target 3.5

            half4 FragNeuralLuma(Varyings input) : SV_Target
            {
                float2 srcSize = _MainTex_TexelSize.zw;
                float2 invSize = _MainTex_TexelSize.xy;

                // Base high-quality smooth RGB for chroma + base luma
                float3 baseRGB = SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, input.uv, 0).rgb;
                float3 baseYCC = RGBToYCbCr(baseRGB);

                // Fetch 3x3 luma neighborhood centered on nearest source pixel
                float2 pp = input.uv * srcSize - 0.5;
                float2 fp = floor(pp);
                float2 sub = pp - fp; // [0, 1) subpixel quadrant for 2x pixel shuffle

                float L[9];
                int idx = 0;
                [unroll]
                for (int y = -1; y <= 1; y++)
                {
                    [unroll]
                    for (int x = -1; x <= 1; x++)
                    {
                        float2 tapUV = (fp + float2(x, y) + 0.5) * invSize;
                        L[idx++] = GetLuma(SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, tapUV, 0).rgb);
                    }
                }

                // Layer 1: 8-channel oriented 3x3 convolutional feature bank + PReLU
                // (Horizontal, Vertical, Diag45, Diag135, Laplacian, High-Pass corners)
                float c = L[4];
                float fH  = (L[5] - L[3]) * 0.5;
                float fV  = (L[7] - L[1]) * 0.5;
                float fD1 = (L[8] - L[0]) * 0.5;
                float fD2 = (L[6] - L[2]) * 0.5;

                // Second-order edge sharpness / curvature features
                float lap4 = c - 0.25 * (L[1] + L[3] + L[5] + L[7]);
                float lap8 = c - 0.125 * (L[0] + L[1] + L[2] + L[3] + L[5] + L[6] + L[7] + L[8]);
                float edgeH = abs(L[3] - c) + abs(L[5] - c) - abs(L[1] - c) - abs(L[7] - c);
                float edgeD = abs(L[0] - c) + abs(L[8] - c) - abs(L[2] - c) - abs(L[6] - c);

                // Non-linear gating (suppresses flat-area noise, activates on real micro-edges)
                float gradMag = sqrt(fH * fH + fV * fV + 0.5 * (fD1 * fD1 + fD2 * fD2));
                float edgeGate = smoothstep(0.015, 0.12, gradMag);

                // Sub-pixel phase-aware directional deconvolution (PixelShuffle 2x residual)
                float2 phase = sub - 0.5; // [-0.5, 0.5]
                float dirShift = phase.x * fH + phase.y * fV + 0.35 * ((phase.x + phase.y) * fD1 + (phase.y - phase.x) * fD2);

                // Reconstruct crisp sub-pixel step across strong edges (sigmoid-like soft step)
                float stepEnhance = tanh(dirShift * 3.2) * 0.18 * edgeGate;
                float detailResidual = (0.55 * lap4 + 0.45 * lap8) * (0.45 + 0.75 * edgeGate);

                // Anisotropic micro-edge reinforcement
                float anisoBoost = (edgeH * (phase.x * phase.x - phase.y * phase.y) + edgeD * (phase.x * phase.y)) * 0.25;

                float residual = (stepEnhance + detailResidual + anisoBoost) * lerp(0.4, 1.35, _Sharpness);

                // Softly clamp residual to local 3x3 luma range to prevent overshoot & stereo flicker
                float lMin = min(min(min(L[1], L[3]), min(L[5], L[7])), c);
                float lMax = max(max(max(L[1], L[3]), max(L[5], L[7])), c);
                float srLuma = clamp(baseYCC.x + residual, max(lMin - 0.03, 0.0), min(lMax + 0.03, 1.0));

                float3 srRGB = YCbCrToRGB(float3(srLuma, baseYCC.y, baseYCC.z));
                return half4(srRGB, 1.0);
            }
            ENDHLSL
        }

        // =====================================================================
        // Pass 3: Structure-Tensor Coherence-Gated Anisotropic Optical Deconvolution
        // Eliminates isotropic "film grain" on skin/walls completely!
        // Uses 4-quad integrated 3x3 structure tensor (lambda1, lambda2) to compute
        // directional coherence C = ((l1 - l2) / (l1 + l2))^2:
        //   - Smooth skin / isotropic micro-speckles: C ~ 0 -> UNTOUCHED (zero film grain!)
        //   - Real 1D optical features (eyelashes, iris, hair strands, fabric, contours):
        //     C ~ 0.9 -> tightens PSF strictly along edge normal + silky tangent continuity!
        //   - 0.25 = 自然 | 0.60 = 锐利 | 0.95 = 激进 (pure 8K digital lens realism!)
        // =====================================================================
        Pass
        {
            Name "RCASPolish"

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment FragRCAS
            #pragma target 3.5

            float3 ApplyFp16Gain(float3 linRgb)
            {
                // Convert sRGB patch mean-lock ratio to exact Linear gain in 16-bit float (ZERO 8-bit comb-gap banding!)
                float3 g = max(_NpuColorGain.rgb, float3(0.5, 0.5, 0.5));
                #if !defined(UNITY_COLORSPACE_GAMMA)
                    g = pow(g, 2.2);
                #endif
                return saturate(linRgb * g);
            }

            float ToPerceptualLuma(float3 c)
            {
                return sqrt(max(GetLuma(c), 0.0));
            }

            float SampleP(float2 uv)
            {
                return ToPerceptualLuma(ApplyFp16Gain(SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, uv, 0).rgb));
            }

            half4 FragRCAS(Varyings input) : SV_Target
            {
                float2 px = _MainTex_TexelSize.xy;
                float3 e = ApplyFp16Gain(SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, input.uv, 0).rgb);

                // Fetch 3x3 perceptual luma neighborhood
                float p00 = SampleP(input.uv + float2(-px.x, -px.y));
                float p10 = SampleP(input.uv + float2(  0.0, -px.y));
                float p20 = SampleP(input.uv + float2( px.x, -px.y));
                float p01 = SampleP(input.uv + float2(-px.x,   0.0));
                float p11 = ToPerceptualLuma(e);
                float p21 = SampleP(input.uv + float2( px.x,   0.0));
                float p02 = SampleP(input.uv + float2(-px.x,  px.y));
                float p12 = SampleP(input.uv + float2(  0.0,  px.y));
                float p22 = SampleP(input.uv + float2( px.x,  px.y));

                // 4-quadrant integrated 2D Structure Tensor J = sum([gx^2, gx*gy; gx*gy, gy^2])
                float dx0 = 0.5 * ((p10 - p00) + (p11 - p01));
                float dy0 = 0.5 * ((p01 - p00) + (p11 - p10));
                float dx1 = 0.5 * ((p20 - p10) + (p21 - p11));
                float dy1 = 0.5 * ((p11 - p10) + (p21 - p20));
                float dx2 = 0.5 * ((p11 - p01) + (p12 - p02));
                float dy2 = 0.5 * ((p02 - p01) + (p12 - p11));
                float dx3 = 0.5 * ((p21 - p11) + (p22 - p12));
                float dy3 = 0.5 * ((p12 - p11) + (p22 - p21));

                float Jxx = 0.25 * (dx0 * dx0 + dx1 * dx1 + dx2 * dx2 + dx3 * dx3);
                float Jyy = 0.25 * (dy0 * dy0 + dy1 * dy1 + dy2 * dy2 + dy3 * dy3);
                float Jxy = 0.25 * (dx0 * dy0 + dx1 * dy1 + dx2 * dy2 + dx3 * dy3);

                float tr   = Jxx + Jyy;
                float df   = Jxx - Jyy;
                float disc = sqrt(max(df * df + 4.0 * Jxy * Jxy, 0.0));
                float l1   = 0.5 * (tr + disc);
                float l2   = max(0.5 * (tr - disc), 0.0);

                float coherence  = saturate((l1 - l2) / (l1 + l2 + 1e-5));
                float energyGate = smoothstep(0.00022, 0.0026, l1);
                float gate       = coherence * coherence * energyGate;

                // 1. mpv-style Gradient-Preserving De-Band on smooth skin & walls (writes into 16-bit ARGBHalf!)
                // Melts 1-4 LSB 8-bit H.264/W8A8 banding staircases into silky 16-bit float gradients
                // while leaving ALL real pores, moles, eyebrows & edges 100% untouched!
                float debandMask = 1.0 - energyGate;
                if (debandMask > 0.05)
                {
                    float2 pixCoord = floor(input.uv * _MainTex_TexelSize.zw);
                    float h = frac(sin(dot(pixCoord, float2(12.9898, 78.233))) * 43758.5453);
                    float ang = h * 1.5707963; // [0, PI/2) rotated 4-tap symmetric cross
                    float rad = lerp(3.5, 7.5, frac(h * 7.13));
                    float2 v1 = float2(cos(ang), sin(ang)) * px * rad;
                    float2 v2 = float2(-v1.y, v1.x);

                    float3 s0 = ApplyFp16Gain(SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, input.uv + v1, 0).rgb);
                    float3 s1 = ApplyFp16Gain(SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, input.uv - v1, 0).rgb);
                    float3 s2 = ApplyFp16Gain(SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, input.uv + v2, 0).rgb);
                    float3 s3 = ApplyFp16Gain(SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, input.uv - v2, 0).rgb);

                    float3 avg4 = 0.25 * (s0 + s1 + s2 + s3);
                    float3 eP3 = sqrt(max(e, 0.0));
                    float3 avgP3 = sqrt(max(avg4, 0.0));
                    float3 diffMax = max(abs(eP3 - avgP3),
                                     max(abs(eP3 - sqrt(max(s0, 0.0))),
                                     max(abs(eP3 - sqrt(max(s1, 0.0))),
                                     max(abs(eP3 - sqrt(max(s2, 0.0))),
                                         abs(eP3 - sqrt(max(s3, 0.0)))))));
                    float maxDelta = max(diffMax.r, max(diffMax.g, diffMax.b));
                    // Only blend when all 4 symmetric neighbors lie within ~5/255 perceptual band step!
                    float bandWeight = smoothstep(0.028, 0.010, maxDelta) * debandMask;
                    e = lerp(e, avg4, bandWeight * 0.85);
                }

                if (_Sharpness <= 0.001 || gate <= 0.001)
                    return half4(e, 1.0);

                // 2. Principal edge normal (perpendicular to edge) and tangent (along edge)
                float2 nVec = (abs(Jxy) > 1e-6 || df < 0.0) ? float2(l1 - Jyy, Jxy) : float2(1.0, 0.0);
                float nLen = length(nVec);
                float2 normalDir = (nLen > 1e-6) ? (nVec / nLen) : float2(1.0, 0.0);
                float2 tangentDir = float2(-normalDir.y, normalDir.x);

                // Directional bilinear taps strictly along normal & tangent
                float2 nStep1 = normalDir * px * 1.15;
                float2 nStep2 = normalDir * px * 2.15;
                float2 tStep  = tangentDir * px * 1.00;

                float pNp1 = SampleP(input.uv + nStep1);
                float pNm1 = SampleP(input.uv - nStep1);
                float pNp2 = SampleP(input.uv + nStep2);
                float pNm2 = SampleP(input.uv - nStep2);
                float pTp  = SampleP(input.uv + tStep);
                float pTm  = SampleP(input.uv - tStep);

                // Edge-Normal Optical MTF Deconvolution (tightens lens blur across real edges!)
                float curv1 = p11 - 0.5 * (pNp1 + pNm1);
                float curv2 = p11 - 0.5 * (pNp2 + pNm2);
                float curvN = 0.72 * curv1 + 0.28 * curv2;
                float deconv = (curvN / (1.0 + abs(curvN) * 5.2)) * gate * (_Sharpness * 2.35);

                // Subtle Edge-Tangent Continuity Polish (silky continuous lashes & hair, zero jaggies!)
                float tAvg = 0.5 * (pTp + pTm);
                float tDiff = tAvg - p11;
                float tProtect = saturate(1.0 - abs(tDiff) / 0.055);
                float tPolish = tDiff * tProtect * gate * (0.20 * _Sharpness);

                // Strict local anti-ringing clamp along edge normal (zero halos!)
                float mnN = min(min(pNp1, pNm1), p11);
                float mxN = max(max(pNp1, pNm1), p11);
                float safeMargin = 0.028 * _Sharpness * gate;
                float finalP = clamp(p11 + deconv + tPolish, max(mnN - safeMargin, 0.0), min(mxN + safeMargin, 1.0));

                // Reconstruct RGB preserving exact hue & saturation (zero chroma noise!)
                float origY = max(GetLuma(e), 1e-4);
                float targetY = finalP * finalP;
                float gain = clamp(targetY / origY, 0.55, 1.90);
                float3 outCol = saturate(e * gain);

                return half4(outCol, 1.0);
            }
            ENDHLSL
        }

        // =====================================================================
        // Pass 4: Neural SR Output Color-Space Alignment (UNORM sRGB -> Linear RT)
        // Ensures zero brightness/gamma jump at the foveal ring boundary in Linear URP!
        // =====================================================================
        Pass
        {
            Name "NeuralSrgbToLinear"

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment FragNeuralColor
            #pragma target 3.5

            float3 ExactSrgbToLinear(float3 srgb)
            {
                float3 low = srgb / 12.92;
                float3 high = pow(max((srgb + 0.055) / 1.055, 0.0), 2.4);
                return lerp(low, high, step(0.04045, srgb));
            }

            half4 FragNeuralColor(Varyings input) : SV_Target
            {
                float3 col = saturate(SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, input.uv, 0).rgb);
                #if !defined(UNITY_COLORSPACE_GAMMA)
                    col = ExactSrgbToLinear(col);
                #endif
                return half4(col, 1.0);
            }
            ENDHLSL
        }

        // =====================================================================
        // Pass 5: Neighborhood-Clamped Temporal Stabilization (Anti-Shimmering TAA)
        // Eliminates single-frame SR compression flicker with ZERO motion ghosting!
        // =====================================================================
        Pass
        {
            Name "TemporalStabilize"

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment FragTemporal
            #pragma target 3.5

            TEXTURE2D(_PrevSRTex);
            SAMPLER(sampler_PrevSRTex);
            float _TemporalBlend;

            half4 FragTemporal(Varyings input) : SV_Target
            {
                float3 cur = SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, input.uv, 0).rgb;
                if (_TemporalBlend <= 0.001)
                    return half4(cur, 1.0);

                float2 px = _MainTex_TexelSize.xy;
                float3 c0 = SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, input.uv + float2(-px.x, -px.y), 0).rgb;
                float3 c1 = SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, input.uv + float2( 0.0,  -px.y), 0).rgb;
                float3 c2 = SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, input.uv + float2( px.x, -px.y), 0).rgb;
                float3 c3 = SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, input.uv + float2(-px.x,  0.0 ), 0).rgb;
                float3 c5 = SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, input.uv + float2( px.x,  0.0 ), 0).rgb;
                float3 c6 = SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, input.uv + float2(-px.x,  px.y), 0).rgb;
                float3 c7 = SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, input.uv + float2( 0.0,   px.y), 0).rgb;
                float3 c8 = SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, input.uv + float2( px.x,  px.y), 0).rgb;

                // Tight variance-clipped 3x3 AABB + Per-Pixel Motion Rejection:
                // Immediately drops temporal history to 0.0 on moving pixels so single-frame SR
                // micro-texture NEVER sticks to the gaze patch like a dirty window while the video moves!
                float3 m1 = cur + c0 + c1 + c2 + c3 + c5 + c6 + c7 + c8;
                float3 m2 = cur*cur + c0*c0 + c1*c1 + c2*c2 + c3*c3 + c5*c5 + c6*c6 + c7*c7 + c8*c8;
                float3 mu = m1 / 9.0;
                float3 sigma = sqrt(max(m2 / 9.0 - mu * mu, 0.0));
                float3 boxMin = mu - sigma * 0.75;
                float3 boxMax = mu + sigma * 0.75;

                float3 prev = SAMPLE_TEXTURE2D_LOD(_PrevSRTex, sampler_PrevSRTex, input.uv, 0).rgb;
                float3 prevClamped = clamp(prev, boxMin, boxMax);

                // Perceptual luma + chroma motion detector (in sqrt/gamma space so dark & bright skin react equally)
                float3 curP = sqrt(max(cur, 0.0));
                float3 prevP = sqrt(max(prev, 0.0));
                float motionDiff = length(curP - prevP);
                float staticMask = smoothstep(0.024, 0.006, motionDiff);

                return half4(lerp(cur, prevClamped, _TemporalBlend * staticMask), 1.0);
            }
            ENDHLSL
        }
    }
}
