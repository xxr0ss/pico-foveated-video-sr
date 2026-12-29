Shader "PicoFoveatedSR/FoveatedPanoramaComposite"
{
    Properties
    {
        _MainTex ("Base Panoramic Video", 2D) = "black" {}
        _FovealSRTexL ("Foveal SR Left", 2D) = "black" {}
        _FovealSRTexR ("Foveal SR Right", 2D) = "black" {}
        _EnableSR ("Enable Foveated SR", Float) = 1.0
        _InnerRadius ("Feather Inner Radius", Range(0.1, 0.48)) = 0.36
        _OuterRadius ("Feather Outer Radius", Range(0.2, 0.5)) = 0.49
        _ShowFovealRing ("Show Debug Ring", Float) = 1.0
        _SplitCompare ("Split A/B Compare", Float) = 0.0
    }

    SubShader
    {
        Tags { "RenderType" = "Opaque" "Queue" = "Background" "RenderPipeline" = "UniversalPipeline" }
        Cull Front // Render inside of sphere
        ZWrite Off

        Pass
        {
            Name "FoveatedCompositePass"

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma target 3.5

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"

            TEXTURE2D(_MainTex);
            SAMPLER(sampler_MainTex);

            TEXTURE2D(_FovealSRTexL);
            SAMPLER(sampler_FovealSRTexL);

            TEXTURE2D(_FovealSRTexR);
            SAMPLER(sampler_FovealSRTexR);

            float3 _GazeForward;
            float3 _GazeRight;
            float3 _GazeUp;
            float3 _GazeForwardL;
            float3 _GazeRightL;
            float3 _GazeUpL;
            float3 _GazeForwardR;
            float3 _GazeRightR;
            float3 _GazeUpR;
            float _TanHalfFov;

            // Captured gaze basis of the completed SR texture (prevents swimming during async neural inference)
            float3 _SRGazeForward;
            float3 _SRGazeRight;
            float3 _SRGazeUp;
            float3 _SRGazeForwardL;
            float3 _SRGazeRightL;
            float3 _SRGazeUpL;
            float3 _SRGazeForwardR;
            float3 _SRGazeRightR;
            float3 _SRGazeUpR;
            float _SRTanHalfFov;
            float _SRUseEquirectCrop;
            float4 _SRCropRectL;
            float4 _SRCropRectR;

            int _VideoLayout; // 0 = 360 Mono, 1 = 180 3D SBS, 2 = 360 3D Over-Under
            float _EnableSR;
            float _InnerRadius;
            float _OuterRadius;
            float _ShowFovealRing;
            float _SplitCompare;

            struct Attributes
            {
                float4 positionOS : POSITION;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float3 localDir : TEXCOORD0;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            Varyings Vert(Attributes input)
            {
                Varyings output;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);

                output.positionCS = TransformObjectToHClip(input.positionOS.xyz);
                output.localDir = input.positionOS.xyz;
                return output;
            }

            bool DirToPanoramaUV(float3 dir, int eyeIndex, out float2 uv)
            {
                float lon = atan2(dir.x, dir.z);
                float lat = asin(clamp(dir.y, -1.0, 1.0));

                if (_VideoLayout == 1)
                {
                    float u180 = (lon / PI) + 0.5;
                    float v180 = (lat / PI) + 0.5;
                    if (u180 < 0.0 || u180 > 1.0)
                    {
                        uv = float2(0.0, 0.0);
                        return false;
                    }
                    float eyeOffset = (eyeIndex == 0) ? 0.0 : 0.5;
                    uv = float2(u180 * 0.5 + eyeOffset, v180);
                    return true;
                }
                else if (_VideoLayout == 2)
                {
                    float u360 = frac((lon / TWO_PI) + 0.5);
                    float v360 = (lat / PI) + 0.5;
                    float eyeOffset = (eyeIndex == 0) ? 0.5 : 0.0;
                    uv = float2(u360, v360 * 0.5 + eyeOffset);
                    return true;
                }
                else
                {
                    float u360 = frac((lon / TWO_PI) + 0.5);
                    float v360 = (lat / PI) + 0.5;
                    uv = float2(u360, v360);
                    return true;
                }
            }

            half4 Frag(Varyings input) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);

                int eyeIdx = 0;
                #if defined(UNITY_STEREO_INSTANCING_ENABLED) || defined(UNITY_STEREO_MULTIVIEW_ENABLED)
                    eyeIdx = unity_StereoEyeIndex;
                #endif

                float3 dir = normalize(input.localDir);

                float2 panoUV;
                if (!DirToPanoramaUV(dir, eyeIdx, panoUV))
                {
                    return half4(0.01, 0.01, 0.015, 1.0);
                }

                // Base panoramic video sample
                float3 baseCol = SAMPLE_TEXTURE2D(_MainTex, sampler_MainTex, panoUV).rgb;

                // Select stereo-converged gaze basis for current eye (eliminates double vision on close 0.5m 3D scenes!)
                float3 ringFwd = (eyeIdx == 0) ? _GazeForwardL : _GazeForwardR;
                float3 ringRight = (eyeIdx == 0) ? _GazeRightL : _GazeRightR;
                float3 ringUp = (eyeIdx == 0) ? _GazeUpL : _GazeUpR;

                // Compute stereo-converged ring & A/B split coordinates FIRST so the A/B divider ALWAYS moves with ring depth!
                float rProjZ = dot(dir, ringFwd);
                bool inRingHemisphere = rProjZ > 0.05;
                float2 rDelta = float2(10.0, 10.0);
                float rr = 10.0;
                if (inRingHemisphere)
                {
                    float rProjX = dot(dir, ringRight) / rProjZ;
                    float rProjY = dot(dir, ringUp) / rProjZ;
                    float2 rUV = float2(rProjX, rProjY) / (2.0 * _TanHalfFov) + 0.5;
                    rDelta = rUV - 0.5;
                    rr = length(rDelta);
                }

                // For 3D stereo videos, SR patch uses the captured per-eye gaze basis of the completed SR buffer
                float3 srFwd = (_VideoLayout == 0) ? _SRGazeForward : ((eyeIdx == 0) ? _SRGazeForwardL : _SRGazeForwardR);
                float3 srRight = (_VideoLayout == 0) ? _SRGazeRight : ((eyeIdx == 0) ? _SRGazeRightL : _SRGazeRightR);
                float3 srUp = (_VideoLayout == 0) ? _SRGazeUp : ((eyeIdx == 0) ? _SRGazeUpL : _SRGazeUpR);
                float srTanHalf = max(_SRTanHalfFov, 0.05);

                float3 finalCol = baseCol;

                // Project sphere ray into SR patch UV (integer-texel equirect crop OR tangent-plane fallback)
                float projZ = dot(dir, srFwd);
                bool hasSrUV = false;
                float2 fovUV = float2(0.0, 0.0);
                if (_EnableSR > 0.5)
                {
                    if (_SRUseEquirectCrop > 0.5)
                    {
                        float4 cropRect = (_VideoLayout == 0 || eyeIdx == 0) ? _SRCropRectL : _SRCropRectR;
                        fovUV = (panoUV - cropRect.xy) / max(cropRect.zw, 1e-5);
                        hasSrUV = (fovUV.x >= 0.0 && fovUV.x <= 1.0 && fovUV.y >= 0.0 && fovUV.y <= 1.0);
                    }
                    else if (projZ > 0.05)
                    {
                        float projX = dot(dir, srRight) / projZ;
                        float projY = dot(dir, srUp) / projZ;
                        fovUV = float2(projX, projY) / (2.0 * srTanHalf) + 0.5;
                        hasSrUV = true;
                    }
                }

                if (hasSrUV)
                {
                    float2 delta = fovUV - 0.5;
                    float r = length(delta);

                    if (r < _OuterRadius)
                    {
                        // C2-continuous quintic smootherstep eliminates visible Mach-band edge seam!
                        float t = saturate((_OuterRadius - r) / max(_OuterRadius - _InnerRadius, 0.02));
                        float mask = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);

                        // A/B split cutoff uses stereo-converged rDelta.x so it ALWAYS tracks the ring depth!
                        if (_SplitCompare > 0.5 && inRingHemisphere && rDelta.x < 0.0)
                        {
                            mask = 0.0;
                        }

                        float3 srCol;
                        if (_VideoLayout == 0 || eyeIdx == 0)
                        {
                            srCol = SAMPLE_TEXTURE2D(_FovealSRTexL, sampler_FovealSRTexL, fovUV).rgb;
                        }
                        else
                        {
                            srCol = SAMPLE_TEXTURE2D(_FovealSRTexR, sampler_FovealSRTexR, fovUV).rgb;
                        }

                        finalCol = lerp(baseCol, srCol, mask);

                        // Microscopic +/-0.45 LSB TPDF perceptual dither prevents 8-bit display quantizer
                        // from re-introducing banding contours on smooth skin/wall gradients!
                        float2 dCoord = input.positionCS.xy;
                        float r1 = frac(sin(dot(dCoord, float2(12.9898, 78.233))) * 43758.5453);
                        float r2 = frac(sin(dot(dCoord + float2(17.0, 31.0), float2(39.346, 11.135))) * 43758.5453);
                        float tpdf = (r1 + r2 - 1.0) * (0.45 / 255.0);
                        #if !defined(UNITY_COLORSPACE_GAMMA)
                            // Scale perceptual sRGB dither cleanly into Linear space: d(L)/d(s) ~ 2.2 * sqrt(L)
                            finalCol = max(finalCol + tpdf * (2.2 * sqrt(max(finalCol, 0.002))) * mask, 0.0);
                        #else
                            finalCol = saturate(finalCol + tpdf * mask);
                        #endif
                    }
                }

                // A/B split cyan vertical divider locked 100% to converged ring depth
                if (_EnableSR > 0.5 && _SplitCompare > 0.5 && inRingHemisphere && rr < _OuterRadius && abs(rDelta.x) < 0.0024)
                {
                    finalCol = lerp(finalCol, float3(0.0, 0.95, 1.0), 0.78);
                }

                // Clean subtle single outer gaze ring at user-adjustable depth (no intrusive inner ring or center dot!)
                if (_ShowFovealRing > 0.5 && inRingHemisphere)
                {
                    float ringOuter = smoothstep(0.0038, 0.0, abs(rr - _OuterRadius));
                    float3 ringColor = (_EnableSR > 0.5) ? float3(0.25, 0.92, 1.0) : float3(1.0, 0.45, 0.2);
                    finalCol = lerp(finalCol, ringColor, ringOuter * 0.38);
                }

                return half4(finalCol, 1.0);
            }
            ENDHLSL
        }
    }
}
