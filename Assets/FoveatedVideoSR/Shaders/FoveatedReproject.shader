Shader "PicoFoveatedSR/FoveatedReproject"
{
    Properties
    {
        _MainTex ("Panoramic Video", 2D) = "black" {}
    }

    SubShader
    {
        Tags { "RenderPipeline" = "UniversalPipeline" }
        Cull Off ZWrite Off ZTest Always

        Pass
        {
            Name "GazeTangentReproject"

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma target 3.5

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"

            TEXTURE2D(_MainTex);
            SAMPLER(sampler_MainTex);
            float4 _MainTex_TexelSize;

            // Gaze tangent basis in sphere local space
            float3 _GazeForward;
            float3 _GazeRight;
            float3 _GazeUp;
            float _TanHalfFov;

            // Layout mode:
            // 0 = 360 Mono Equirectangular
            // 1 = 180 3D Side-by-Side (Left=0..0.5, Right=0.5..1.0)
            // 2 = 360 3D Over-Under (Left=top 0.5..1.0, Right=bottom 0..0.5)
            int _VideoLayout;
            int _EyeIndex; // 0 = Left, 1 = Right
            int _UseBicubicInput;
            float _UseEquirectCrop;
            float4 _CropRect;  // (minU, minV, sizeU, sizeV) in full sourceTex UV space
            float _CropStride; // exact integer source texels per SR input pixel (1, 2, 3, 4...)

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

            // Direction to panoramic UV with stereo layout support
            bool DirToPanoramaUV(float3 dir, out float2 uv)
            {
                float lon = atan2(dir.x, dir.z); // [-PI, PI], +Z is forward center
                float lat = asin(clamp(dir.y, -1.0, 1.0)); // [-PI/2, PI/2]

                if (_VideoLayout == 1)
                {
                    // VR180 Side-by-Side: front hemisphere [-PI/2, PI/2]
                    float u180 = (lon / PI) + 0.5;
                    float v180 = (lat / PI) + 0.5;
                    if (u180 < 0.0 || u180 > 1.0)
                    {
                        uv = float2(0.0, 0.0);
                        return false;
                    }
                    float eyeOffset = (_EyeIndex == 0) ? 0.0 : 0.5;
                    uv = float2(u180 * 0.5 + eyeOffset, v180);
                    return true;
                }
                else if (_VideoLayout == 2)
                {
                    // 360 Over-Under (Top=Left, Bottom=Right)
                    float u360 = frac((lon / TWO_PI) + 0.5);
                    float v360 = (lat / PI) + 0.5;
                    float eyeOffset = (_EyeIndex == 0) ? 0.5 : 0.0;
                    uv = float2(u360, v360 * 0.5 + eyeOffset);
                    return true;
                }
                else
                {
                    // 360 Mono Equirectangular
                    float u360 = frac((lon / TWO_PI) + 0.5);
                    float v360 = (lat / PI) + 0.5;
                    uv = float2(u360, v360);
                    return true;
                }
            }

            // Fast 4-tap Catmull-Rom bicubic approximation to preserve sharpness during reprojection
            float3 SampleBicubicFast(float2 uv)
            {
                float2 texSize = _MainTex_TexelSize.zw;
                float2 invTexSize = _MainTex_TexelSize.xy;

                float2 samplePos = uv * texSize;
                float2 tc1 = floor(samplePos - 0.5) + 0.5;
                float2 f = samplePos - tc1;
                float2 f2 = f * f;
                float2 f3 = f2 * f;

                float2 w0 = f2 - 0.5 * (f3 + f);
                float2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
                float2 w3 = 0.5 * (f3 - f2);
                float2 w2 = 1.0 - w0 - w1 - w3;

                float2 w12 = w1 + w2;
                float2 offset12 = w2 / max(w12, 1e-5);

                float2 tc0 = (tc1 - 1.0) * invTexSize;
                float2 tc3 = (tc1 + 2.0) * invTexSize;
                float2 tc12 = (tc1 + offset12) * invTexSize;

                float3 result = 0.0;
                result += SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, float2(tc12.x, tc0.y), 0).rgb * (w12.x * w0.y);
                result += SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, float2(tc0.x, tc12.y), 0).rgb * (w0.x * w12.y);
                result += SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, float2(tc12.x, tc12.y), 0).rgb * (w12.x * w12.y);
                result += SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, float2(tc3.x, tc12.y), 0).rgb * (w3.x * w12.y);
                result += SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, float2(tc12.x, tc3.y), 0).rgb * (w12.x * w3.y);

                float totalWeight = (w12.x * w0.y) + (w0.x * w12.y) + (w12.x * w12.y) + (w3.x * w12.y) + (w12.x * w3.y);
                return max(result / max(totalWeight, 1e-5), 0.0);
            }

            // Compute tangent-plane direction -> panorama UV for an arbitrary normalized UV in [0,1]
            bool TangentUVToPanoUV(float2 uv, out float2 panoUV)
            {
                float2 p = (uv * 2.0 - 1.0) * _TanHalfFov;
                float3 dir = normalize(_GazeForward + p.x * _GazeRight + p.y * _GazeUp);
                return DirToPanoramaUV(dir, panoUV);
            }

            half4 Frag(Varyings input) : SV_Target
            {
                if (_UseEquirectCrop > 0.5)
                {
                    float2 eqUV = _CropRect.xy + input.uv * _CropRect.zw;
                    if (_CropStride <= 2.05)
                    {
                        // Stride 1: exact 1:1 native texel center (zero blur).
                        // Stride 2: exact center of 2x2 texel block (hardware bilinear == exact 2x2 box average!).
                        return half4(SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, eqUV, 0).rgb, 1.0);
                    }
                    else
                    {
                        // Stride >= 3: symmetric 4-tap box downsample over the integer stride block
                        float2 du = ddx(eqUV);
                        float2 dv = ddy(eqUV);
                        float3 c0 = SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, eqUV + du * -0.25 + dv * -0.25, 0).rgb;
                        float3 c1 = SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, eqUV + du *  0.25 + dv * -0.25, 0).rgb;
                        float3 c2 = SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, eqUV + du * -0.25 + dv *  0.25, 0).rgb;
                        float3 c3 = SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, eqUV + du *  0.25 + dv *  0.25, 0).rgb;
                        return half4((c0 + c1 + c2 + c3) * 0.25, 1.0);
                    }
                }

                float2 panoUV;
                if (!TangentUVToPanoUV(input.uv, panoUV))
                {
                    return half4(0, 0, 0, 1);
                }

                // Measure source texel footprint per output pixel so downscaling (e.g. 250->128 or 250->192)
                // uses an anti-aliased 2x2 rotated-grid area filter instead of aliasing Catmull-Rom!
                float2 texSize = _MainTex_TexelSize.zw;
                float2 ddxTex = ddx(panoUV) * texSize;
                float2 ddyTex = ddy(panoUV) * texSize;
                float footprint = max(length(ddxTex), length(ddyTex));

                if (footprint > 1.12)
                {
                    // 2x2 rotated-grid supersampled area downsample (eliminates Nyquist noise on 128/192 inputs!)
                    float2 du = ddx(input.uv);
                    float2 dv = ddy(input.uv);
                    static const float2 rg[4] = {
                        float2(-0.375, -0.125),
                        float2( 0.125, -0.375),
                        float2( 0.375,  0.125),
                        float2(-0.125,  0.375)
                    };
                    float3 acc = 0.0;
                    float wSum = 0.0;
                    [unroll]
                    for (int i = 0; i < 4; i++)
                    {
                        float2 sUV;
                        if (TangentUVToPanoUV(input.uv + du * rg[i].x + dv * rg[i].y, sUV))
                        {
                            acc += SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, sUV, 0).rgb;
                            wSum += 1.0;
                        }
                    }
                    float3 aaCol = (wSum > 0.5) ? (acc / wSum) : SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, panoUV, 0).rgb;
                    return half4(aaCol, 1.0);
                }

                float3 col;
                if (_UseBicubicInput > 0)
                {
                    col = SampleBicubicFast(panoUV);
                }
                else
                {
                    col = SAMPLE_TEXTURE2D_LOD(_MainTex, sampler_MainTex, panoUV, 0).rgb;
                }

                return half4(col, 1.0);
            }
            ENDHLSL
        }
    }
}
