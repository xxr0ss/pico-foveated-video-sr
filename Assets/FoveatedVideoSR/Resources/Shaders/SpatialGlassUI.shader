Shader "PicoFoveatedSR/SpatialGlassUI"
{
    Properties
    {
        [PerRendererData] _MainTex ("Sprite Texture", 2D) = "white" {}
        _Color ("Tint", Color) = (1,1,1,1)
        _RimColor ("Rim Color", Color) = (0.08, 0.14, 0.24, 1.0)
        _SheenColor ("Sheen Color", Color) = (1.0, 1.0, 1.0, 1.0)
        _StencilComp ("Stencil Comparison", Float) = 8
        _Stencil ("Stencil ID", Float) = 0
        _StencilOp ("Stencil Operation", Float) = 0
        _StencilWriteMask ("Stencil Write Mask", Float) = 255
        _StencilReadMask ("Stencil Read Mask", Float) = 255
        _ColorMask ("Color Mask", Float) = 15
    }

    SubShader
    {
        Tags
        {
            "Queue" = "Transparent"
            "IgnoreProjector" = "True"
            "RenderType" = "Transparent"
            "PreviewType" = "Plane"
            "CanUseSpriteAtlas" = "False"
            "RenderPipeline" = "UniversalPipeline"
        }

        Stencil
        {
            Ref [_Stencil]
            Comp [_StencilComp]
            Pass [_StencilOp]
            ReadMask [_StencilReadMask]
            WriteMask [_StencilWriteMask]
        }

        Cull Off
        Lighting Off
        ZWrite Off
        ZTest [unity_GUIZTestMode]
        Blend SrcAlpha OneMinusSrcAlpha
        ColorMask [_ColorMask]

        Pass
        {
            Name "SpatialGlassSDF"

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma target 3.5

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"

            struct Attributes
            {
                float4 positionOS : POSITION;
                float4 color      : COLOR;
                float2 uv0        : TEXCOORD0; // Padded UV in [0..1]
                float2 uv1        : TEXCOORD1; // (rectWidth, rectHeight) in canvas px
                float2 uv2        : TEXCOORD2; // (cornerRadiusPx, borderWidthPx)
                float2 uv3        : TEXCOORD3; // (rimAlpha, topSheen)
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float4 color      : COLOR;
                float2 uv0        : TEXCOORD0;
                float2 sizePx     : TEXCOORD1;
                float2 shapePx    : TEXCOORD2;
                float2 rimParams  : TEXCOORD3;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            float4 _Color;
            float4 _RimColor;
            float4 _SheenColor;

            Varyings Vert(Attributes input)
            {
                Varyings output;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);

                output.positionCS = TransformObjectToHClip(input.positionOS.xyz);
                output.color = input.color * _Color;
                output.uv0 = input.uv0;
                output.sizePx = input.uv1;
                output.shapePx = input.uv2;
                output.rimParams = input.uv3;
                return output;
            }

            half4 Frag(Varyings input) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);

                // Extra 3px outward quad padding so analytical SDF anti-aliasing NEVER hits raw polygon edges!
                const float padPx = 3.0;
                float2 size = max(input.sizePx, float2(2.0, 2.0));
                float2 halfSize = size * 0.5;
                float2 p = (input.uv0 - 0.5) * (size + padPx * 2.0);

                // Clamp radius cleanly so pills (radius = height * 0.5) form MATHEMATICALLY EXACT semicircles!
                float radius = clamp(input.shapePx.x, 0.0, min(halfSize.x, halfSize.y));
                float borderW = max(input.shapePx.y, 0.0);
                float rimAlpha = input.rimParams.x;
                float topSheen = input.rimParams.y;

                // Exact Euclidean signed distance to rounded rectangle in canvas-pixel units
                float2 q = abs(p) - (halfSize - radius);
                float sdf = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;

                // Screen-space derivative analytical anti-aliasing (zero jaggies at any VR angle/distance!)
                float aa = max(fwidth(sdf), 0.55);
                float fillMask = 1.0 - smoothstep(-aa * 0.65, aa * 0.65, sdf);
                if (fillMask <= 0.001)
                    discard;

                // Subtle diagonal optical sheen (top-left warm-luminous highlight -> bottom-right calm mist)
                float nx = saturate(p.x / max(size.x, 1.0) + 0.5);
                float ny = saturate(p.y / max(size.y, 1.0) + 0.5);
                float diag = saturate(ny * 0.72 + (1.0 - nx) * 0.28);

                float3 sheenCol = _SheenColor.rgb;
                float sheenStrength = diag * topSheen * 0.28 * _SheenColor.a;
                float3 fillCol = lerp(input.color.rgb, sheenCol, sheenStrength);
                float fillAlpha = input.color.a * fillMask;

                // Crisp hairline rim bezel (cool slate on Light porcelain glass, luminous white on Dark glass)
                float rimA = 0.0;
                if (borderW > 0.05 && rimAlpha > 0.001)
                {
                    float rimCenter = -borderW * 0.5;
                    float rimDist = abs(sdf - rimCenter);
                    float rimBand = 1.0 - smoothstep(borderW * 0.5 - aa * 0.50, borderW * 0.5 + aa * 0.50, rimDist);
                    float specAngle = lerp(0.75, 1.18, diag);
                    float groupVis = saturate(input.color.a * 4.0);
                    rimA = saturate(rimBand * rimAlpha * _RimColor.a * specAngle * fillMask * groupVis);
                }

                // Soft luminous inner bevel strictly when sheen is enabled
                float innerHL = 0.0;
                if (topSheen > 0.02)
                {
                    float topEdge = smoothstep(0.60, 1.0, diag) * smoothstep(-10.0, -0.5, sdf);
                    innerHL = topEdge * topSheen * 0.16 * _SheenColor.a * fillMask * saturate(input.color.a * 2.5);
                }

                // Standard source-over blend of rim over fill (safe for both light and dark rims!)
                float3 baseCol = lerp(fillCol, sheenCol, saturate(innerHL));
                float outAlpha = rimA + fillAlpha * (1.0 - rimA);
                float3 outCol = (_RimColor.rgb * rimA + baseCol * fillAlpha * (1.0 - rimA)) / max(outAlpha, 0.0001);

                return half4(outCol, saturate(outAlpha));
            }
            ENDHLSL
        }
    }
}
