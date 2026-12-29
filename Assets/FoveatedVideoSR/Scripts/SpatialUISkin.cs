using UnityEngine;
using UnityEngine.UI;

namespace PicoFoveatedSR
{
    public enum SpatialShapeKind
    {
        RoundedCard = 0,
        CapsulePill = 1,
        Circle = 2
    }

    /// <summary>
    /// Analytical SDF Spatial Glass UI Graphic:
    ///   - Renders mathematically exact rounded cards, true semicircle-cap capsules (NEVER ellipses!),
    ///     and perfect circles with hardware fwidth() anti-aliasing (ZERO jagged edges on 4K Micro-OLED!).
    ///   - Pads vertex quad outward by 3px so analytical AA falloff never clips on raw polygon edges.
    ///   - Fully compatible with Unity CanvasGroup alpha fades, Button.targetGraphic, and Stereo Multiview.
    /// </summary>
    [RequireComponent(typeof(CanvasRenderer))]
    public class SpatialGlassRect : MaskableGraphic
    {
        public SpatialShapeKind shapeKind = SpatialShapeKind.CapsulePill;
        public float cornerRadiusPx = 28f;
        public float borderWidthPx = 1.4f;
        public float rimAlpha = 0.22f;
        public float topSheen = 0.08f;

        private const float QuadPadPx = 3.0f;

        protected override void Awake()
        {
            base.Awake();
            material = SpatialUISkin.SharedGlassMaterial;
        }

        public void Configure(SpatialShapeKind kind, Color tint, float radiusPx, float borderPx, float rim, float sheen)
        {
            shapeKind = kind;
            cornerRadiusPx = radiusPx;
            borderWidthPx = borderPx;
            rimAlpha = rim;
            topSheen = sheen;
            color = tint;
            material = SpatialUISkin.SharedGlassMaterial;
            SetVerticesDirty();
        }

        protected override void OnRectTransformDimensionsChange()
        {
            base.OnRectTransformDimensionsChange();
            SetVerticesDirty();
        }

        protected override void OnPopulateMesh(VertexHelper vh)
        {
            vh.Clear();

            Rect r = GetPixelAdjustedRect();
            float w = Mathf.Max(r.width, 1f);
            float h = Mathf.Max(r.height, 1f);

            float radius = shapeKind switch
            {
                SpatialShapeKind.CapsulePill => h * 0.5f,
                SpatialShapeKind.Circle => Mathf.Min(w, h) * 0.5f,
                _ => Mathf.Min(cornerRadiusPx, Mathf.Min(w, h) * 0.5f)
            };

            // Expand quad outward by QuadPadPx so analytical fwidth() AA never clips against the mesh edge
            float x0 = r.xMin - QuadPadPx;
            float y0 = r.yMin - QuadPadPx;
            float x1 = r.xMax + QuadPadPx;
            float y1 = r.yMax + QuadPadPx;

            Color32 col32 = color;
            Vector4 sizeUv1 = new Vector4(w, h, 0f, 0f);
            Vector4 shapeUv2 = new Vector4(radius, borderWidthPx, 0f, 0f);
            Vector4 rimUv3 = new Vector4(rimAlpha, topSheen, 0f, 0f);

            UIVertex v0 = new UIVertex { position = new Vector3(x0, y0, 0f), color = col32, uv0 = new Vector4(0f, 0f, 0f, 0f), uv1 = sizeUv1, uv2 = shapeUv2, uv3 = rimUv3 };
            UIVertex v1 = new UIVertex { position = new Vector3(x0, y1, 0f), color = col32, uv0 = new Vector4(0f, 1f, 0f, 0f), uv1 = sizeUv1, uv2 = shapeUv2, uv3 = rimUv3 };
            UIVertex v2 = new UIVertex { position = new Vector3(x1, y1, 0f), color = col32, uv0 = new Vector4(1f, 1f, 0f, 0f), uv1 = sizeUv1, uv2 = shapeUv2, uv3 = rimUv3 };
            UIVertex v3 = new UIVertex { position = new Vector3(x1, y0, 0f), color = col32, uv0 = new Vector4(1f, 0f, 0f, 0f), uv1 = sizeUv1, uv2 = shapeUv2, uv3 = rimUv3 };

            vh.AddVert(v0);
            vh.AddVert(v1);
            vh.AddVert(v2);
            vh.AddVert(v3);
            vh.AddTriangle(0, 1, 2);
            vh.AddTriangle(2, 3, 0);
        }
    }

    /// <summary>
    /// High-DPI Analytical SDF Spatial Glass UI Skin inspired by PICO OS 6 SpatialUI & Apple VisionOS:
    ///   - Exact semicircle-capped capsules, crisp rounded glass cards, perfect circles
    ///   - Analytical screen-space fwidth() anti-aliasing with zero jaggies
    ///   - Refined dark frosted obsidian glass palette with subtle luminous top-lit specular rims
    /// </summary>
    public static class SpatialUISkin
    {
        // Modern Apple visionOS / PICO OS 6 Luminous Liquid Frosted Glass Palette
        // (Airy translucent platinum mist glass + pure white active pills with dark ink text — zero dated dark-navy/neon!)
        public static readonly Color GlassDockSurface    = new Color(0.38f, 0.41f, 0.47f, 0.56f);
        public static readonly Color GlassDrawerSurface  = new Color(0.32f, 0.35f, 0.41f, 0.66f);
        public static readonly Color GlassSidebarSurface = new Color(0.20f, 0.22f, 0.27f, 0.44f);
        public static readonly Color GlassChipSurface    = new Color(0.36f, 0.39f, 0.45f, 0.54f);

        public static readonly Color PillIdle            = new Color(1.00f, 1.00f, 1.00f, 0.14f);
        public static readonly Color PillHover           = new Color(1.00f, 1.00f, 1.00f, 0.28f);
        public static readonly Color GhostIdle           = new Color(1.00f, 1.00f, 1.00f, 0.05f);
        public static readonly Color GhostHover          = new Color(1.00f, 1.00f, 1.00f, 0.22f);

        public static readonly Color ToggleOn            = new Color(0.98f, 0.99f, 1.00f, 0.92f);
        public static readonly Color ToggleOnHover       = new Color(1.00f, 1.00f, 1.00f, 1.00f);
        public static readonly Color ToggleOnText        = new Color(0.08f, 0.10f, 0.14f, 1.00f);

        public static readonly Color PrimaryCta          = new Color(1.00f, 1.00f, 1.00f, 0.95f);
        public static readonly Color PrimaryCtaHover     = new Color(1.00f, 1.00f, 1.00f, 1.00f);
        public static readonly Color PrimaryCtaText      = new Color(0.08f, 0.10f, 0.14f, 1.00f);

        public static readonly Color DestructiveIdle     = new Color(1.00f, 0.36f, 0.38f, 0.28f);
        public static readonly Color DestructiveHover    = new Color(1.00f, 0.40f, 0.42f, 0.48f);

        public static readonly Color TrackBg             = new Color(1.00f, 1.00f, 1.00f, 0.26f);
        public static readonly Color TrackFill           = new Color(1.00f, 1.00f, 1.00f, 0.96f);

        public static readonly Color TextPrimary         = new Color(1.00f, 1.00f, 1.00f, 0.98f);
        public static readonly Color TextSecondary       = new Color(0.88f, 0.91f, 0.96f, 0.86f);
        public static readonly Color TextAccent          = new Color(1.00f, 1.00f, 1.00f, 1.00f);

        public static readonly Color BadgeFolderBg       = new Color(1.00f, 0.78f, 0.32f, 0.28f);
        public static readonly Color BadgeVideoBg        = new Color(0.36f, 0.76f, 1.00f, 0.28f);
        public static readonly Color BadgeDriveBg        = new Color(0.68f, 0.82f, 1.00f, 0.26f);
        public static readonly Color BadgeTestBg         = new Color(0.34f, 0.88f, 0.66f, 0.28f);

        private static Material _sharedGlassMat;
        public static Material SharedGlassMaterial
        {
            get
            {
                if (_sharedGlassMat == null)
                {
                    Shader s = Resources.Load<Shader>("Shaders/SpatialGlassUI");
                    if (s == null) s = Shader.Find("PicoFoveatedSR/SpatialGlassUI");
                    if (s != null)
                    {
                        _sharedGlassMat = new Material(s) { name = "SpatialGlassUI_SharedMat" };
                    }
                    else
                    {
                        Debug.LogWarning("[SpatialUISkin] Shader SpatialGlassUI not found in Resources/Shaders or Shader.Find!");
                    }
                }
                return _sharedGlassMat;
            }
        }

        public static void EnsureCanvasShaderChannels(Canvas canvas)
        {
            if (canvas == null) return;
            canvas.additionalShaderChannels |=
                AdditionalCanvasShaderChannels.TexCoord1 |
                AdditionalCanvasShaderChannels.TexCoord2 |
                AdditionalCanvasShaderChannels.TexCoord3;
        }

        public static SpatialGlassRect AddGlassCard(GameObject obj, Color tint, float radiusPx = 34f, float borderPx = 1.6f, float rimAlpha = 0.44f)
        {
            var g = ReplaceWithGlassRect(obj);
            g.Configure(SpatialShapeKind.RoundedCard, tint, radiusPx, borderPx, rimAlpha, 0.26f);
            return g;
        }

        public static SpatialGlassRect AddPill(GameObject obj, Color tint, bool bordered = true)
        {
            var g = ReplaceWithGlassRect(obj);
            g.Configure(
                SpatialShapeKind.CapsulePill,
                tint,
                radiusPx: 999f, // Auto-clamped to height * 0.5 -> EXACT semicircle ends!
                borderPx: bordered ? 1.35f : 0f,
                rim: bordered ? 0.32f : 0f,
                sheen: bordered ? 0.18f : 0f);
            return g;
        }

        public static SpatialGlassRect AddCircle(GameObject obj, Color tint, bool bordered = false)
        {
            var g = ReplaceWithGlassRect(obj);
            g.Configure(
                SpatialShapeKind.Circle,
                tint,
                radiusPx: 999f,
                borderPx: bordered ? 1.4f : 0f,
                rim: bordered ? 0.38f : 0f,
                sheen: 0.20f);
            return g;
        }

        /// <summary>
        /// Safely upgrades an existing Image-bearing GameObject (e.g. pre-serialized scene panel/button)
        /// to a zero-aliasing SpatialGlassRect, updating any sibling Button.targetGraphic automatically.
        /// </summary>
        public static SpatialGlassRect ReplaceWithGlassRect(GameObject obj)
        {
            var existingGlass = obj.GetComponent<SpatialGlassRect>();
            if (existingGlass != null)
                return existingGlass;

            var oldImg = obj.GetComponent<Image>();
            bool raycast = oldImg != null ? oldImg.raycastTarget : true;
            if (oldImg != null)
            {
                Object.DestroyImmediate(oldImg);
            }

            var g = obj.AddComponent<SpatialGlassRect>();
            g.raycastTarget = raycast;

            var btn = obj.GetComponent<Button>();
            if (btn != null)
                btn.targetGraphic = g;

            return g;
        }

        // Legacy overloads preserved for callers passing Image (auto-upgrades in place)
        public static void ApplyGlassCard(Image img, Color tint)
        {
            if (img == null) return;
            AddGlassCard(img.gameObject, tint);
        }

        public static void ApplyPill(Image img, Color tint, bool bordered = true)
        {
            if (img == null) return;
            AddPill(img.gameObject, tint, bordered);
        }

        public static void ApplyCircle(Image img, Color tint)
        {
            if (img == null) return;
            AddCircle(img.gameObject, tint);
        }
    }
}
