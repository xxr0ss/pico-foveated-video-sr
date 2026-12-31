using System;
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
    /// Minimalist Light-First Spatial Glass UI Skin (Alabaster Porcelain Glass default,
    /// with optional Obsidian Glass dark theme toggle persisted in PlayerPrefs).
    /// </summary>
    public static class SpatialUISkin
    {
        private const string PrefKeyDarkTheme = "PicoFoveatedSR.UI.DarkTheme";
        private static readonly int PropRimColor = Shader.PropertyToID("_RimColor");
        private static readonly int PropSheenColor = Shader.PropertyToID("_SheenColor");

        private static bool _themeLoaded;
        private static bool _isDarkTheme;
        private static Material _sharedGlassMat;

        public static event Action OnThemeChanged;

        public static bool IsDarkTheme
        {
            get
            {
                if (!_themeLoaded)
                {
                    _isDarkTheme = PlayerPrefs.GetInt(PrefKeyDarkTheme, 0) != 0;
                    _themeLoaded = true;
                }
                return _isDarkTheme;
            }
        }

        public static void SetDarkTheme(bool dark)
        {
            bool prev = IsDarkTheme;
            _isDarkTheme = dark;
            _themeLoaded = true;
            PlayerPrefs.SetInt(PrefKeyDarkTheme, dark ? 1 : 0);
            PlayerPrefs.Save();
            ApplyThemeToMaterial();
            if (prev != dark)
                OnThemeChanged?.Invoke();
        }

        public static void ToggleTheme() => SetDarkTheme(!IsDarkTheme);

        // --- Window / Panel Surfaces ---
        public static Color GlassWindowSurface  => IsDarkTheme ? new Color(0.11f, 0.13f, 0.17f, 0.88f) : new Color(0.945f, 0.957f, 0.976f, 0.95f);
        public static Color GlassDrawerSurface  => IsDarkTheme ? new Color(0.12f, 0.14f, 0.18f, 0.88f) : new Color(0.945f, 0.957f, 0.976f, 0.95f);
        public static Color GlassDockSurface    => IsDarkTheme ? new Color(0.13f, 0.15f, 0.20f, 0.84f) : new Color(0.955f, 0.965f, 0.982f, 0.94f);
        public static Color GlassSidebarSurface => IsDarkTheme ? new Color(0.08f, 0.10f, 0.14f, 0.72f) : new Color(0.895f, 0.914f, 0.942f, 0.96f);
        public static Color GlassChipSurface    => IsDarkTheme ? new Color(0.13f, 0.15f, 0.20f, 0.82f) : new Color(0.960f, 0.970f, 0.986f, 0.93f);
        public static Color MiniBarSurface      => IsDarkTheme ? new Color(1.00f, 1.00f, 1.00f, 0.06f) : new Color(1.000f, 1.000f, 1.000f, 0.80f);
        public static Color SegmentedTrackBg    => IsDarkTheme ? new Color(1.00f, 1.00f, 1.00f, 0.08f) : new Color(0.080f, 0.130f, 0.220f, 0.07f);

        // --- Item Cards (List & Grid) ---
        public static Color CardIdle            => IsDarkTheme ? new Color(1.00f, 1.00f, 1.00f, 0.07f) : new Color(1.000f, 1.000f, 1.000f, 0.94f);
        public static Color CardHover           => IsDarkTheme ? new Color(1.00f, 1.00f, 1.00f, 0.18f) : new Color(0.905f, 0.950f, 1.000f, 0.99f);
        public static Color CardSelected        => IsDarkTheme ? new Color(0.28f, 0.62f, 1.00f, 0.22f) : new Color(0.875f, 0.935f, 1.000f, 0.98f);
        public static Color CardOffline         => IsDarkTheme ? new Color(0.45f, 0.48f, 0.54f, 0.12f) : new Color(0.925f, 0.937f, 0.957f, 0.72f);

        // --- Buttons & Pills ---
        public static Color PillIdle            => IsDarkTheme ? new Color(1.00f, 1.00f, 1.00f, 0.12f) : new Color(1.000f, 1.000f, 1.000f, 0.86f);
        public static Color PillHover           => IsDarkTheme ? new Color(1.00f, 1.00f, 1.00f, 0.24f) : new Color(0.890f, 0.945f, 1.000f, 0.98f);
        public static Color GhostIdle           => IsDarkTheme ? new Color(1.00f, 1.00f, 1.00f, 0.04f) : new Color(0.080f, 0.120f, 0.200f, 0.045f);
        public static Color GhostHover          => IsDarkTheme ? new Color(1.00f, 1.00f, 1.00f, 0.14f) : new Color(0.080f, 0.120f, 0.200f, 0.105f);

        public static Color ToggleOn            => IsDarkTheme ? new Color(0.22f, 0.62f, 1.00f, 0.95f) : new Color(0.080f, 0.460f, 0.960f, 0.96f);
        public static Color ToggleOnHover       => IsDarkTheme ? new Color(0.32f, 0.69f, 1.00f, 1.00f) : new Color(0.050f, 0.400f, 0.900f, 1.00f);
        public static Color ToggleOnText        => new Color(1.00f, 1.00f, 1.00f, 1.00f);

        public static Color PrimaryCta          => IsDarkTheme ? new Color(0.96f, 0.98f, 1.00f, 0.96f) : new Color(0.095f, 0.125f, 0.185f, 0.95f);
        public static Color PrimaryCtaHover     => IsDarkTheme ? new Color(0.45f, 0.78f, 1.00f, 1.00f) : new Color(0.080f, 0.460f, 0.960f, 0.98f);
        public static Color PrimaryCtaText      => IsDarkTheme ? new Color(0.08f, 0.10f, 0.14f, 1.00f) : new Color(1.000f, 1.000f, 1.000f, 1.00f);

        public static Color DestructiveIdle     => IsDarkTheme ? new Color(1.00f, 0.34f, 0.38f, 0.22f) : new Color(0.920f, 0.240f, 0.290f, 0.12f);
        public static Color DestructiveHover    => IsDarkTheme ? new Color(1.00f, 0.38f, 0.42f, 0.38f) : new Color(0.920f, 0.240f, 0.290f, 0.22f);
        public static Color DestructiveText     => IsDarkTheme ? new Color(1.00f, 0.78f, 0.80f, 1.00f) : new Color(0.800f, 0.160f, 0.220f, 1.00f);

        // --- Dividers, Tracks & Scrollbars ---
        public static Color DividerColor        => IsDarkTheme ? new Color(1.00f, 1.00f, 1.00f, 0.12f) : new Color(0.100f, 0.160f, 0.280f, 0.10f);
        public static Color TrackBg             => IsDarkTheme ? new Color(1.00f, 1.00f, 1.00f, 0.20f) : new Color(0.100f, 0.140f, 0.220f, 0.14f);
        public static Color TrackFill           => IsDarkTheme ? new Color(0.32f, 0.70f, 1.00f, 0.96f) : new Color(0.080f, 0.460f, 0.960f, 0.96f);
        public static Color ScrollbarTrack      => IsDarkTheme ? new Color(1.00f, 1.00f, 1.00f, 0.10f) : new Color(0.100f, 0.150f, 0.250f, 0.08f);
        public static Color ScrollbarThumb      => IsDarkTheme ? new Color(1.00f, 1.00f, 1.00f, 0.48f) : new Color(0.180f, 0.240f, 0.360f, 0.34f);
        public static Color ScrollbarThumbDrag  => IsDarkTheme ? new Color(0.38f, 0.74f, 1.00f, 0.95f) : new Color(0.080f, 0.460f, 0.960f, 0.82f);

        // --- Typography ---
        public static Color TextPrimary         => IsDarkTheme ? new Color(0.95f, 0.97f, 1.00f, 0.98f) : new Color(0.090f, 0.110f, 0.160f, 1.00f);
        public static Color TextSecondary       => IsDarkTheme ? new Color(0.72f, 0.77f, 0.85f, 0.90f) : new Color(0.380f, 0.440f, 0.540f, 1.00f);
        public static Color TextAccent          => IsDarkTheme ? new Color(0.42f, 0.78f, 1.00f, 1.00f) : new Color(0.060f, 0.440f, 0.920f, 1.00f);

        // --- Soft Pastel Badge Pairs ---
        public static Color BadgeFolderBg       => IsDarkTheme ? new Color(1.00f, 0.76f, 0.28f, 0.24f) : new Color(0.960f, 0.720f, 0.180f, 0.18f);
        public static Color BadgeFolderText     => IsDarkTheme ? new Color(1.00f, 0.84f, 0.44f, 1.00f) : new Color(0.660f, 0.410f, 0.040f, 1.00f);

        public static Color BadgeVideoBg        => IsDarkTheme ? new Color(0.28f, 0.68f, 1.00f, 0.24f) : new Color(0.080f, 0.480f, 0.960f, 0.13f);
        public static Color BadgeVideoText      => IsDarkTheme ? new Color(0.56f, 0.82f, 1.00f, 1.00f) : new Color(0.050f, 0.380f, 0.840f, 1.00f);

        public static Color BadgeDriveBg        => IsDarkTheme ? new Color(0.62f, 0.74f, 0.94f, 0.22f) : new Color(0.300f, 0.380f, 0.560f, 0.13f);
        public static Color BadgeDriveText      => IsDarkTheme ? new Color(0.80f, 0.88f, 1.00f, 1.00f) : new Color(0.220f, 0.280f, 0.440f, 1.00f);

        public static Color BadgeTestBg         => IsDarkTheme ? new Color(0.24f, 0.84f, 0.60f, 0.22f) : new Color(0.060f, 0.700f, 0.460f, 0.14f);
        public static Color BadgeTestText       => IsDarkTheme ? new Color(0.46f, 0.94f, 0.74f, 1.00f) : new Color(0.040f, 0.480f, 0.310f, 1.00f);

        public static Color BadgeFavGoldBg      => IsDarkTheme ? new Color(1.00f, 0.74f, 0.18f, 0.28f) : new Color(0.960f, 0.680f, 0.100f, 0.20f);
        public static Color BadgeFavGoldText    => IsDarkTheme ? new Color(1.00f, 0.82f, 0.32f, 1.00f) : new Color(0.760f, 0.460f, 0.020f, 1.00f);

        public static Color BadgeOfflineBg      => IsDarkTheme ? new Color(0.55f, 0.58f, 0.65f, 0.22f) : new Color(0.480f, 0.520f, 0.600f, 0.14f);
        public static Color BadgeOfflineText    => IsDarkTheme ? new Color(0.72f, 0.76f, 0.82f, 1.00f) : new Color(0.420f, 0.460f, 0.540f, 1.00f);

        public static Color BadgeNeutralBg      => IsDarkTheme ? new Color(1.00f, 1.00f, 1.00f, 0.14f) : new Color(0.100f, 0.140f, 0.220f, 0.08f);
        public static Color BadgeNeutralText    => IsDarkTheme ? new Color(0.86f, 0.90f, 0.96f, 1.00f) : new Color(0.320f, 0.380f, 0.480f, 1.00f);

        // --- Pointer Laser & Cursor ---
        public static Color LaserStart          => IsDarkTheme ? new Color(0.45f, 0.82f, 1.00f, 0.78f) : new Color(0.140f, 0.520f, 0.960f, 0.76f);
        public static Color LaserEnd            => IsDarkTheme ? new Color(0.88f, 0.97f, 1.00f, 0.96f) : new Color(0.060f, 0.440f, 0.940f, 0.96f);
        public static Color CursorDot           => IsDarkTheme ? new Color(0.92f, 0.98f, 1.00f, 0.98f) : new Color(0.060f, 0.440f, 0.940f, 0.98f);

        // --- Rich-Text Hex Helpers ---
        public static string HexAccent => IsDarkTheme ? "#66D9FF" : "#0A60D8";
        public static string HexGood   => IsDarkTheme ? "#58F29C" : "#0D8050";
        public static string HexWarn   => IsDarkTheme ? "#FFC95C" : "#B56A00";
        public static string HexError  => IsDarkTheme ? "#FF7070" : "#CF2A2A";
        public static string HexMuted  => IsDarkTheme ? "#B4C0D0" : "#5A667A";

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
                        ApplyThemeToMaterial();
                    }
                    else
                    {
                        Debug.LogWarning("[SpatialUISkin] Shader SpatialGlassUI not found in Resources/Shaders or Shader.Find!");
                    }
                }
                return _sharedGlassMat;
            }
        }

        private static void ApplyThemeToMaterial()
        {
            if (_sharedGlassMat == null) return;
            if (IsDarkTheme)
            {
                _sharedGlassMat.SetColor(PropRimColor, new Color(1.00f, 1.00f, 1.00f, 0.90f));
                _sharedGlassMat.SetColor(PropSheenColor, new Color(1.00f, 1.00f, 1.00f, 0.72f));
            }
            else
            {
                _sharedGlassMat.SetColor(PropRimColor, new Color(0.08f, 0.14f, 0.24f, 0.50f));
                _sharedGlassMat.SetColor(PropSheenColor, new Color(1.00f, 1.00f, 1.00f, 0.48f));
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

        public static SpatialGlassRect AddGlassCard(GameObject obj, Color tint, float radiusPx = 34f, float borderPx = 1.4f, float rimAlpha = 0.34f, float topSheen = 0.18f)
        {
            var g = ReplaceWithGlassRect(obj);
            g.Configure(SpatialShapeKind.RoundedCard, tint, radiusPx, borderPx, rimAlpha, topSheen);
            return g;
        }

        public static SpatialGlassRect AddPill(GameObject obj, Color tint, bool bordered = true)
        {
            var g = ReplaceWithGlassRect(obj);
            g.Configure(
                SpatialShapeKind.CapsulePill,
                tint,
                radiusPx: 999f, // Auto-clamped to height * 0.5 -> EXACT semicircle ends!
                borderPx: bordered ? 1.25f : 0f,
                rim: bordered ? 0.30f : 0f,
                sheen: bordered ? 0.14f : 0f);
            return g;
        }

        public static SpatialGlassRect AddCircle(GameObject obj, Color tint, bool bordered = false)
        {
            var g = ReplaceWithGlassRect(obj);
            g.Configure(
                SpatialShapeKind.Circle,
                tint,
                radiusPx: 999f,
                borderPx: bordered ? 1.3f : 0f,
                rim: bordered ? 0.34f : 0f,
                sheen: bordered ? 0.16f : 0f);
            return g;
        }

        public static SpatialGlassRect ReplaceWithGlassRect(GameObject obj)
        {
            var existingGlass = obj.GetComponent<SpatialGlassRect>();
            if (existingGlass != null)
                return existingGlass;

            var oldImg = obj.GetComponent<Image>();
            bool raycast = oldImg != null ? oldImg.raycastTarget : true;
            if (oldImg != null)
                UnityEngine.Object.DestroyImmediate(oldImg);

            var g = obj.AddComponent<SpatialGlassRect>();
            g.raycastTarget = raycast;

            var btn = obj.GetComponent<Button>();
            if (btn != null)
                btn.targetGraphic = g;

            return g;
        }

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
