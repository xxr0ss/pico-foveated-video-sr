using System.Collections.Generic;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.InputSystem;
using UnityEngine.UI;

namespace PicoFoveatedSR
{
    /// <summary>
    /// PICO OS 6 / Astra-Player inspired Spatial Glass Floating HUD for PICO Space Pro:
    ///   - Translucent frosted glass rounded pill dock + slim top telemetry chip
    ///   - Collapsible Floating Glass Settings Drawer for 1-click selection of all 7 SR models,
    ///     AI patch resolution (128/192/256), 3D layout, gaze ring & stereo depth
    ///   - Full Hide/Show support:
    ///       * Explicit [隐藏] pill button on dock
    ///       * Omnidirectional Right-Trigger tap on empty video space (just like Astra Player!)
    ///       * Auto-hide after 8s of idle playback (pauses timer while hovering or paused)
    ///       * Smooth CanvasGroup fade + subtle scale transition
    /// </summary>
    public class FoveatedHUDController : MonoBehaviour
    {
        public enum ButtonStyleKind
        {
            Pill,
            Ghost,
            PrimaryCta,
            Toggle,
            Destructive
        }

        private class InteractiveButtonEntry
        {
            public Button Button;
            public Graphic Bg;
            public Text Label;
            public ButtonStyleKind Kind;
            public System.Func<bool> IsActiveFunc;
        }

        [Header("References")]
        public FoveatedVideoSRPipeline pipeline;
        public EyeGazeProvider gazeProvider;
        public VideoFileBrowserUI fileBrowser;
        public Canvas hudCanvas;
        public Text statusText;
        public Text timeText;
        public RectTransform progressTrackRect;
        public Image progressFillImage;
        public RectTransform progressKnobRect;
        public Button[] quickButtons;
        public Text playPauseButtonLabel;
        public Text ringDepthButtonLabel;
        public Text neuralSizeButtonLabel;

        [Header("Spatial Placement & Auto-Hide")]
        public float distance = 2.05f;
        public float pitchDownDeg = 14f;
        public float lazyFollowAngleDeg = 28f;
        public float followYawSpeed = 4.5f;
        public float autoHideSeconds = 12.0f;

        public bool IsHudVisible { get; private set; } = true;
        public bool IsDrawerOpen { get; private set; } = false;

        private CanvasGroup _rootGroup;
        private CanvasGroup _drawerGroup;
        private RectTransform _rootRect;
        private RectTransform _dockRect;
        private RectTransform _drawerRect;
        private RectTransform _statusChipRect;

        private Text _chipTitleText;
        private Text _chipMetaText;
        private Text _layoutPillLabel;
        private Text _srDrawerBtnLabel;
        private Text _drawerDepthReadout;
        private Graphic _progressFillGraphic;
        private Graphic _knobGraphic;
        private Graphic _trackBgGraphic;

        private readonly List<InteractiveButtonEntry> _buttons = new List<InteractiveButtonEntry>();
        private int _hoveredIdx = -1;

        private bool _placedOnce;
        private float _hudAlpha = 1f;
        private float _drawerAlpha = 0f;
        private float _lastInteractionTime;
        private float _nextTextUpdate;
        private float _nextLaserLogTime;

        private LineRenderer _hudLaser;
        private GameObject _hitCursorDot;
        private bool _prevTriggerDown;
        private bool _prevLeftGripDown;
        private bool _isScrubbing;
        private bool _triggerStartedOnHud;

        private void Awake()
        {
            if (hudCanvas == null)
                hudCanvas = GetComponent<Canvas>();
            if (pipeline == null)
                pipeline = FindFirstObjectByType<FoveatedVideoSRPipeline>();
            if (gazeProvider == null)
                gazeProvider = FindFirstObjectByType<EyeGazeProvider>();
            if (fileBrowser == null)
                fileBrowser = FindFirstObjectByType<VideoFileBrowserUI>();

            SpatialUISkin.EnsureCanvasShaderChannels(hudCanvas);
            RebuildSpatialGlassHierarchy();
            CreateHudLaserAndCursor();

            _lastInteractionTime = Time.unscaledTime;
            SetHudVisible(true, immediate: true);
            SetDrawerOpen(false, immediate: true);
        }

        private void OnDestroy()
        {
            if (_hudLaser != null) Destroy(_hudLaser.gameObject);
            if (_hitCursorDot != null) Destroy(_hitCursorDot);
        }

        /// <summary>
        /// Replaces any legacy flat-box HUD children at runtime with the crisp PICO OS 6 Spatial Glass
        /// layout (frosted pill telemetry chip + compact floating dock + 7-model settings popover drawer).
        /// </summary>
        private void RebuildSpatialGlassHierarchy()
        {
            // Clear old flat children safely
            for (int i = transform.childCount - 1; i >= 0; i--)
            {
                var child = transform.GetChild(i).gameObject;
                if (child.name == "HudLaserPointer" || child.name == "HudLaserCursorDot")
                    continue;
                Destroy(child);
            }
            _buttons.Clear();

            bool isPcRtx = RtxNativeSRRunner.IsPcRtxSupportedPlatform();

            _rootRect = GetComponent<RectTransform>();
            if (_rootRect == null) _rootRect = gameObject.AddComponent<RectTransform>();
            _rootRect.sizeDelta = new Vector2(1140f, isPcRtx ? 700f : 760f);
            _rootRect.localScale = Vector3.one * 0.00108f;

            _rootGroup = GetComponent<CanvasGroup>();
            if (_rootGroup == null) _rootGroup = gameObject.AddComponent<CanvasGroup>();

            Font font = UIFontHelper.GetCjkFont(26);

            // =================================================================
            // 1. FLOATING GLASS SETTINGS DRAWER (Top area, opens above dock)
            // =================================================================
            var drawerObj = new GameObject("SpatialSettingsDrawer");
            drawerObj.transform.SetParent(transform, false);
            _drawerRect = drawerObj.AddComponent<RectTransform>();
            _drawerRect.anchorMin = new Vector2(0.5f, 0f);
            _drawerRect.anchorMax = new Vector2(0.5f, 0f);
            _drawerRect.pivot = new Vector2(0.5f, 0f);
            _drawerRect.anchoredPosition = new Vector2(0f, 256f);
            _drawerRect.sizeDelta = new Vector2(1080f, isPcRtx ? 408f : 470f);

            SpatialUISkin.AddGlassCard(drawerObj, SpatialUISkin.GlassDrawerSurface, radiusPx: 32f, borderPx: 1.6f, rimAlpha: 0.28f);
            _drawerGroup = drawerObj.AddComponent<CanvasGroup>();

            var drawerHeader = CreateText("DrawerTitle", drawerObj.transform, font, 23, TextAnchor.MiddleLeft,
                isPcRtx
                    ? "<b>PCVR RTX 5070 Ti 一步扩散 + FP16 超分</b>   <color=#94A8C0>零拷贝 D3D11↔CUDA · 异步双缓冲 90Hz 锁头 · 支持眼动追踪</color>"
                    : "<b>Hexagon HTP v81 Turbo NPU</b>   <color=#94A8C0>校准 W8A8 (VTCM 满速) + ARM64 NEON 零拷贝 + 90Hz 硬件注视点</color>",
                SpatialUISkin.TextPrimary);
            var dhRt = drawerHeader.GetComponent<RectTransform>();
            dhRt.anchorMin = new Vector2(0f, 1f); dhRt.anchorMax = new Vector2(1f, 1f);
            dhRt.pivot = new Vector2(0.5f, 1f);
            dhRt.anchoredPosition = new Vector2(0f, -14f);
            dhRt.sizeDelta = new Vector2(-56f, 34f);

            // Close drawer pill on top-right
            AddPillButton("DrawerClose", drawerObj.transform, font, "收起 ×",
                new Vector2(944f, -14f), new Vector2(108f, 36f), 20, ButtonStyleKind.Pill,
                () => SetDrawerOpen(false));

            float row1Y = -60f;
            float row2Y = -126f;
            if (isPcRtx)
            {
                // PCVR Row 1 (STAR): 1-Step Diffusion PiSA-SR (CVPR 2025 + TAESD) + 2.6ms 4x-ClearRealityV1 FP16!
                AddModelChip(drawerObj.transform, font, "PiSA-SR 384 (一步扩散 推荐)", 37, new Vector2(28f, row1Y), new Vector2(286f, 56f));
                AddModelChip(drawerObj.transform, font, "PiSA-SR 512 (一步扩散 极致)", 38, new Vector2(324f, row1Y), new Vector2(276f, 56f));
                AddModelChip(drawerObj.transform, font, "ClearRealityV1 (2.6ms 满帧)", 36, new Vector2(610f, row1Y), new Vector2(252f, 56f));
                AddModelChip(drawerObj.transform, font, "SPAN FP16 (2.6ms)", 5, new Vector2(872f, row1Y), new Vector2(180f, 56f));

                // PCVR Row 2: Other RTX FP16 models & Baselines for A/B comparison
                AddModelChip(drawerObj.transform, font, "OFF (Raw)", 0, new Vector2(28f, row2Y), new Vector2(148f, 52f));
                AddModelChip(drawerObj.transform, font, "UltraSharpV2", 7, new Vector2(186f, row2Y), new Vector2(194f, 52f));
                AddModelChip(drawerObj.transform, font, "RealESRGAN_x4+", 8, new Vector2(390f, row2Y), new Vector2(214f, 52f));
                AddModelChip(drawerObj.transform, font, "realesr-x4v3", 6, new Vector2(614f, row2Y), new Vector2(196f, 52f));
                AddModelChip(drawerObj.transform, font, "ArtCNN-DS+N 4x", 4, new Vector2(820f, row2Y), new Vector2(232f, 52f));
            }
            else
            {
                // Standalone Android Row 1 (STAR): ClearRealityV1 Split-Concat PURE W8A8 (467KB INT8xINT8 + Zero-Halo MeanLock!)
                CreateAnchoredLabel(drawerObj.transform, font, "ClearReal", new Vector2(28f, row1Y), new Vector2(96f, 58f), 18, SpatialUISkin.TextAccent);
                AddModelChip(drawerObj.transform, font, "ClearReal W8A8 (192)", 31, new Vector2(128f, row1Y), new Vector2(228f, 58f));
                AddModelChip(drawerObj.transform, font, "ClearReal W8A8 (160)", 32, new Vector2(364f, row1Y), new Vector2(228f, 58f));
                AddModelChip(drawerObj.transform, font, "ClearReal W8A8 (144)", 33, new Vector2(600f, row1Y), new Vector2(224f, 58f));
                AddModelChip(drawerObj.transform, font, "ClearReal FP16 (160)", 34, new Vector2(832f, row1Y), new Vector2(220f, 58f));

                // Standalone Android Row 2: ClearReality FP16 + 4xLSDIR-C3 + OFF
                CreateAnchoredLabel(drawerObj.transform, font, "高清 4x", new Vector2(28f, row2Y), new Vector2(96f, 50f), 18, SpatialUISkin.TextSecondary);
                AddModelChip(drawerObj.transform, font, "ClearReal FP16 (192)", 29, new Vector2(128f, row2Y), new Vector2(204f, 50f));
                AddModelChip(drawerObj.transform, font, "ClearReal FP16 (144)", 35, new Vector2(340f, row2Y), new Vector2(202f, 50f));
                AddModelChip(drawerObj.transform, font, "4xLSDIR-C3 (224)", 27, new Vector2(550f, row2Y), new Vector2(188f, 50f));
                AddModelChip(drawerObj.transform, font, "4xLSDIR-C3 (192)", 26, new Vector2(746f, row2Y), new Vector2(188f, 50f));
                AddModelChip(drawerObj.transform, font, "OFF (Raw)", 0, new Vector2(942f, row2Y), new Vector2(110f, 50f));

                // Standalone Android Row 3: Ultra-Fast 2x W8A8 & Reference
                float row2bY = -186f;
                CreateAnchoredLabel(drawerObj.transform, font, "极速 / 参考", new Vector2(28f, row2bY), new Vector2(104f, 48f), 18, SpatialUISkin.TextSecondary);
                AddModelChip(drawerObj.transform, font, "2xCompact W8A8 (320)", 30, new Vector2(136f, row2bY), new Vector2(202f, 48f));
                AddModelChip(drawerObj.transform, font, "2xCompact W8A8 (288)", 23, new Vector2(346f, row2bY), new Vector2(198f, 48f));
                AddModelChip(drawerObj.transform, font, "2xCompact W8A8 (256)", 22, new Vector2(552f, row2bY), new Vector2(196f, 48f));
                AddModelChip(drawerObj.transform, font, "SPAN FP16 (192)", 13, new Vector2(756f, row2bY), new Vector2(150f, 48f));
                AddModelChip(drawerObj.transform, font, "LSDIR (256)", 28, new Vector2(914f, row2bY), new Vector2(138f, 48f));
            }

            float extraY = isPcRtx ? 0f : -58f;

            // Divider line
            var divObj = new GameObject("DrawerDivider");
            divObj.transform.SetParent(drawerObj.transform, false);
            var divImg = divObj.AddComponent<Image>();
            divImg.color = new Color(1f, 1f, 1f, 0.10f);
            var divRt = divObj.GetComponent<RectTransform>();
            divRt.anchorMin = new Vector2(0f, 1f); divRt.anchorMax = new Vector2(1f, 1f);
            divRt.pivot = new Vector2(0.5f, 1f);
            divRt.anchoredPosition = new Vector2(0f, -196f + extraY);
            divRt.sizeDelta = new Vector2(-56f, 1.5f);

            // Row 3: PCVR RTX Patch Size OR Android NPU FOV Size + Anti-Shimmer Toggle + Gaze Ring + Stereo Depth
            float rowCY = -216f + extraY;
            if (isPcRtx)
            {
                CreateAnchoredLabel(drawerObj.transform, font, "RTX输入", new Vector2(28f, rowCY), new Vector2(96f, 48f), 19, SpatialUISkin.TextSecondary);
                AddPillButton("AISize_0", drawerObj.transform, font, "192→768", new Vector2(126f, rowCY), new Vector2(114f, 48f), 18, ButtonStyleKind.Toggle,
                    () => pipeline?.SetNeuralPatchSize(192), () => pipeline != null && pipeline.rtxPatchSize == 192);
                AddPillButton("AISize_1", drawerObj.transform, font, "256→1024", new Vector2(246f, rowCY), new Vector2(118f, 48f), 18, ButtonStyleKind.Toggle,
                    () => pipeline?.SetNeuralPatchSize(256), () => pipeline != null && pipeline.rtxPatchSize == 256);
                AddPillButton("AISize_2", drawerObj.transform, font, "320→1280", new Vector2(370f, rowCY), new Vector2(122f, 48f), 18, ButtonStyleKind.Toggle,
                    () => pipeline?.SetNeuralPatchSize(320), () => pipeline != null && pipeline.rtxPatchSize == 320);
            }
            else
            {
                CreateAnchoredLabel(drawerObj.transform, font, "超分视野", new Vector2(28f, rowCY), new Vector2(96f, 48f), 19, SpatialUISkin.TextSecondary);
                AddPillButton("NpuFov_16", drawerObj.transform, font, "16° 极致", new Vector2(126f, rowCY), new Vector2(114f, 48f), 18, ButtonStyleKind.Toggle,
                    () => pipeline?.SetNpuFov(16f), () => pipeline != null && pipeline.npuFovDeg <= 18.5f);
                AddPillButton("NpuFov_22", drawerObj.transform, font, "22° 均衡", new Vector2(246f, rowCY), new Vector2(118f, 48f), 18, ButtonStyleKind.Toggle,
                    () => pipeline?.SetNpuFov(22f), () => pipeline != null && pipeline.npuFovDeg > 18.5f && pipeline.npuFovDeg <= 25f);
                AddPillButton("NpuFov_28", drawerObj.transform, font, "28° 广角", new Vector2(370f, rowCY), new Vector2(122f, 48f), 18, ButtonStyleKind.Toggle,
                    () => pipeline?.SetNpuFov(28f), () => pipeline != null && pipeline.npuFovDeg > 25f);
            }

            // Anti-shimmering toggle (Texel-Snap + Temporal EMA)
            AddPillButton("AntiShimmer", drawerObj.transform, font, "防抽动", new Vector2(502f, rowCY), new Vector2(102f, 48f), 19, ButtonStyleKind.Toggle,
                () => pipeline?.ToggleAntiShimmer(), () => pipeline != null && pipeline.enableTexelSnap && pipeline.enableTemporalStabilize);

            // Gaze ring toggle
            AddPillButton("RingToggle", drawerObj.transform, font, "注视环", new Vector2(612f, rowCY), new Vector2(102f, 48f), 19, ButtonStyleKind.Toggle,
                () => pipeline?.ToggleFovealRing(), () => pipeline != null && pipeline.showFovealRing);

            // Stereo depth control: [-]  环距 1.5m  [+]
            CreateAnchoredLabel(drawerObj.transform, font, "环距", new Vector2(726f, rowCY), new Vector2(48f, 48f), 19, SpatialUISkin.TextSecondary);
            AddPillButton("DepthCloser", drawerObj.transform, font, "-", new Vector2(778f, rowCY), new Vector2(48f, 48f), 26, ButtonStyleKind.Pill,
                () => pipeline?.StepRingDepthCloser());
            _drawerDepthReadout = CreateAnchoredLabel(drawerObj.transform, font, "1.5m", new Vector2(832f, rowCY), new Vector2(76f, 48f), 20, SpatialUISkin.TextAccent, TextAnchor.MiddleCenter);
            AddPillButton("DepthFarther", drawerObj.transform, font, "+", new Vector2(914f, rowCY), new Vector2(48f, 48f), 26, ButtonStyleKind.Pill,
                () => pipeline?.StepRingDepthFarther());

            // Row 4: 3D Layout direct pills + GPU Perceptual Luma Clarity Boost (Android) + Frame-Sync
            float rowDY = -284f + extraY;
            if (isPcRtx)
            {
                CreateAnchoredLabel(drawerObj.transform, font, "投影布局", new Vector2(28f, rowDY), new Vector2(96f, 46f), 20, SpatialUISkin.TextSecondary);
                AddPillButton("Layout_2D360", drawerObj.transform, font, "360° 2D", new Vector2(128f, rowDY), new Vector2(122f, 46f), 19, ButtonStyleKind.Toggle,
                    () => pipeline?.SetVideoLayout(0), () => pipeline != null && pipeline.videoLayout == PanoramicVideoLayout.Mono360);
                AddPillButton("Layout_180SBS", drawerObj.transform, font, "VR180 左右3D", new Vector2(258f, rowDY), new Vector2(168f, 46f), 19, ButtonStyleKind.Toggle,
                    () => pipeline?.SetVideoLayout(1), () => pipeline != null && pipeline.videoLayout == PanoramicVideoLayout.Stereo180_SBS);
                AddPillButton("Layout_360OU", drawerObj.transform, font, "360° 上下3D", new Vector2(434f, rowDY), new Vector2(156f, 46f), 19, ButtonStyleKind.Toggle,
                    () => pipeline?.SetVideoLayout(2), () => pipeline != null && pipeline.videoLayout == PanoramicVideoLayout.Stereo360_OverUnder);

                AddPillButton("FrameSyncToggle", drawerObj.transform, font, "帧同步 (防撕裂)", new Vector2(820f, rowDY), new Vector2(232f, 46f), 19, ButtonStyleKind.Toggle,
                    () => pipeline?.ToggleFrameSync(), () => pipeline != null && pipeline.enableFrameSync);
            }
            else
            {
                CreateAnchoredLabel(drawerObj.transform, font, "投影", new Vector2(28f, rowDY), new Vector2(48f, 46f), 19, SpatialUISkin.TextSecondary);
                AddPillButton("Layout_2D360", drawerObj.transform, font, "360°2D", new Vector2(80f, rowDY), new Vector2(94f, 46f), 18, ButtonStyleKind.Toggle,
                    () => pipeline?.SetVideoLayout(0), () => pipeline != null && pipeline.videoLayout == PanoramicVideoLayout.Mono360);
                AddPillButton("Layout_180SBS", drawerObj.transform, font, "VR180", new Vector2(180f, rowDY), new Vector2(106f, 46f), 18, ButtonStyleKind.Toggle,
                    () => pipeline?.SetVideoLayout(1), () => pipeline != null && pipeline.videoLayout == PanoramicVideoLayout.Stereo180_SBS);
                AddPillButton("Layout_360OU", drawerObj.transform, font, "360°3D", new Vector2(292f, rowDY), new Vector2(94f, 46f), 18, ButtonStyleKind.Toggle,
                    () => pipeline?.SetVideoLayout(2), () => pipeline != null && pipeline.videoLayout == PanoramicVideoLayout.Stereo360_OverUnder);

                CreateAnchoredLabel(drawerObj.transform, font, "GPU锐化", new Vector2(404f, rowDY), new Vector2(82f, 46f), 18, SpatialUISkin.TextAccent);
                AddPillButton("Detail_Off", drawerObj.transform, font, "关", new Vector2(490f, rowDY), new Vector2(66f, 46f), 18, ButtonStyleKind.Toggle,
                    () => pipeline?.SetNpuDetailBoost(0.0f), () => pipeline != null && pipeline.npuMicroContrast < 0.12f);
                AddPillButton("Detail_Nat", drawerObj.transform, font, "自然", new Vector2(562f, rowDY), new Vector2(82f, 46f), 18, ButtonStyleKind.Toggle,
                    () => pipeline?.SetNpuDetailBoost(0.25f), () => pipeline != null && pipeline.npuMicroContrast >= 0.12f && pipeline.npuMicroContrast < 0.42f);
                AddPillButton("Detail_Crisp", drawerObj.transform, font, "锐利", new Vector2(650f, rowDY), new Vector2(82f, 46f), 18, ButtonStyleKind.Toggle,
                    () => pipeline?.SetNpuDetailBoost(0.60f), () => pipeline != null && pipeline.npuMicroContrast >= 0.42f && pipeline.npuMicroContrast < 0.78f);
                AddPillButton("Detail_Aggr", drawerObj.transform, font, "激进", new Vector2(738f, rowDY), new Vector2(82f, 46f), 18, ButtonStyleKind.Toggle,
                    () => pipeline?.SetNpuDetailBoost(0.95f), () => pipeline != null && pipeline.npuMicroContrast >= 0.78f);

                AddPillButton("FrameSyncToggle", drawerObj.transform, font, "帧同步 (无撕裂)", new Vector2(840f, rowDY), new Vector2(212f, 46f), 18, ButtonStyleKind.Toggle,
                    () => pipeline?.ToggleFrameSync(), () => pipeline != null && pipeline.enableFrameSync);
            }

            var shortcutNote = CreateAnchoredLabel(drawerObj.transform, font,
                isPcRtx
                    ? "RTX FP16 零拷贝实时超分 ｜ [右手A] 开关当前模型 ｜ [点空白处] 召唤/收起 ｜ [左扳机] A/B"
                    : "已解锁 1.45× Micro-OLED + 帧同步 ｜ [右手A] 开关当前模型/OFF ｜ [右摇杆] 视野/锐度 ｜ [左扳机] A/B",
                new Vector2(28f, -344f + extraY), new Vector2(1024f, 40f), 18, SpatialUISkin.TextSecondary, TextAnchor.MiddleLeft);

            // =================================================================
            // 2. SLIM TOP FLOATING TELEMETRY PILL (Sits gracefully above dock)
            // =================================================================
            var chipObj = new GameObject("SpatialTelemetryPill");
            chipObj.transform.SetParent(transform, false);
            _statusChipRect = chipObj.AddComponent<RectTransform>();
            _statusChipRect.anchorMin = new Vector2(0.5f, 0f);
            _statusChipRect.anchorMax = new Vector2(0.5f, 0f);
            _statusChipRect.pivot = new Vector2(0.5f, 0f);
            _statusChipRect.anchoredPosition = new Vector2(0f, 194f);
            _statusChipRect.sizeDelta = new Vector2(1040f, 48f);

            SpatialUISkin.AddPill(chipObj, SpatialUISkin.GlassChipSurface, bordered: true);

            _chipTitleText = CreateText("ChipTitle", chipObj.transform, font, 21, TextAnchor.MiddleLeft,
                "内置测试图", SpatialUISkin.TextPrimary);
            var ctRt = _chipTitleText.GetComponent<RectTransform>();
            ctRt.anchorMin = new Vector2(0f, 0f); ctRt.anchorMax = new Vector2(0.45f, 1f);
            ctRt.offsetMin = new Vector2(24f, 0f); ctRt.offsetMax = new Vector2(-8f, 0f);

            _chipMetaText = CreateText("ChipMeta", chipObj.transform, font, 20, TextAnchor.MiddleRight,
                "90 FPS · 4xNomosUni_SPAN · 眼动已连", SpatialUISkin.TextSecondary);
            var cmRt = _chipMetaText.GetComponent<RectTransform>();
            cmRt.anchorMin = new Vector2(0.42f, 0f); cmRt.anchorMax = new Vector2(1f, 1f);
            cmRt.offsetMin = new Vector2(8f, 0f); cmRt.offsetMax = new Vector2(-24f, 0f);

            statusText = _chipMetaText;

            // =================================================================
            // 3. MAIN COMPACT FLOATING GLASS TRANSPORT DOCK (PICO OS 6 Style!)
            // =================================================================
            var dockObj = new GameObject("SpatialControlDock");
            dockObj.transform.SetParent(transform, false);
            _dockRect = dockObj.AddComponent<RectTransform>();
            _dockRect.anchorMin = new Vector2(0.5f, 0f);
            _dockRect.anchorMax = new Vector2(0.5f, 0f);
            _dockRect.pivot = new Vector2(0.5f, 0f);
            _dockRect.anchoredPosition = new Vector2(0f, 12f);
            _dockRect.sizeDelta = new Vector2(1040f, 170f);

            SpatialUISkin.AddGlassCard(dockObj, SpatialUISkin.GlassDockSurface, radiusPx: 34f, borderPx: 1.6f, rimAlpha: 0.28f);

            // Row 1: Sleek Rounded Pill Progress Track + Time Readout
            var trackObj = new GameObject("DockProgressTrack");
            trackObj.transform.SetParent(dockObj.transform, false);
            progressTrackRect = trackObj.AddComponent<RectTransform>();
            progressTrackRect.anchorMin = new Vector2(0f, 1f);
            progressTrackRect.anchorMax = new Vector2(1f, 1f);
            progressTrackRect.pivot = new Vector2(0.5f, 1f);
            progressTrackRect.anchoredPosition = new Vector2(-110f, -34f);
            progressTrackRect.sizeDelta = new Vector2(-284f, 10f);

            _trackBgGraphic = SpatialUISkin.AddPill(trackObj, SpatialUISkin.TrackBg, bordered: false);

            var fillObj = new GameObject("DockProgressFill");
            fillObj.transform.SetParent(trackObj.transform, false);
            var fillRt = fillObj.AddComponent<RectTransform>();
            fillRt.anchorMin = Vector2.zero;
            fillRt.anchorMax = new Vector2(0f, 1f);
            fillRt.offsetMin = Vector2.zero;
            fillRt.offsetMax = Vector2.zero;
            _progressFillGraphic = SpatialUISkin.AddPill(fillObj, SpatialUISkin.TrackFill, bordered: false);
            progressFillImage = null;

            var knobObj = new GameObject("DockProgressKnob");
            knobObj.transform.SetParent(trackObj.transform, false);
            progressKnobRect = knobObj.AddComponent<RectTransform>();
            progressKnobRect.anchorMin = new Vector2(0f, 0.5f);
            progressKnobRect.anchorMax = new Vector2(0f, 0.5f);
            progressKnobRect.pivot = new Vector2(0.5f, 0.5f);
            progressKnobRect.sizeDelta = new Vector2(22f, 22f);
            progressKnobRect.anchoredPosition = Vector2.zero;
            _knobGraphic = SpatialUISkin.AddCircle(knobObj, Color.white, bordered: false);

            // Editor mouse drag support on track
            var et = trackObj.AddComponent<EventTrigger>();
            AddRuntimeTrigger(et, EventTriggerType.PointerDown, OnProgressBarPointerEvent);
            AddRuntimeTrigger(et, EventTriggerType.Drag, OnProgressBarPointerEvent);

            timeText = CreateText("DockTimeText", dockObj.transform, font, 21, TextAnchor.MiddleRight,
                "00:00 / 00:00", SpatialUISkin.TextSecondary);
            var timeRt = timeText.GetComponent<RectTransform>();
            timeRt.anchorMin = new Vector2(1f, 1f); timeRt.anchorMax = new Vector2(1f, 1f);
            timeRt.pivot = new Vector2(1f, 1f);
            timeRt.anchoredPosition = new Vector2(-28f, -20f);
            timeRt.sizeDelta = new Vector2(215f, 38f);

            // Row 2: Clean Spatial Transport & Glass Pill Actions (Y = -74, height 68)
            float rowY = -78f;

            // Left: File Library + 3D Layout pill
            AddPillButton("DockBtn_Library", dockObj.transform, font, "片库",
                new Vector2(28f, rowY), new Vector2(114f, 60f), 23, ButtonStyleKind.Pill,
                () => { SetDrawerOpen(false); fileBrowser?.ToggleOpen(); });

            var layoutBtn = AddPillButton("DockBtn_Layout", dockObj.transform, font, "VR180",
                new Vector2(154f, rowY), new Vector2(124f, 60f), 21, ButtonStyleKind.Pill,
                () => pipeline?.CycleVideoLayout());
            _layoutPillLabel = layoutBtn.Label;

            // Center Transport: [-15s]  ( 暂停 / 播放 )  [+15s]
            AddPillButton("DockBtn_Back15", dockObj.transform, font, "-15s",
                new Vector2(342f, rowY), new Vector2(94f, 60f), 22, ButtonStyleKind.Ghost,
                () => pipeline?.SeekBack15());

            var playBtn = AddCircleButton("DockBtn_PlayPause", dockObj.transform, font, "<b>暂停</b>",
                new Vector2(450f, rowY - 6f), 72f, 21, ButtonStyleKind.PrimaryCta,
                () => pipeline?.TogglePlayPause());
            playPauseButtonLabel = playBtn.Label;

            AddPillButton("DockBtn_Fwd15", dockObj.transform, font, "+15s",
                new Vector2(538f, rowY), new Vector2(94f, 60f), 22, ButtonStyleKind.Ghost,
                () => pipeline?.SeekForward15());

            // Right: [超分模型]  [A/B]  [隐藏]
            var srBtn = AddPillButton("DockBtn_SRDrawer", dockObj.transform, font, "超分模型",
                new Vector2(674f, rowY), new Vector2(152f, 60f), 22, ButtonStyleKind.Toggle,
                () => SetDrawerOpen(!IsDrawerOpen), () => IsDrawerOpen);
            _srDrawerBtnLabel = srBtn.Label;

            AddPillButton("DockBtn_SplitAB", dockObj.transform, font, "A/B",
                new Vector2(838f, rowY), new Vector2(84f, 60f), 22, ButtonStyleKind.Toggle,
                () => pipeline?.ToggleSplitAB(), () => pipeline != null && pipeline.splitABCompare);

            AddPillButton("DockBtn_Hide", dockObj.transform, font, "隐藏",
                new Vector2(934f, rowY), new Vector2(78f, 60f), 21, ButtonStyleKind.Ghost,
                () => SetHudVisible(false));
        }

        private void AddModelChip(Transform parent, Font font, string label, int modeIdx, Vector2 pos, Vector2 size)
        {
            AddPillButton($"ModelChip_{modeIdx}", parent, font, label, pos, size, 19, ButtonStyleKind.Toggle,
                () => pipeline?.SetSRMode(modeIdx),
                () => pipeline != null && (int)pipeline.srMode == modeIdx);
        }

        private InteractiveButtonEntry AddPillButton(
            string name, Transform parent, Font font, string text,
            Vector2 topLeft, Vector2 size, int fontSize, ButtonStyleKind kind,
            UnityEngine.Events.UnityAction onClick,
            System.Func<bool> isActiveFunc = null)
        {
            var obj = new GameObject(name);
            obj.transform.SetParent(parent, false);
            var rt = obj.AddComponent<RectTransform>();
            rt.anchorMin = new Vector2(0f, 1f);
            rt.anchorMax = new Vector2(0f, 1f);
            rt.pivot = new Vector2(0f, 1f);
            rt.anchoredPosition = topLeft;
            rt.sizeDelta = size;

            var bg = SpatialUISkin.AddPill(obj, ResolveButtonColor(kind, false, false), bordered: kind != ButtonStyleKind.Ghost);

            var btn = obj.AddComponent<Button>();
            btn.targetGraphic = bg;
            btn.transition = Selectable.Transition.None;
            if (onClick != null)
            {
                btn.onClick.AddListener(() =>
                {
                    MarkInteraction();
                    onClick();
                });
            }

            var lbl = CreateText("Label", obj.transform, font, fontSize, TextAnchor.MiddleCenter, text,
                kind == ButtonStyleKind.PrimaryCta ? SpatialUISkin.PrimaryCtaText : SpatialUISkin.TextPrimary);
            var lrt = lbl.GetComponent<RectTransform>();
            lrt.anchorMin = Vector2.zero; lrt.anchorMax = Vector2.one;
            lrt.offsetMin = new Vector2(8f, 2f); lrt.offsetMax = new Vector2(-8f, -2f);

            var entry = new InteractiveButtonEntry
            {
                Button = btn,
                Bg = bg,
                Label = lbl,
                Kind = kind,
                IsActiveFunc = isActiveFunc
            };
            _buttons.Add(entry);
            return entry;
        }

        private InteractiveButtonEntry AddCircleButton(
            string name, Transform parent, Font font, string text,
            Vector2 topLeft, float diameter, int fontSize, ButtonStyleKind kind,
            UnityEngine.Events.UnityAction onClick)
        {
            var obj = new GameObject(name);
            obj.transform.SetParent(parent, false);
            var rt = obj.AddComponent<RectTransform>();
            rt.anchorMin = new Vector2(0f, 1f);
            rt.anchorMax = new Vector2(0f, 1f);
            rt.pivot = new Vector2(0f, 1f);
            rt.anchoredPosition = topLeft;
            rt.sizeDelta = new Vector2(diameter, diameter);

            var bg = SpatialUISkin.AddCircle(obj, ResolveButtonColor(kind, false, false), bordered: true);

            var btn = obj.AddComponent<Button>();
            btn.targetGraphic = bg;
            btn.transition = Selectable.Transition.None;
            if (onClick != null)
            {
                btn.onClick.AddListener(() =>
                {
                    MarkInteraction();
                    onClick();
                });
            }

            var lbl = CreateText("Label", obj.transform, font, fontSize, TextAnchor.MiddleCenter, text,
                kind == ButtonStyleKind.PrimaryCta ? SpatialUISkin.PrimaryCtaText : SpatialUISkin.TextPrimary);
            var lrt = lbl.GetComponent<RectTransform>();
            lrt.anchorMin = Vector2.zero; lrt.anchorMax = Vector2.one;
            lrt.offsetMin = Vector2.zero; lrt.offsetMax = Vector2.zero;

            var entry = new InteractiveButtonEntry
            {
                Button = btn,
                Bg = bg,
                Label = lbl,
                Kind = kind
            };
            _buttons.Add(entry);
            return entry;
        }

        private static Text CreateAnchoredLabel(
            Transform parent, Font font, string content, Vector2 pos, Vector2 size,
            int fontSize, Color color, TextAnchor anchor = TextAnchor.MiddleLeft)
        {
            var txt = CreateText("Lbl", parent, font, fontSize, anchor, content, color);
            var rt = txt.GetComponent<RectTransform>();
            rt.anchorMin = new Vector2(0f, 1f);
            rt.anchorMax = new Vector2(0f, 1f);
            rt.pivot = new Vector2(0f, 1f);
            rt.anchoredPosition = pos;
            rt.sizeDelta = size;
            return txt;
        }

        private static Text CreateText(string name, Transform parent, Font font, int size, TextAnchor align, string content, Color color)
        {
            var obj = new GameObject(name);
            obj.transform.SetParent(parent, false);
            var txt = obj.AddComponent<Text>();
            txt.font = font;
            txt.fontSize = size;
            txt.color = color;
            txt.alignment = align;
            txt.supportRichText = true;
            txt.text = content;
            return txt;
        }

        private static void AddRuntimeTrigger(EventTrigger trigger, EventTriggerType type, UnityEngine.Events.UnityAction<BaseEventData> cb)
        {
            var e = new EventTrigger.Entry { eventID = type };
            e.callback.AddListener(cb);
            trigger.triggers.Add(e);
        }

        private void CreateHudLaserAndCursor()
        {
            // Keep unparented at world scale 1.0 so cursor dot and laser never inherit Canvas 0.001 scale!
            var laserObj = new GameObject("HudLaserPointer");
            _hudLaser = laserObj.AddComponent<LineRenderer>();
            _hudLaser.positionCount = 2;
            _hudLaser.startWidth = 0.0026f;
            _hudLaser.endWidth = 0.0012f;
            _hudLaser.useWorldSpace = true;
            _hudLaser.material = XRControllerInput.CreateLaserMaterial(new Color(0.55f, 0.90f, 1.0f, 0.82f));
            _hudLaser.startColor = new Color(0.55f, 0.90f, 1.0f, 0.82f);
            _hudLaser.endColor = new Color(0.85f, 0.97f, 1.0f, 0.95f);
            _hudLaser.enabled = false;
            laserObj.SetActive(false);

            _hitCursorDot = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            _hitCursorDot.name = "HudLaserCursorDot";
            _hitCursorDot.transform.localScale = Vector3.one * 0.012f;
            var col = _hitCursorDot.GetComponent<Collider>();
            if (col != null) Destroy(col);
            var mr = _hitCursorDot.GetComponent<MeshRenderer>();
            mr.material = XRControllerInput.CreateLaserMaterial(new Color(0.90f, 0.98f, 1.0f, 0.98f));
            mr.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            mr.receiveShadows = false;
            _hitCursorDot.SetActive(false);
        }

        public void SetHudVisible(bool visible, bool immediate = false)
        {
            bool wasHidden = !IsHudVisible;
            IsHudVisible = visible;
            if (!visible)
            {
                IsDrawerOpen = false;
                _isScrubbing = false;
                HideLaser();
            }
            else
            {
                MarkInteraction();
                if (wasHidden || !_placedOnce)
                    PlaceHudAtCurrentLookDirection();
            }

            if (immediate)
            {
                _hudAlpha = visible ? 1f : 0f;
                ApplyVisibilityVisuals();
            }
        }

        public void ToggleHudVisible() => SetHudVisible(!IsHudVisible);

        public void SetDrawerOpen(bool open, bool immediate = false)
        {
            IsDrawerOpen = open;
            if (open)
            {
                bool wasHidden = !IsHudVisible;
                IsHudVisible = true;
                MarkInteraction();
                if (wasHidden || !_placedOnce)
                    PlaceHudAtCurrentLookDirection();
            }
            if (immediate)
            {
                _drawerAlpha = open ? 1f : 0f;
                ApplyVisibilityVisuals();
            }
        }

        private void MarkInteraction()
        {
            _lastInteractionTime = Time.unscaledTime;
        }

        /// <summary>
        /// Summons the HUD right in front of the user's current head direction, then locks it in
        /// world space (NEVER chases or follows head movement while open!).
        /// </summary>
        private void PlaceHudAtCurrentLookDirection()
        {
            Camera cam = gazeProvider != null && gazeProvider.xrCamera != null ? gazeProvider.xrCamera : Camera.main;
            if (cam == null) return;

            Vector3 fwd = cam.transform.forward;
            if (fwd.sqrMagnitude < 0.0001f) fwd = Vector3.forward;
            fwd.Normalize();

            // Place slightly below eye-level along current look direction, kept level horizontally (no roll)
            Vector3 right = Vector3.Cross(Vector3.up, fwd);
            if (right.sqrMagnitude < 0.001f) right = cam.transform.right;
            right.Normalize();
            Vector3 pitchedDir = Quaternion.AngleAxis(pitchDownDeg, right) * fwd;

            transform.position = cam.transform.position + pitchedDir.normalized * distance;
            Vector3 lookAway = transform.position - cam.transform.position;
            transform.rotation = Quaternion.LookRotation(lookAway, Vector3.up);
            _placedOnce = true;
        }

        private void LateUpdate()
        {
            Camera cam = gazeProvider != null && gazeProvider.xrCamera != null ? gazeProvider.xrCamera : Camera.main;
            HandleHudVisibilityShortcuts();

            // Place once on first tracked XR frame; NEVER follow head movement afterwards!
            if (!_placedOnce && cam != null)
            {
                PlaceHudAtCurrentLookDirection();
            }

            bool browserOpen = fileBrowser != null && fileBrowser.IsOpen;
            if (browserOpen)
            {
                HideLaser();
                _hoveredIdx = -1;
                _isScrubbing = false;
                if (pipeline != null) pipeline.IsPointerOverHud = false;
                if (_rootGroup != null)
                {
                    _rootGroup.alpha = 0f;
                    _rootGroup.interactable = false;
                    _rootGroup.blocksRaycasts = false;
                }
                return;
            }

            UpdateHudLaserAndTapToToggle(cam);

            // Auto-hide smoothly after idle playback (never hides when paused, test chart, drawer open, or hovered)
            if (IsHudVisible && !IsDrawerOpen && !_isScrubbing && _hoveredIdx < 0 &&
                pipeline != null && pipeline.IsPlayingVideo && !pipeline.IsVideoPaused)
            {
                if (Time.unscaledTime - _lastInteractionTime > autoHideSeconds)
                {
                    SetHudVisible(false);
                }
            }

            // Smooth fade & subtle scale animation (0.20s)
            float dt = Time.unscaledDeltaTime;
            _hudAlpha = Mathf.MoveTowards(_hudAlpha, IsHudVisible ? 1f : 0f, dt * 5.0f);
            _drawerAlpha = Mathf.MoveTowards(_drawerAlpha, (IsHudVisible && IsDrawerOpen) ? 1f : 0f, dt * 6.0f);
            ApplyVisibilityVisuals();

            if (_hudAlpha > 0.01f)
            {
                UpdateProgressBarVisual();
                RefreshButtonStyles();

                if (pipeline != null && Time.unscaledTime >= _nextTextUpdate)
                {
                    _nextTextUpdate = Time.unscaledTime + 0.15f;
                    UpdateHudText();
                }
            }
        }

        private void HandleHudVisibilityShortcuts()
        {
            bool browserOpen = fileBrowser != null && fileBrowser.IsOpen;
            if (browserOpen) return;

            if (Keyboard.current != null && Keyboard.current.hKey.wasPressedThisFrame)
                ToggleHudVisible();

            var input = XRControllerInput.Instance;
            bool leftGrip = input.LeftGripDown;
            if (leftGrip && !_prevLeftGripDown)
            {
                Camera cam = gazeProvider != null && gazeProvider.xrCamera != null ? gazeProvider.xrCamera : Camera.main;
                bool hudOutOfView = IsHudVisible && cam != null &&
                    Vector3.Dot(cam.transform.forward, (transform.position - cam.transform.position).normalized) < 0.45f;
                if (hudOutOfView)
                {
                    PlaceHudAtCurrentLookDirection();
                    MarkInteraction();
                }
                else
                {
                    ToggleHudVisible();
                }
            }
            _prevLeftGripDown = leftGrip;
        }

        private void ApplyVisibilityVisuals()
        {
            if (_rootGroup != null)
            {
                _rootGroup.alpha = _hudAlpha;
                _rootGroup.interactable = IsHudVisible;
                _rootGroup.blocksRaycasts = IsHudVisible;
                float s = Mathf.Lerp(0.95f, 1.0f, _hudAlpha);
                if (_rootRect != null)
                    _rootRect.localScale = Vector3.one * (0.00108f * s);
            }

            if (_drawerGroup != null)
            {
                _drawerGroup.alpha = _drawerAlpha;
                _drawerGroup.interactable = IsHudVisible && IsDrawerOpen;
                _drawerGroup.blocksRaycasts = IsHudVisible && IsDrawerOpen;
                _drawerGroup.gameObject.SetActive(_drawerAlpha > 0.01f);
            }
        }

        private void UpdateHudLaserAndTapToToggle(Camera cam)
        {
            if (hudCanvas == null || _hudLaser == null)
                return;

            var input = XRControllerInput.Instance;
            bool triggerDown = input.RightTriggerDown;
            bool triggerJustPressed = triggerDown && !_prevTriggerDown;
            bool triggerJustReleased = !triggerDown && _prevTriggerDown;
            _prevTriggerDown = triggerDown;

            if (!input.TryGetRightAimRay(cam, out Ray ray))
            {
                HideLaser();
                _hoveredIdx = -1;
                _isScrubbing = false;
                if (pipeline != null) pipeline.IsPointerOverHud = false;
                return;
            }

            // When HUD is hidden: omnidirectional Right-Trigger tap anywhere wakes the HUD right up!
            if (!IsHudVisible)
            {
                HideLaser();
                _hoveredIdx = -1;
                if (pipeline != null) pipeline.IsPointerOverHud = false;
                if (triggerJustPressed)
                {
                    SetHudVisible(true);
                }
                return;
            }

            Plane hudPlane = new Plane(-hudCanvas.transform.forward, hudCanvas.transform.position);
            bool pointerOnPanel = false;
            bool onTrackHover = false;
            int newHoverBtn = -1;

            Vector3 toHud = (hudCanvas.transform.position - ray.origin).normalized;
            bool aimingNearHud = Vector3.Dot(ray.direction, toHud) > 0.50f || _isScrubbing;

            if (hudPlane.Raycast(ray, out float enter) && enter > 0.1f && enter < 8f)
            {
                Vector3 hitWorld = ray.GetPoint(enter);
                bool insideInteractiveZone = IsPointInsideRect(_dockRect, hitWorld)
                    || IsPointInsideRect(_statusChipRect, hitWorld)
                    || (IsDrawerOpen && IsPointInsideRect(_drawerRect, hitWorld));

                if (_isScrubbing && triggerDown && progressTrackRect != null && pipeline != null)
                {
                    pointerOnPanel = true;
                    onTrackHover = true;
                    MarkInteraction();
                    ShowLaser(ray.origin, hitWorld, showDot: true);
                    Vector3 localTrackPt = progressTrackRect.InverseTransformPoint(hitWorld);
                    float t = Mathf.InverseLerp(progressTrackRect.rect.xMin, progressTrackRect.rect.xMax, localTrackPt.x);
                    pipeline.SeekNormalized(t);
                }
                else if (insideInteractiveZone)
                {
                    pointerOnPanel = true;
                    MarkInteraction();
                    ShowLaser(ray.origin, hitWorld, showDot: true);

                    if (triggerJustPressed)
                        _triggerStartedOnHud = true;

                    // 1. Progress bar scrub check (+/- 28px generous vertical hitbox)
                    if (progressTrackRect != null && pipeline != null)
                    {
                        Vector3 localTrackPt = progressTrackRect.InverseTransformPoint(hitWorld);
                        Rect r = progressTrackRect.rect;
                        onTrackHover = localTrackPt.x >= r.xMin - 18f && localTrackPt.x <= r.xMax + 18f &&
                                       localTrackPt.y >= r.yMin - 28f && localTrackPt.y <= r.yMax + 28f;

                        if (onTrackHover && triggerJustPressed)
                        {
                            _isScrubbing = true;
                            float t = Mathf.InverseLerp(r.xMin, r.xMax, localTrackPt.x);
                            pipeline.SeekNormalized(t);
                        }
                    }

                    // 2. Pill / Circle buttons hit-test
                    if (!_isScrubbing)
                    {
                        for (int i = 0; i < _buttons.Count; i++)
                        {
                            var b = _buttons[i].Button;
                            if (b == null || !b.gameObject.activeInHierarchy) continue;
                            var brt = b.GetComponent<RectTransform>();
                            if (IsPointInsideRect(brt, hitWorld))
                            {
                                newHoverBtn = i;
                                if (triggerJustPressed)
                                {
                                    b.onClick.Invoke();
                                }
                                break;
                            }
                        }
                    }
                }
                else
                {
                    // Tapping Right Trigger in empty video space hides HUD cleanly (Astra Player UX!)
                    if (triggerJustPressed)
                    {
                        _triggerStartedOnHud = false;
                        SetHudVisible(false);
                        return;
                    }

                    // Only show laser when actively hovering the HUD panel (no stray floating laser in empty space!)
                    HideLaser();
                }
            }
            else
            {
                // Ray doesn't even face HUD plane: if user turned away from HUD, 1-click summons HUD to current view!
                if (triggerJustPressed)
                {
                    _triggerStartedOnHud = false;
                    bool hudOutOfView = cam != null &&
                        Vector3.Dot(cam.transform.forward, (transform.position - cam.transform.position).normalized) < 0.45f;
                    if (hudOutOfView)
                    {
                        PlaceHudAtCurrentLookDirection();
                        MarkInteraction();
                    }
                    else
                    {
                        SetHudVisible(false);
                    }
                    return;
                }

                HideLaser();
            }

            if (triggerJustReleased)
            {
                _isScrubbing = false;
                _triggerStartedOnHud = false;
            }

            _hoveredIdx = newHoverBtn;
            if (_knobGraphic != null)
            {
                _knobGraphic.color = (onTrackHover || _isScrubbing) ? SpatialUISkin.PrimaryCtaHover : Color.white;
                float ks = (onTrackHover || _isScrubbing) ? 1.25f : 1.0f;
                progressKnobRect.localScale = Vector3.one * ks;
            }

            if (pipeline != null)
                pipeline.IsPointerOverHud = pointerOnPanel || _triggerStartedOnHud;
        }

        private static bool IsPointInsideRect(RectTransform rt, Vector3 worldPt)
        {
            if (rt == null || !rt.gameObject.activeInHierarchy) return false;
            Vector3 lp = rt.InverseTransformPoint(worldPt);
            return rt.rect.Contains(new Vector2(lp.x, lp.y));
        }

        private void RefreshButtonStyles()
        {
            for (int i = 0; i < _buttons.Count; i++)
            {
                var entry = _buttons[i];
                if (entry.Bg == null) continue;
                bool hovered = (i == _hoveredIdx);
                bool active = entry.IsActiveFunc != null && entry.IsActiveFunc();
                entry.Bg.color = ResolveButtonColor(entry.Kind, hovered, active);

                if (entry.Kind == ButtonStyleKind.Toggle && entry.Label != null)
                {
                    entry.Label.color = active ? SpatialUISkin.TextAccent : SpatialUISkin.TextPrimary;
                }
            }
        }

        private static Color ResolveButtonColor(ButtonStyleKind kind, bool hovered, bool active)
        {
            return kind switch
            {
                ButtonStyleKind.PrimaryCta => hovered ? SpatialUISkin.PrimaryCtaHover : SpatialUISkin.PrimaryCta,
                ButtonStyleKind.Ghost => hovered ? SpatialUISkin.GhostHover : SpatialUISkin.GhostIdle,
                ButtonStyleKind.Destructive => hovered ? SpatialUISkin.DestructiveHover : SpatialUISkin.DestructiveIdle,
                ButtonStyleKind.Toggle => active
                    ? (hovered ? SpatialUISkin.ToggleOnHover : SpatialUISkin.ToggleOn)
                    : (hovered ? SpatialUISkin.PillHover : SpatialUISkin.PillIdle),
                _ => hovered ? SpatialUISkin.PillHover : SpatialUISkin.PillIdle
            };
        }

        private void ShowLaser(Vector3 start, Vector3 end, bool showDot)
        {
            if (!IsHudVisible || _hudLaser == null)
            {
                HideLaser();
                return;
            }
            if (!_hudLaser.gameObject.activeSelf)
                _hudLaser.gameObject.SetActive(true);
            _hudLaser.enabled = true;
            _hudLaser.SetPosition(0, start);
            _hudLaser.SetPosition(1, end);

            if (Time.unscaledTime >= _nextLaserLogTime)
            {
                _nextLaserLogTime = Time.unscaledTime + 4.0f;
                Debug.Log($"[XRInput] HudLaser active: origin={start:F2} hit={end:F2}");
            }

            if (_hitCursorDot != null)
            {
                _hitCursorDot.SetActive(showDot);
                if (showDot)
                    _hitCursorDot.transform.position = end - (end - start).normalized * 0.012f;
            }
        }

        private void HideLaser()
        {
            if (_hudLaser != null)
            {
                _hudLaser.enabled = false;
                if (_hudLaser.gameObject.activeSelf)
                    _hudLaser.gameObject.SetActive(false);
            }
            if (_hitCursorDot != null) _hitCursorDot.SetActive(false);
        }

        public void OnProgressBarPointerEvent(BaseEventData eventData)
        {
            if (pipeline == null || progressTrackRect == null) return;
            var ped = eventData as PointerEventData;
            if (ped == null) return;

            MarkInteraction();
            if (RectTransformUtility.ScreenPointToLocalPointInRectangle(
                progressTrackRect, ped.position, ped.pressEventCamera, out Vector2 localPt))
            {
                float t = Mathf.InverseLerp(progressTrackRect.rect.xMin, progressTrackRect.rect.xMax, localPt.x);
                pipeline.SeekNormalized(t);
            }
        }

        private void UpdateProgressBarVisual()
        {
            if (pipeline == null) return;

            float progress = (pipeline.IsPlayingVideo && pipeline.VideoDuration > 0.01)
                ? Mathf.Clamp01((float)(pipeline.VideoCurrentTime / pipeline.VideoDuration))
                : 0f;

            if (_progressFillGraphic != null)
                _progressFillGraphic.rectTransform.anchorMax = new Vector2(progress, 1f);
            else if (progressFillImage != null)
                progressFillImage.rectTransform.anchorMax = new Vector2(progress, 1f);
            if (progressKnobRect != null)
            {
                progressKnobRect.anchorMin = new Vector2(progress, 0.5f);
                progressKnobRect.anchorMax = new Vector2(progress, 0.5f);
                progressKnobRect.anchoredPosition = Vector2.zero;
            }
            if (timeText != null)
            {
                timeText.text = pipeline.IsPlayingVideo
                    ? $"{FormatTime(pipeline.VideoCurrentTime)} / {FormatTime(pipeline.VideoDuration)}"
                    : "测试图 · 00:00";
            }
            if (playPauseButtonLabel != null)
                playPauseButtonLabel.text = (pipeline.IsPlayingVideo && !pipeline.IsVideoPaused) ? "<b>暂停</b>" : "<b>播放</b>";
            if (_drawerDepthReadout != null)
                _drawerDepthReadout.text = $"{pipeline.ringDepthMeters:F1}m";
            if (_srDrawerBtnLabel != null)
                _srDrawerBtnLabel.text = IsDrawerOpen ? "收起设置" : "超分模型";
            if (_layoutPillLabel != null)
            {
                _layoutPillLabel.text = pipeline.videoLayout switch
                {
                    PanoramicVideoLayout.Stereo180_SBS => "VR180 3D",
                    PanoramicVideoLayout.Stereo360_OverUnder => "360° 3D",
                    _ => "360° 2D"
                };
            }
        }

        private void UpdateHudText()
        {
            string gazeTag = gazeProvider != null ? gazeProvider.ActiveSource switch
            {
                GazeSourceType.OpenXREyeGaze => "<color=#66FFAA>眼动已连</color>",
                GazeSourceType.XREyesData => "<color=#66FFAA>眼动已连</color>",
                GazeSourceType.EditorMouseSim => "<color=#7AD8FF>模拟眼动</color>",
                _ => "<color=#FFB86C>头控回落</color>"
            } : "未知";

            string srShort = pipeline.srMode switch
            {
                FoveatedSRMode.Off => "OFF (Raw)",
                FoveatedSRMode.EdgeDirectedEASU_RCAS => "EASU 2x",
                FoveatedSRMode.NeuralLumaSR_RCAS => "Neural-Luma 4x",
                FoveatedSRMode.ArtCNN_C4F16_DS_2x => "ArtCNN-DS 2x (FP16 CNN)",
                FoveatedSRMode.ArtCNN_DS_Neutral_4x => "ArtCNN-DS+N 4x (FP16 CNN)",
                FoveatedSRMode.Neural_SPAN_4x => "4xNomosUni_SPAN",
                FoveatedSRMode.Neural_RealESR_General_4x => "realesr-general-x4v3",
                FoveatedSRMode.Neural_UltraSharpV2_Lite_4x => "4x-UltraSharpV2_Lite",
                FoveatedSRMode.Neural_RealESRGAN_x4plus_4x => "RealESRGAN_x4plus",
                FoveatedSRMode.Npu_RealESR_x4v3_W8A8 => "Real-ESRGAN-x4v3 (NPU)",
                FoveatedSRMode.Npu_SESR_M5_W8A8 => "SESR-M5 (NPU)",
                FoveatedSRMode.Npu_QuickSRNet_W8A8 => "QuickSRNet-M (NPU)",
                FoveatedSRMode.Npu_SPAN_128_FP16 => "4xNomosUni_SPAN (NPU 512)",
                FoveatedSRMode.Npu_SPAN_192_FP16 => "4xNomosUni_SPAN (NPU 768)",
                FoveatedSRMode.Npu_SPAN_256_FP16 => "4xNomosUni_SPAN (NPU 1024)",
                FoveatedSRMode.Npu_RealESR_x4v3_FP16 => "Real-ESRGAN FP16 (NPU 512)",
                FoveatedSRMode.Npu_LiveAction_2x_288 => "2xLiveActionV1 FP16 (576)",
                FoveatedSRMode.Npu_SPAN_LDL_2x_288 => "2xSPAN_LDL FP16 (576)",
                FoveatedSRMode.Npu_Compact_2x_288 => "2xCompact FP16 (576)",
                FoveatedSRMode.Npu_Compact_2x_256_W8A8 => "2xCompact W8A8 (512)",
                FoveatedSRMode.Npu_Compact_2x_288_W8A8 => "2xCompact W8A8 (576)",
                FoveatedSRMode.Npu_Compact_2x_320_W8A8 => "2xCompact W8A8 (640)",
                FoveatedSRMode.Npu_SPAN_LDL_2x_256_W8A8 => "2xSPAN_LDL W8A8 (512)",
                FoveatedSRMode.Npu_LiveAction_2x_256_W8A8 => "2xLiveAction W8A8 (512)",
                FoveatedSRMode.Npu_LSDIR_C3_4x_192_W8A8 => "4xLSDIR-C3 W8A8 (768)",
                FoveatedSRMode.Npu_LSDIR_C3_4x_224_W8A8 => "4xLSDIR-C3 W8A8 (896)",
                FoveatedSRMode.Npu_LSDIR_C3_4x_256_W8A8 => "4xLSDIR-C3 W8A8 (1024)",
                FoveatedSRMode.Npu_ClearReality_4x_192_FP16 => "ClearRealityV1 FP16 (768)",
                FoveatedSRMode.Npu_ClearReality_4x_160_FP16 => "ClearRealityV1 FP16 (640)",
                FoveatedSRMode.Npu_ClearReality_4x_144_FP16 => "ClearRealityV1 FP16 (576)",
                FoveatedSRMode.Npu_ClearReality_4x_192_W8A16 => "ClearRealityV1 W8A8 (768)",
                FoveatedSRMode.Npu_ClearReality_4x_160_W8A16 => "ClearRealityV1 W8A8 (640)",
                FoveatedSRMode.Npu_ClearReality_4x_144_W8A16 => "ClearRealityV1 W8A8 (576)",
                FoveatedSRMode.Npu_MoSR_HQ_128 => "4xNomos2_hq_mosr (NPU 512)",
                FoveatedSRMode.Npu_MoSR_HQ_160 => "4xNomos2_hq_mosr (NPU 640)",
                FoveatedSRMode.Npu_UltraSharpV2_Lite_128 => "4x-UltraSharpV2_Lite (NPU 512)",
                FoveatedSRMode.Rtx_ClearReality_4x => "4x-ClearRealityV1 FP16 (RTX)",
                FoveatedSRMode.Rtx_PiSA_SR_384 => "PiSA-SR 384 一步扩散 (RTX)",
                FoveatedSRMode.Rtx_PiSA_SR_512 => "PiSA-SR 512 一步扩散 (RTX)",
                _ => pipeline.srMode.ToString()
            };

            string aiStat = "";
            if (pipeline.IsCurrentModeNpu)
            {
                if (!string.IsNullOrEmpty(pipeline.NpuError))
                    aiStat = $" · <color=#FF7070>NPU异常</color>";
                else if (pipeline.NpuIsLoading)
                    aiStat = $" · <color=#FFD266>HTP v81编译中...</color>";
                else if (pipeline.NpuHasOutput)
                {
                    string syncTag = pipeline.enableFrameSync ? "同步" : "直通";
                    string boostTag = pipeline.npuMicroContrast < 0.12f ? "锐化关"
                        : pipeline.npuMicroContrast < 0.42f ? "自然"
                        : pipeline.npuMicroContrast < 0.78f ? "锐利" : "激进";
                    aiStat = $" · <color=#66FFAA>NPU {pipeline.NpuUpdateHz:F0}Hz ({pipeline.NpuLastMs:F1}ms · {boostTag} · {syncTag})</color>";
                }
                else
                    aiStat = $" · <color=#FFD266>NPU预热中...</color>";
            }
            else if (pipeline.IsCurrentModePcRtx)
            {
                if (!string.IsNullOrEmpty(pipeline.RtxError))
                    aiStat = $" · <color=#FF7070>RTX异常</color>";
                else if (pipeline.IsCurrentModeRtxDiffusion)
                {
                    int res = RtxNativeSRRunner.GetDiffusionResolution(pipeline.srMode);
                    string syncTag = pipeline.enableFrameSync ? "同步" : "直通";
                    aiStat = pipeline.RtxUpdateHz > 0.5f
                        ? $" · <color=#66FFAA>RTX 扩散 {pipeline.RtxUpdateHz:F0}Hz ({pipeline.RtxLastGpuMs:F1}ms · {res}² · {syncTag})</color>"
                        : $" · <color=#FFD266>RTX 扩散预热中 ({res}²)...</color>";
                }
                else
                {
                    int inSz = pipeline.rtxPatchSize;
                    aiStat = $" · <color=#88FF88>RTX {pipeline.RtxLastGpuMs:F1}ms ({inSz}→{inSz * 4})</color>";
                }
            }
            else if (pipeline.IsCurrentModeArtCNN)
            {
                int inSz = pipeline.ActiveInputPatchSize;
                int outSz = inSz * pipeline.ActiveUpscaleFactor;
                aiStat = $" · <color=#88FF88>实时 {inSz}→{outSz}</color>";
            }
            else if (pipeline.IsCurrentModeNeural)
            {
                if (!string.IsNullOrEmpty(pipeline.NeuralError))
                    aiStat = $" · <color=#FF7070>AI异常</color>";
                else if (pipeline.NeuralHasOutput)
                    aiStat = $" · <color=#88FF88>AI {pipeline.NeuralUpdateHz:F1}Hz</color>";
                else
                    aiStat = $" · <color=#FFD266>AI {pipeline.NeuralProgress01 * 100f:F0}%</color>";
            }

            if (_chipTitleText != null)
            {
                string title = pipeline.ActiveMediaLabel;
                if (title.Length > 30) title = title.Substring(0, 29) + "…";
                _chipTitleText.text = $"<b>{title}</b>";
            }

            if (_chipMetaText != null)
            {
                _chipMetaText.text =
                    $"<color=#4DF0FF><b>{srShort}</b></color>{aiStat}  ·  <b>{pipeline.SmoothedFps:F0} FPS</b>  ·  {gazeTag}";
            }
        }

        private static string FormatTime(double seconds)
        {
            if (seconds <= 0.0 || double.IsNaN(seconds)) return "00:00";
            int total = (int)seconds;
            int hours = total / 3600;
            int mins = (total % 3600) / 60;
            int secs = total % 60;
            return hours > 0 ? $"{hours}:{mins:D2}:{secs:D2}" : $"{mins:D2}:{secs:D2}";
        }
    }
}
