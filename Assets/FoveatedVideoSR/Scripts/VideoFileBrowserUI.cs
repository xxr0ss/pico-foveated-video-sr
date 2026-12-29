using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.UI;
using UnityEngine.XR;
#if UNITY_ANDROID && !UNITY_EDITOR
using UnityEngine.Android;
#endif

namespace PicoFoveatedSR
{
    /// <summary>
    /// Modern Apple visionOS / PICO OS 6 inspired Luminous Spatial Glass File Browser for PCVR & Android:
    ///   - Split-pane frosted platinum glass window (Left Navigation Rail + Right Smooth Scrollable Content)
    ///   - Pixel-smooth inertial scrolling via:
    ///       1) Controller Ray Trigger-Drag anywhere on the list (tap < 14px to open, drag to scroll with momentum!)
    ///       2) Interactive Draggable Scrollbar on the right edge
    ///       3) Continuous smooth Right / Left Thumbstick scrolling
    ///       4) PC Mouse Scroll Wheel & Keyboard arrows
    ///   - Zero blocking DriveInfo I/O (uses instant Environment.GetLogicalDrives() on PC, /sdcard + MediaStore on Android)
    /// </summary>
    public class VideoFileBrowserUI : MonoBehaviour
    {
        public struct FileEntry
        {
            public string DisplayName;
            public string FullPath;
            public string MetaText;
            public bool IsDirectory;
            public bool IsDrive;
            public bool IsParentUp;
            public bool IsBuiltInChart;
        }

        private class NavButtonEntry
        {
            public string Tag;
            public Button Button;
            public Graphic Bg;
            public Text Label;
            public RectTransform Rect;
            public Func<bool> IsActive;
        }

        private class RowPoolSlot
        {
            public GameObject Root;
            public RectTransform Rect;
            public Graphic Bg;
            public Graphic BadgeBg;
            public Text BadgeLabel;
            public Text TitleLabel;
            public Text MetaLabel;
            public Button Button;
            public int BoundEntryIndex = -1;
        }

        [Header("References")]
        public FoveatedVideoSRPipeline pipeline;
        public EyeGazeProvider gazeProvider;
        public Canvas browserCanvas;
        public Text headerPathText;
        public Text statusHintText;
        public Text playbackInfoText;
        public RectTransform playbackTrackRect;
        public Image playbackProgressFill;
        public RectTransform playbackKnobRect;
        public RectTransform listContainer;
        public Button[] shortcutButtons;

        [Header("Display Settings")]
        public float panelDistance = 2.05f;
        public int visibleRows = 11;
        public bool startOpen = true;

        public bool IsOpen { get; private set; }

        private const float WindowWidth = 1340f;
        private const float WindowHeight = 840f;
        private const float SidebarWidth = 250f;
        private const float RowHeight = 64f;
        private const float RowSpacing = 10f;
        private const float RowPitch = RowHeight + RowSpacing;
        private const float DragThresholdPx = 14f;

        private readonly List<FileEntry> _entries = new List<FileEntry>();
        private readonly List<RowPoolSlot> _rowSlots = new List<RowPoolSlot>();
        private readonly List<NavButtonEntry> _navButtons = new List<NavButtonEntry>();
        private readonly List<NavButtonEntry> _headerButtons = new List<NavButtonEntry>();

        private RectTransform _viewportRect;
        private RectTransform _scrollbarTrackRect;
        private RectTransform _scrollbarThumbRect;
        private Graphic _scrollbarThumbGraphic;
        private GameObject _miniPlayerBarObj;
        private Graphic _playbackFillGraphic;
        private Text _countPillText;
        private CanvasGroup _canvasGroup;

        private string _currentDirectory = "";
        private bool _isMediaStoreView = false;
        private int _selectedIndex = 0;

        // Smooth pixel scrolling + inertia state
        private float _scrollY = 0f;
        private float _scrollVelocity = 0f;
        private float _viewportHeight = 610f;

        // Drag / Scrollbar / Hover state
        private bool _isDraggingList;
        private bool _dragMovedBeyondTap;
        private float _dragStartLocalY;
        private float _dragStartScrollY;
        private float _lastDragLocalY;
        private int _dragStartEntryIdx = -1;
        private bool _isDraggingScrollbar;
        private bool _isScrubbingBrowserBar;

        private int _hoveredEntryIndex = -1;
        private int _hoveredNavIdx = -1;
        private int _hoveredHeaderIdx = -1;

        // Startup XR recenter & Android permission auto-refresh
        private bool _pendingInitialXrPlace;
        private float _initialPlaceElapsed;
        private Vector3 _initialCamPos;
        private Quaternion _initialCamRot;
        private bool _sawRealXrPose;
        private bool _userInteractedSinceOpen;
        private bool _androidPermissionWasMissing;
        private float _nextPermissionPollTime;

        // Input debounce
        private bool _prevToggleBtn;
        private bool _prevPrimaryBtn;
        private bool _prevSecondaryBtn;
        private bool _prevTriggerBtn;
        private float _nextUiRefreshTime;

        // Visual laser pointer & 3D hit dot
        private LineRenderer _laserLine;
        private GameObject _hitCursorDot;

        private static readonly HashSet<string> VideoExtensions = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            ".mp4", ".mkv", ".mov", ".webm", ".m4v", ".ts", ".avi"
        };

        private static readonly Color RowNormalColor = new Color(1.00f, 1.00f, 1.00f, 0.08f);
        private static readonly Color RowHoverColor  = new Color(1.00f, 1.00f, 1.00f, 0.22f);
        private static readonly Color RowActiveColor = new Color(1.00f, 1.00f, 1.00f, 0.90f);

        private void Awake()
        {
            if (pipeline == null)
                pipeline = FindFirstObjectByType<FoveatedVideoSRPipeline>();
            if (gazeProvider == null)
                gazeProvider = FindFirstObjectByType<EyeGazeProvider>();

            RequestStoragePermission();
            RebuildModernSpatialBrowser();
            CreateLaserPointer();
        }

        private void OnDestroy()
        {
            if (_laserLine != null) Destroy(_laserLine.gameObject);
            if (_hitCursorDot != null) Destroy(_hitCursorDot);
        }

        private Font GetRuntimeFont() => UIFontHelper.GetCjkFont(26);

        /// <summary>
        /// Replaces legacy dark static scene boxes with a modern Apple visionOS / PICO OS 6
        /// Luminous Frosted Glass split-pane browser with true pixel-smooth scrollable viewport.
        /// </summary>
        private void RebuildModernSpatialBrowser()
        {
            if (browserCanvas == null)
                browserCanvas = GetComponentInChildren<Canvas>(true);
            if (browserCanvas == null)
                return;

            SpatialUISkin.EnsureCanvasShaderChannels(browserCanvas);
            Transform root = browserCanvas.transform;

            // Clear old flat dark scene children cleanly
            for (int i = root.childCount - 1; i >= 0; i--)
                Destroy(root.GetChild(i).gameObject);

            _rowSlots.Clear();
            _navButtons.Clear();
            _headerButtons.Clear();
            shortcutButtons = null;

            var canvasRt = browserCanvas.GetComponent<RectTransform>();
            canvasRt.sizeDelta = new Vector2(WindowWidth, WindowHeight);
            canvasRt.localScale = Vector3.one * 0.00112f;

            _canvasGroup = browserCanvas.GetComponent<CanvasGroup>();
            if (_canvasGroup == null) _canvasGroup = browserCanvas.gameObject.AddComponent<CanvasGroup>();
            _canvasGroup.alpha = 1f;

            Font font = GetRuntimeFont();

            // 1. Main Luminous Frosted Glass Window Shell
            var bgObj = new GameObject("SpatialBrowserShell");
            bgObj.transform.SetParent(root, false);
            var bgRt = bgObj.AddComponent<RectTransform>();
            bgRt.anchorMin = Vector2.zero;
            bgRt.anchorMax = Vector2.one;
            bgRt.offsetMin = Vector2.zero;
            bgRt.offsetMax = Vector2.zero;
            SpatialUISkin.AddGlassCard(bgObj, SpatialUISkin.GlassDrawerSurface, radiusPx: 40f, borderPx: 1.8f, rimAlpha: 0.48f);

            // 2. Left Recessed Navigation Sidebar Rail (visionOS Files style)
            var sideObj = new GameObject("SidebarRail");
            sideObj.transform.SetParent(root, false);
            var sideRt = sideObj.AddComponent<RectTransform>();
            sideRt.anchorMin = new Vector2(0f, 0f);
            sideRt.anchorMax = new Vector2(0f, 1f);
            sideRt.pivot = new Vector2(0f, 0.5f);
            sideRt.offsetMin = new Vector2(18f, 18f);
            sideRt.offsetMax = new Vector2(18f + SidebarWidth, -18f);
            SpatialUISkin.AddGlassCard(sideObj, SpatialUISkin.GlassSidebarSurface, radiusPx: 28f, borderPx: 1.2f, rimAlpha: 0.24f);

            var brandTxt = CreateText("BrandTitle", sideObj.transform, font, 28, TextAnchor.MiddleLeft,
                "<b>视频片库</b>", SpatialUISkin.TextPrimary);
            var brandRt = brandTxt.GetComponent<RectTransform>();
            brandRt.anchorMin = new Vector2(0f, 1f);
            brandRt.anchorMax = new Vector2(1f, 1f);
            brandRt.pivot = new Vector2(0.5f, 1f);
            brandRt.anchoredPosition = new Vector2(0f, -20f);
            brandRt.sizeDelta = new Vector2(-36f, 44f);

            var subBrand = CreateText("BrandSub", sideObj.transform, font, 17, TextAnchor.MiddleLeft,
                Application.platform == RuntimePlatform.Android ? "PICO Space Pro · NPU" : "PCVR · RTX TensorRT FP16",
                SpatialUISkin.TextSecondary);
            var subRt = subBrand.GetComponent<RectTransform>();
            subRt.anchorMin = new Vector2(0f, 1f);
            subRt.anchorMax = new Vector2(1f, 1f);
            subRt.pivot = new Vector2(0.5f, 1f);
            subRt.anchoredPosition = new Vector2(0f, -62f);
            subRt.sizeDelta = new Vector2(-36f, 26f);

            // Build platform-tailored Sidebar Navigation Items
            float navY = -112f;
            if (Application.platform == RuntimePlatform.Android)
            {
                AddSidebarNavItem(sideObj.transform, font, "root", "存储目录", navY,
                    () => !_isMediaStoreView && _currentDirectory.StartsWith("/sdcard") && !_currentDirectory.Contains("/Movies") && !_currentDirectory.Contains("/Download") && !_currentDirectory.Contains("/DCIM"));
                navY -= 66f;
                AddSidebarNavItem(sideObj.transform, font, "all", "全部视频", navY, () => _isMediaStoreView);
                navY -= 66f;
                AddSidebarNavItem(sideObj.transform, font, "movies", "Movies", navY, () => !_isMediaStoreView && _currentDirectory.EndsWith("/Movies"));
                navY -= 66f;
                AddSidebarNavItem(sideObj.transform, font, "download", "Download", navY, () => !_isMediaStoreView && _currentDirectory.EndsWith("/Download"));
                navY -= 66f;
                AddSidebarNavItem(sideObj.transform, font, "dcim", "DCIM 相册", navY, () => !_isMediaStoreView && _currentDirectory.EndsWith("/DCIM"));
                navY -= 82f;
                AddSidebarNavItem(sideObj.transform, font, "test", "内置测试图", navY, () => false);
            }
            else
            {
                AddSidebarNavItem(sideObj.transform, font, "root", "快捷与磁盘", navY, () => !_isMediaStoreView && _currentDirectory == "PC://Drives");
                navY -= 66f;
                AddSidebarNavItem(sideObj.transform, font, "movies", "Videos", navY, () => !_isMediaStoreView && _currentDirectory == Environment.GetFolderPath(Environment.SpecialFolder.MyVideos));
                navY -= 66f;
                AddSidebarNavItem(sideObj.transform, font, "download", "Downloads", navY, () => !_isMediaStoreView && _currentDirectory.EndsWith("Downloads", StringComparison.OrdinalIgnoreCase));
                navY -= 66f;
                AddSidebarNavItem(sideObj.transform, font, "all", "全部视频", navY, () => _isMediaStoreView);
                navY -= 82f;
                AddSidebarNavItem(sideObj.transform, font, "test", "内置测试图", navY, () => false);
            }

            // Helpful scroll tip at sidebar bottom
            var tipTxt = CreateText("ScrollTip", sideObj.transform, font, 16, TextAnchor.LowerLeft,
                "扳机按住列表可拖动滚动\n摇杆上下也可平滑滚动\nB 键返回上级目录",
                SpatialUISkin.TextSecondary);
            tipTxt.lineSpacing = 1.35f;
            var tipRt = tipTxt.GetComponent<RectTransform>();
            tipRt.anchorMin = new Vector2(0f, 0f);
            tipRt.anchorMax = new Vector2(1f, 0f);
            tipRt.pivot = new Vector2(0.5f, 0f);
            tipRt.anchoredPosition = new Vector2(0f, 22f);
            tipRt.sizeDelta = new Vector2(-36f, 90f);

            // 3. Right Content Pane
            float contentLeft = 18f + SidebarWidth + 20f;
            float contentRight = 22f;

            // 3a. Top Header Bar (Back Pill + Breadcrumb Path + Count Pill + Refresh + Close Circle)
            var headerObj = new GameObject("ContentHeader");
            headerObj.transform.SetParent(root, false);
            var hRt = headerObj.AddComponent<RectTransform>();
            hRt.anchorMin = new Vector2(0f, 1f);
            hRt.anchorMax = new Vector2(1f, 1f);
            hRt.pivot = new Vector2(0.5f, 1f);
            hRt.offsetMin = new Vector2(contentLeft, -88f);
            hRt.offsetMax = new Vector2(-contentRight, -20f);

            AddHeaderActionButton(headerObj.transform, font, "back", "← 返回", new Vector2(0f, -10f), new Vector2(104f, 48f), isCircle: false, isDestructive: false);

            headerPathText = CreateText("HeaderPathText", headerObj.transform, font, 25, TextAnchor.MiddleLeft,
                "<b>请选择视频</b>", SpatialUISkin.TextPrimary);
            headerPathText.horizontalOverflow = HorizontalWrapMode.Wrap;
            var hpRt = headerPathText.GetComponent<RectTransform>();
            hpRt.anchorMin = new Vector2(0f, 0f);
            hpRt.anchorMax = new Vector2(1f, 1f);
            hpRt.offsetMin = new Vector2(120f, 4f);
            hpRt.offsetMax = new Vector2(-248f, -4f);

            var countObj = new GameObject("CountPill");
            countObj.transform.SetParent(headerObj.transform, false);
            var cntRt = countObj.AddComponent<RectTransform>();
            cntRt.anchorMin = new Vector2(1f, 0.5f);
            cntRt.anchorMax = new Vector2(1f, 0.5f);
            cntRt.pivot = new Vector2(1f, 0.5f);
            cntRt.anchoredPosition = new Vector2(-124f, 0f);
            cntRt.sizeDelta = new Vector2(108f, 38f);
            SpatialUISkin.AddPill(countObj, new Color(1f, 1f, 1f, 0.12f), bordered: false);
            _countPillText = CreateText("CountTxt", countObj.transform, font, 18, TextAnchor.MiddleCenter, "0 项", SpatialUISkin.TextSecondary);
            StretchFull(_countPillText.GetComponent<RectTransform>());

            AddHeaderActionButton(headerObj.transform, font, "refresh", "↻", new Vector2(-60f, -10f), new Vector2(48f, 48f), isCircle: true, isDestructive: false, anchorRight: true);
            AddHeaderActionButton(headerObj.transform, font, "close", "×", new Vector2(0f, -10f), new Vector2(48f, 48f), isCircle: true, isDestructive: true, anchorRight: true);

            // Subtle hairline divider under header
            var divObj = new GameObject("HeaderDivider");
            divObj.transform.SetParent(root, false);
            var divImg = divObj.AddComponent<Image>();
            divImg.color = new Color(1f, 1f, 1f, 0.16f);
            var divRt = divObj.GetComponent<RectTransform>();
            divRt.anchorMin = new Vector2(0f, 1f);
            divRt.anchorMax = new Vector2(1f, 1f);
            divRt.offsetMin = new Vector2(contentLeft, -96f);
            divRt.offsetMax = new Vector2(-contentRight, -94.5f);

            // 3b. Smooth Scrollable List Viewport (with RectMask2D for crisp pixel-level clipping!)
            var vpObj = new GameObject("ScrollViewport");
            vpObj.transform.SetParent(root, false);
            _viewportRect = vpObj.AddComponent<RectTransform>();
            _viewportRect.anchorMin = new Vector2(0f, 0f);
            _viewportRect.anchorMax = new Vector2(1f, 1f);
            _viewportRect.offsetMin = new Vector2(contentLeft, 100f);
            _viewportRect.offsetMax = new Vector2(-contentRight - 28f, -108f);
            vpObj.AddComponent<RectMask2D>();
            listContainer = _viewportRect;
            _viewportHeight = WindowHeight - 108f - 100f; // 632px

            // Build virtualized smooth-scroll row pool (enough slots to cover viewport + 2 partial edge rows)
            int poolCount = Mathf.CeilToInt(_viewportHeight / RowPitch) + 3;
            for (int i = 0; i < poolCount; i++)
            {
                _rowSlots.Add(CreateRowPoolSlot(_viewportRect, font, i));
            }

            // 3c. Interactive Draggable Scrollbar on right edge of viewport
            var sbTrackObj = new GameObject("ScrollbarTrack");
            sbTrackObj.transform.SetParent(root, false);
            _scrollbarTrackRect = sbTrackObj.AddComponent<RectTransform>();
            _scrollbarTrackRect.anchorMin = new Vector2(1f, 0f);
            _scrollbarTrackRect.anchorMax = new Vector2(1f, 1f);
            _scrollbarTrackRect.pivot = new Vector2(1f, 0.5f);
            _scrollbarTrackRect.offsetMin = new Vector2(-contentRight - 14f, 104f);
            _scrollbarTrackRect.offsetMax = new Vector2(-contentRight - 2f, -112f);
            SpatialUISkin.AddPill(sbTrackObj, new Color(1f, 1f, 1f, 0.14f), bordered: false);

            var sbThumbObj = new GameObject("ScrollbarThumb");
            sbThumbObj.transform.SetParent(sbTrackObj.transform, false);
            _scrollbarThumbRect = sbThumbObj.AddComponent<RectTransform>();
            _scrollbarThumbRect.anchorMin = new Vector2(0f, 1f);
            _scrollbarThumbRect.anchorMax = new Vector2(1f, 1f);
            _scrollbarThumbRect.pivot = new Vector2(0.5f, 1f);
            _scrollbarThumbRect.anchoredPosition = Vector2.zero;
            _scrollbarThumbRect.sizeDelta = new Vector2(0f, 120f);
            _scrollbarThumbGraphic = SpatialUISkin.AddPill(sbThumbObj, new Color(1f, 1f, 1f, 0.72f), bordered: false);

            // 3d. Compact Bottom Status & Mini-Player Bar
            _miniPlayerBarObj = new GameObject("BottomBar");
            _miniPlayerBarObj.transform.SetParent(root, false);
            var pbRt = _miniPlayerBarObj.AddComponent<RectTransform>();
            pbRt.anchorMin = new Vector2(0f, 0f);
            pbRt.anchorMax = new Vector2(1f, 0f);
            pbRt.pivot = new Vector2(0.5f, 0f);
            pbRt.offsetMin = new Vector2(contentLeft, 20f);
            pbRt.offsetMax = new Vector2(-contentRight, 86f);
            SpatialUISkin.AddGlassCard(_miniPlayerBarObj, new Color(1f, 1f, 1f, 0.08f), radiusPx: 22f, borderPx: 1.0f, rimAlpha: 0.22f);

            playbackInfoText = CreateText("PlaybackInfo", _miniPlayerBarObj.transform, font, 19, TextAnchor.MiddleLeft,
                "请选择上方任意视频开始播放", SpatialUISkin.TextPrimary);
            var piRt = playbackInfoText.GetComponent<RectTransform>();
            piRt.anchorMin = new Vector2(0f, 0.5f);
            piRt.anchorMax = new Vector2(1f, 1f);
            piRt.offsetMin = new Vector2(20f, 0f);
            piRt.offsetMax = new Vector2(-20f, -4f);

            statusHintText = CreateText("StatusHint", _miniPlayerBarObj.transform, font, 16, TextAnchor.MiddleLeft,
                "支持扳机拖动滚动 · 摇杆上下滚动 · 右手扳机/A 播放 · B 返回", SpatialUISkin.TextSecondary);
            var shRt = statusHintText.GetComponent<RectTransform>();
            shRt.anchorMin = new Vector2(0f, 0f);
            shRt.anchorMax = new Vector2(1f, 0.5f);
            shRt.offsetMin = new Vector2(20f, 4f);
            shRt.offsetMax = new Vector2(-20f, 0f);

            // Slim scrub track at very bottom of mini-bar (visible only when a video is playing)
            var trackObj = new GameObject("MiniTrack");
            trackObj.transform.SetParent(_miniPlayerBarObj.transform, false);
            playbackTrackRect = trackObj.AddComponent<RectTransform>();
            playbackTrackRect.anchorMin = new Vector2(0f, 0f);
            playbackTrackRect.anchorMax = new Vector2(1f, 0f);
            playbackTrackRect.offsetMin = new Vector2(20f, 10f);
            playbackTrackRect.offsetMax = new Vector2(-20f, 18f);
            SpatialUISkin.AddPill(trackObj, SpatialUISkin.TrackBg, bordered: false);

            var fillObj = new GameObject("MiniFill");
            fillObj.transform.SetParent(trackObj.transform, false);
            var fillRt = fillObj.AddComponent<RectTransform>();
            fillRt.anchorMin = Vector2.zero;
            fillRt.anchorMax = new Vector2(0f, 1f);
            fillRt.offsetMin = Vector2.zero;
            fillRt.offsetMax = Vector2.zero;
            _playbackFillGraphic = SpatialUISkin.AddPill(fillObj, SpatialUISkin.TrackFill, bordered: false);

            var knobObj = new GameObject("MiniKnob");
            knobObj.transform.SetParent(trackObj.transform, false);
            playbackKnobRect = knobObj.AddComponent<RectTransform>();
            playbackKnobRect.anchorMin = new Vector2(0f, 0.5f);
            playbackKnobRect.anchorMax = new Vector2(0f, 0.5f);
            playbackKnobRect.sizeDelta = new Vector2(16f, 16f);
            SpatialUISkin.AddCircle(knobObj, Color.white, bordered: false);
        }

        private void AddSidebarNavItem(Transform parent, Font font, string tag, string label, float yPos, Func<bool> isActive)
        {
            var obj = new GameObject($"Nav_{tag}");
            obj.transform.SetParent(parent, false);
            var rt = obj.AddComponent<RectTransform>();
            rt.anchorMin = new Vector2(0f, 1f);
            rt.anchorMax = new Vector2(1f, 1f);
            rt.pivot = new Vector2(0.5f, 1f);
            rt.anchoredPosition = new Vector2(0f, yPos);
            rt.sizeDelta = new Vector2(-28f, 54f);

            var bg = SpatialUISkin.AddPill(obj, SpatialUISkin.GhostIdle, bordered: false);
            var btn = obj.AddComponent<Button>();
            btn.targetGraphic = bg;
            btn.transition = Selectable.Transition.None;
            btn.onClick.AddListener(() => OpenShortcut(tag));

            var txt = CreateText("Label", obj.transform, font, 21, TextAnchor.MiddleLeft, label, SpatialUISkin.TextPrimary);
            var trt = txt.GetComponent<RectTransform>();
            trt.anchorMin = Vector2.zero;
            trt.anchorMax = Vector2.one;
            trt.offsetMin = new Vector2(22f, 0f);
            trt.offsetMax = new Vector2(-14f, 0f);

            _navButtons.Add(new NavButtonEntry
            {
                Tag = tag,
                Button = btn,
                Bg = bg,
                Label = txt,
                Rect = rt,
                IsActive = isActive
            });
        }

        private void AddHeaderActionButton(
            Transform parent, Font font, string tag, string label, Vector2 pos, Vector2 size,
            bool isCircle, bool isDestructive, bool anchorRight = false)
        {
            var obj = new GameObject($"Hdr_{tag}");
            obj.transform.SetParent(parent, false);
            var rt = obj.AddComponent<RectTransform>();
            float ax = anchorRight ? 1f : 0f;
            rt.anchorMin = new Vector2(ax, 1f);
            rt.anchorMax = new Vector2(ax, 1f);
            rt.pivot = new Vector2(ax, 1f);
            rt.anchoredPosition = pos;
            rt.sizeDelta = size;

            Color idleCol = isDestructive ? SpatialUISkin.DestructiveIdle : SpatialUISkin.PillIdle;
            var bg = isCircle
                ? SpatialUISkin.AddCircle(obj, idleCol, bordered: true)
                : SpatialUISkin.AddPill(obj, idleCol, bordered: true);
            var btn = obj.AddComponent<Button>();
            btn.targetGraphic = bg;
            btn.transition = Selectable.Transition.None;
            btn.onClick.AddListener(() =>
            {
                if (tag == "back") NavigateBackOrClose();
                else OpenShortcut(tag);
            });

            var txt = CreateText("Label", obj.transform, font, isCircle ? 26 : 20, TextAnchor.MiddleCenter, label, SpatialUISkin.TextPrimary);
            StretchFull(txt.GetComponent<RectTransform>());

            _headerButtons.Add(new NavButtonEntry
            {
                Tag = tag,
                Button = btn,
                Bg = bg,
                Label = txt,
                Rect = rt,
                IsActive = () => false
            });
        }

        private RowPoolSlot CreateRowPoolSlot(Transform parent, Font font, int slotIdx)
        {
            var obj = new GameObject($"RowSlot_{slotIdx}");
            obj.transform.SetParent(parent, false);
            var rt = obj.AddComponent<RectTransform>();
            rt.anchorMin = new Vector2(0f, 1f);
            rt.anchorMax = new Vector2(1f, 1f);
            rt.pivot = new Vector2(0.5f, 1f);
            rt.sizeDelta = new Vector2(-4f, RowHeight);

            var bg = SpatialUISkin.AddGlassCard(obj, RowNormalColor, radiusPx: 20f, borderPx: 1.1f, rimAlpha: 0.22f);
            var btn = obj.AddComponent<Button>();
            btn.targetGraphic = bg;
            btn.transition = Selectable.Transition.None;

            // Left rounded type badge pill (Folder / Video / Drive / Test)
            var badgeObj = new GameObject("Badge");
            badgeObj.transform.SetParent(obj.transform, false);
            var badgeRt = badgeObj.AddComponent<RectTransform>();
            badgeRt.anchorMin = new Vector2(0f, 0.5f);
            badgeRt.anchorMax = new Vector2(0f, 0.5f);
            badgeRt.pivot = new Vector2(0f, 0.5f);
            badgeRt.anchoredPosition = new Vector2(16f, 0f);
            badgeRt.sizeDelta = new Vector2(68f, 36f);
            var badgeBg = SpatialUISkin.AddPill(badgeObj, SpatialUISkin.BadgeFolderBg, bordered: false);
            var badgeLbl = CreateText("BadgeTxt", badgeObj.transform, font, 17, TextAnchor.MiddleCenter, "目录", Color.white);
            StretchFull(badgeLbl.GetComponent<RectTransform>());

            // Main filename/folder title
            var titleLbl = CreateText("Title", obj.transform, font, 23, TextAnchor.MiddleLeft, "", SpatialUISkin.TextPrimary);
            titleLbl.horizontalOverflow = HorizontalWrapMode.Overflow;
            var titleRt = titleLbl.GetComponent<RectTransform>();
            titleRt.anchorMin = new Vector2(0f, 0f);
            titleRt.anchorMax = new Vector2(1f, 1f);
            titleRt.offsetMin = new Vector2(98f, 4f);
            titleRt.offsetMax = new Vector2(-150f, -4f);

            // Right-aligned file size / meta text
            var metaLbl = CreateText("Meta", obj.transform, font, 19, TextAnchor.MiddleRight, "", SpatialUISkin.TextSecondary);
            var metaRt = metaLbl.GetComponent<RectTransform>();
            metaRt.anchorMin = new Vector2(1f, 0f);
            metaRt.anchorMax = new Vector2(1f, 1f);
            metaRt.pivot = new Vector2(1f, 0.5f);
            metaRt.offsetMin = new Vector2(-146f, 4f);
            metaRt.offsetMax = new Vector2(-20f, -4f);

            var slot = new RowPoolSlot
            {
                Root = obj,
                Rect = rt,
                Bg = bg,
                BadgeBg = badgeBg,
                BadgeLabel = badgeLbl,
                TitleLabel = titleLbl,
                MetaLabel = metaLbl,
                Button = btn
            };
            btn.onClick.AddListener(() =>
            {
                if (slot.BoundEntryIndex >= 0 && slot.BoundEntryIndex < _entries.Count)
                {
                    _selectedIndex = slot.BoundEntryIndex;
                    ActivateEntry(slot.BoundEntryIndex);
                }
            });
            obj.SetActive(false);
            return slot;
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

        private static void StretchFull(RectTransform rt)
        {
            rt.anchorMin = Vector2.zero;
            rt.anchorMax = Vector2.one;
            rt.offsetMin = Vector2.zero;
            rt.offsetMax = Vector2.zero;
        }

        private void Start()
        {
            Debug.Log("[FileBrowser] Start() entering...");
            if (Application.platform == RuntimePlatform.Android)
            {
                OpenAndroidStartFolder();
            }
            else
            {
                string customDir = GetCustomDesktopVideoFolder();
                if (!string.IsNullOrEmpty(customDir))
                    OpenDirectory(customDir);
                else
                    OpenPcDrivesList();
            }

            bool openOnStart = startOpen || pipeline == null || !pipeline.HasSelectedMedia;
            SetOpen(openOnStart, refresh: false);
            if (openOnStart)
            {
                Camera cam = gazeProvider != null && gazeProvider.xrCamera != null ? gazeProvider.xrCamera : Camera.main;
                _initialCamPos = cam != null ? cam.transform.position : Vector3.zero;
                _initialCamRot = cam != null ? cam.transform.rotation : Quaternion.identity;
                _sawRealXrPose = false;
                _userInteractedSinceOpen = false;
                _pendingInitialXrPlace = true;
                _initialPlaceElapsed = 0f;
            }
            Debug.Log($"[FileBrowser] Start() complete (open={openOnStart}, entries={_entries.Count}, dir={_currentDirectory})");
        }

        private void OpenAndroidStartFolder()
        {
            bool canListSdcard = false;
            try
            {
                if (Directory.Exists("/sdcard"))
                {
                    string[] dirs = Directory.GetDirectories("/sdcard");
                    string[] files = Directory.GetFiles("/sdcard");
                    canListSdcard = (dirs != null && dirs.Length > 0) || (files != null && files.Length > 0);
                }
            }
            catch { canListSdcard = false; }

            if (canListSdcard)
            {
                _androidPermissionWasMissing = false;
                OpenDirectory("/sdcard");
                return;
            }

            _androidPermissionWasMissing = true;
            _isMediaStoreView = false;
            _currentDirectory = "/sdcard";
            _entries.Clear();

            string[] stdFolders = { "/sdcard/Movies", "/sdcard/Download", "/sdcard/DCIM", "/sdcard/Videos", Application.persistentDataPath };
            foreach (string folder in stdFolders)
            {
                if (string.IsNullOrEmpty(folder)) continue;
                _entries.Add(new FileEntry
                {
                    DisplayName = Path.GetFileName(folder),
                    FullPath = folder,
                    MetaText = "常用目录",
                    IsDirectory = true
                });
            }
            _entries.Add(new FileEntry
            {
                DisplayName = "扫描头显全部视频 (MediaStore)",
                FullPath = "MediaStore://Videos",
                MetaText = "媒体库",
                IsDirectory = true
            });
            _entries.Add(new FileEntry
            {
                DisplayName = "内置全景分辨率测试图",
                FullPath = "",
                MetaText = "测试图",
                IsBuiltInChart = true
            });
            ResetScrollAndRefresh();
        }

        private void RequestStoragePermission()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            const string readMediaVideo = "android.permission.READ_MEDIA_VIDEO";
            const string readExtStorage = "android.permission.READ_EXTERNAL_STORAGE";
            if (!Permission.HasUserAuthorizedPermission(readMediaVideo))
                Permission.RequestUserPermission(readMediaVideo);
            if (!Permission.HasUserAuthorizedPermission(readExtStorage))
                Permission.RequestUserPermission(readExtStorage);
#endif
        }

        private static string GetCustomDesktopVideoFolder()
        {
            string envDir = Environment.GetEnvironmentVariable("PICO_FOVEATED_SR_VIDEO_DIR");
            if (!string.IsNullOrEmpty(envDir) && Directory.Exists(envDir))
                return envDir;
            return null;
        }

        private void CreateLaserPointer()
        {
            var laserObj = new GameObject("BrowserLaserPointer");
            _laserLine = laserObj.AddComponent<LineRenderer>();
            _laserLine.positionCount = 2;
            _laserLine.startWidth = 0.0024f;
            _laserLine.endWidth = 0.0012f;
            _laserLine.useWorldSpace = true;
            _laserLine.material = XRControllerInput.CreateLaserMaterial(new Color(0.95f, 0.98f, 1.0f, 0.78f));
            _laserLine.startColor = new Color(0.95f, 0.98f, 1.0f, 0.78f);
            _laserLine.endColor = new Color(1.00f, 1.00f, 1.00f, 0.95f);
            _laserLine.enabled = false;
            laserObj.SetActive(false);

            _hitCursorDot = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            _hitCursorDot.name = "BrowserLaserCursorDot";
            _hitCursorDot.transform.localScale = Vector3.one * 0.013f;
            var col = _hitCursorDot.GetComponent<Collider>();
            if (col != null) Destroy(col);
            var mr = _hitCursorDot.GetComponent<MeshRenderer>();
            mr.material = XRControllerInput.CreateLaserMaterial(Color.white);
            mr.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            mr.receiveShadows = false;
            _hitCursorDot.SetActive(false);
        }

        public void ToggleOpen() => SetOpen(!IsOpen);

        private void HideLaser()
        {
            if (_laserLine != null)
            {
                _laserLine.enabled = false;
                if (_laserLine.gameObject.activeSelf)
                    _laserLine.gameObject.SetActive(false);
            }
            if (_hitCursorDot != null && _hitCursorDot.activeSelf)
                _hitCursorDot.SetActive(false);
        }

        public void SetOpen(bool open, bool refresh = true)
        {
            IsOpen = open;
            _isDraggingList = false;
            _isDraggingScrollbar = false;
            _isScrubbingBrowserBar = false;
            _scrollVelocity = 0f;
            if (browserCanvas != null)
                browserCanvas.gameObject.SetActive(open);
            HideLaser();
            if (open)
            {
                _userInteractedSinceOpen = false;
                PositionPanelInFrontOfUser();
                if (refresh)
                    RefreshCurrentView();
                else
                    UpdateListUI();
            }
        }

        private void PositionPanelInFrontOfUser()
        {
            Camera cam = gazeProvider != null && gazeProvider.xrCamera != null ? gazeProvider.xrCamera : Camera.main;
            if (cam == null || browserCanvas == null) return;

            Vector3 forward = cam.transform.forward;
            forward.y = Mathf.Clamp(forward.y, -0.25f, 0.20f);
            if (forward.sqrMagnitude < 0.001f) forward = Vector3.forward;
            forward.Normalize();

            browserCanvas.transform.position = cam.transform.position + forward * panelDistance - Vector3.up * 0.08f;
            browserCanvas.transform.rotation = Quaternion.LookRotation(forward, Vector3.up);
        }

        public void OpenMediaStoreAllVideos()
        {
            _isMediaStoreView = true;
            _currentDirectory = "MediaStore://Videos";
            _entries.Clear();

#if UNITY_ANDROID && !UNITY_EDITOR
            RequestStoragePermission();
            QueryAndroidMediaStoreVideos(_entries);
            MergeFolderVideosIfMissing("/sdcard/Movies", _entries);
            MergeFolderVideosIfMissing("/sdcard/Download", _entries);
            MergeFolderVideosIfMissing("/sdcard/DCIM", _entries);
            MergeFolderVideosIfMissing("/sdcard/Videos", _entries);
            MergeFolderVideosIfMissing(Application.persistentDataPath, _entries);
#else
            string customDir = GetCustomDesktopVideoFolder();
            if (!string.IsNullOrEmpty(customDir))
                MergeFolderVideosIfMissing(customDir, _entries);
            MergeFolderVideosIfMissing(Environment.GetFolderPath(Environment.SpecialFolder.MyVideos), _entries);
            MergeFolderVideosIfMissing(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "Downloads"), _entries);
            MergeFolderVideosIfMissing(Application.streamingAssetsPath, _entries);
#endif
            _entries.Add(new FileEntry
            {
                DisplayName = "内置 4K 模拟 8K 全景西门子星测试图",
                FullPath = "",
                MetaText = "内置",
                IsBuiltInChart = true
            });
            ResetScrollAndRefresh();
        }

        public void OpenDirectory(string dirPath)
        {
            _isMediaStoreView = false;
            _entries.Clear();

            if (string.IsNullOrEmpty(dirPath) || !Directory.Exists(dirPath))
            {
                if (Application.platform == RuntimePlatform.Android)
                    dirPath = "/sdcard";
                else
                {
                    OpenPcDrivesList();
                    return;
                }
            }

            _currentDirectory = dirPath;

            try
            {
                DirectoryInfo parent = Directory.GetParent(dirPath);
                if (parent != null)
                {
                    _entries.Add(new FileEntry
                    {
                        DisplayName = "返回上一级目录",
                        FullPath = parent.FullName,
                        MetaText = "上级",
                        IsDirectory = true,
                        IsParentUp = true
                    });
                }
                else if (Application.platform != RuntimePlatform.Android)
                {
                    _entries.Add(new FileEntry
                    {
                        DisplayName = "返回磁盘与快捷目录",
                        FullPath = "PC://Drives",
                        MetaText = "磁盘",
                        IsDirectory = true,
                        IsParentUp = true
                    });
                }
            }
            catch { }

            try
            {
                string[] dirs = Directory.GetDirectories(dirPath);
                Array.Sort(dirs, StringComparer.OrdinalIgnoreCase);
                foreach (string d in dirs)
                {
                    string name = Path.GetFileName(d);
                    if (string.IsNullOrEmpty(name) || name.StartsWith(".")) continue;
                    _entries.Add(new FileEntry
                    {
                        DisplayName = name,
                        FullPath = d,
                        MetaText = "文件夹",
                        IsDirectory = true
                    });
                }

                string[] files = Directory.GetFiles(dirPath);
                Array.Sort(files, StringComparer.OrdinalIgnoreCase);
                foreach (string f in files)
                {
                    string ext = Path.GetExtension(f);
                    if (!VideoExtensions.Contains(ext)) continue;

                    long bytes = 0;
                    try { bytes = new FileInfo(f).Length; } catch { }
                    _entries.Add(new FileEntry
                    {
                        DisplayName = Path.GetFileName(f),
                        FullPath = f,
                        MetaText = FormatFileSize(bytes),
                        IsDirectory = false
                    });
                }
            }
            catch (Exception ex)
            {
                if (statusHintText != null)
                    statusHintText.text = $"读取目录失败: {ex.Message}";
            }

            _entries.Add(new FileEntry
            {
                DisplayName = "内置全景分辨率测试图",
                FullPath = "",
                MetaText = "内置",
                IsBuiltInChart = true
            });
            ResetScrollAndRefresh();
        }

        public void OpenShortcut(string tag)
        {
            switch (tag)
            {
                case "test":
                    pipeline?.SelectBuiltInTestChart();
                    SetOpen(false);
                    break;
                case "all":
                    OpenMediaStoreAllVideos();
                    break;
                case "movies":
                    OpenDirectory(Application.platform == RuntimePlatform.Android
                        ? "/sdcard/Movies"
                        : Environment.GetFolderPath(Environment.SpecialFolder.MyVideos));
                    break;
                case "download":
                    OpenDirectory(Application.platform == RuntimePlatform.Android
                        ? "/sdcard/Download"
                        : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "Downloads"));
                    break;
                case "dcim":
                    OpenDirectory(Application.platform == RuntimePlatform.Android
                        ? "/sdcard/DCIM"
                        : Application.streamingAssetsPath);
                    break;
                case "root":
                    if (Application.platform == RuntimePlatform.Android)
                        OpenAndroidStartFolder();
                    else
                        OpenPcDrivesList();
                    break;
                case "refresh":
                    RequestStoragePermission();
                    RefreshCurrentView();
                    break;
                case "close":
                    SetOpen(false);
                    break;
            }
        }

        public void RefreshCurrentView()
        {
            if (_isMediaStoreView)
                OpenMediaStoreAllVideos();
            else if (_currentDirectory == "PC://Drives")
                OpenPcDrivesList();
            else if (Application.platform == RuntimePlatform.Android && _currentDirectory == "/sdcard")
                OpenAndroidStartFolder();
            else
                OpenDirectory(_currentDirectory);
        }

        private void OpenPcDrivesList()
        {
            _isMediaStoreView = false;
            _currentDirectory = "PC://Drives";
            _entries.Clear();

            string customDir = GetCustomDesktopVideoFolder();
            if (!string.IsNullOrEmpty(customDir))
            {
                _entries.Add(new FileEntry
                {
                    DisplayName = Path.GetFileName(customDir),
                    FullPath = customDir,
                    MetaText = "自定义目录",
                    IsDirectory = true
                });
            }
            string myVideos = Environment.GetFolderPath(Environment.SpecialFolder.MyVideos);
            if (!string.IsNullOrEmpty(myVideos) && Directory.Exists(myVideos))
            {
                _entries.Add(new FileEntry
                {
                    DisplayName = "Videos",
                    FullPath = myVideos,
                    MetaText = "系统视频",
                    IsDirectory = true
                });
            }
            string downloads = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "Downloads");
            if (!string.IsNullOrEmpty(downloads) && Directory.Exists(downloads))
            {
                _entries.Add(new FileEntry
                {
                    DisplayName = "Downloads",
                    FullPath = downloads,
                    MetaText = "下载目录",
                    IsDirectory = true
                });
            }

            // Pure kernel bitmask query (0 disk I/O -> NEVER freezes on sleeping USB / offline drives!)
            try
            {
                string[] logicalDrives = Environment.GetLogicalDrives();
                Array.Sort(logicalDrives, StringComparer.OrdinalIgnoreCase);
                foreach (string drv in logicalDrives)
                {
                    if (string.IsNullOrEmpty(drv)) continue;
                    _entries.Add(new FileEntry
                    {
                        DisplayName = $"本地磁盘 {drv}",
                        FullPath = drv,
                        MetaText = "磁盘根目录",
                        IsDirectory = true,
                        IsDrive = true
                    });
                }
            }
            catch { }

            _entries.Add(new FileEntry
            {
                DisplayName = "内置全景分辨率测试图",
                FullPath = "",
                MetaText = "内置",
                IsBuiltInChart = true
            });
            ResetScrollAndRefresh();
        }

        private void ResetScrollAndRefresh()
        {
            _selectedIndex = 0;
            _scrollY = 0f;
            _scrollVelocity = 0f;
            UpdateListUI();
        }

        private float GetMaxScrollY()
        {
            float contentH = _entries.Count * RowPitch + 16f;
            return Mathf.Max(0f, contentH - _viewportHeight);
        }

        private void MergeFolderVideosIfMissing(string dirPath, List<FileEntry> target)
        {
            if (string.IsNullOrEmpty(dirPath) || !Directory.Exists(dirPath)) return;

            var existing = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            for (int i = 0; i < target.Count; i++)
                if (!string.IsNullOrEmpty(target[i].FullPath)) existing.Add(target[i].FullPath);

            try
            {
                string[] files = Directory.GetFiles(dirPath);
                Array.Sort(files, StringComparer.OrdinalIgnoreCase);
                foreach (string f in files)
                {
                    if (!VideoExtensions.Contains(Path.GetExtension(f))) continue;
                    if (existing.Contains(f)) continue;

                    long bytes = 0;
                    try { bytes = new FileInfo(f).Length; } catch { }
                    target.Add(new FileEntry
                    {
                        DisplayName = Path.GetFileName(f),
                        FullPath = f,
                        MetaText = $"{FormatFileSize(bytes)}",
                        IsDirectory = false
                    });
                    existing.Add(f);
                }
            }
            catch { }
        }

#if UNITY_ANDROID && !UNITY_EDITOR
        private void QueryAndroidMediaStoreVideos(List<FileEntry> target)
        {
            try
            {
                using (var unityPlayer = new AndroidJavaClass("com.unity3d.player.UnityPlayer"))
                using (var activity = unityPlayer.GetStatic<AndroidJavaObject>("currentActivity"))
                using (var resolver = activity.Call<AndroidJavaObject>("getContentResolver"))
                using (var mediaStoreVideo = new AndroidJavaClass("android.provider.MediaStore$Video$Media"))
                using (var externalUri = mediaStoreVideo.GetStatic<AndroidJavaObject>("EXTERNAL_CONTENT_URI"))
                {
                    string[] projection = { "_id", "_display_name", "_data", "_size", "duration" };
                    using (var cursor = resolver.Call<AndroidJavaObject>("query", externalUri, projection, null, null, "date_modified DESC"))
                    {
                        if (cursor == null) return;
                        int idIdx = cursor.Call<int>("getColumnIndex", "_id");
                        int nameIdx = cursor.Call<int>("getColumnIndex", "_display_name");
                        int dataIdx = cursor.Call<int>("getColumnIndex", "_data");
                        int sizeIdx = cursor.Call<int>("getColumnIndex", "_size");

                        while (cursor.Call<bool>("moveToNext"))
                        {
                            string displayName = nameIdx >= 0 ? cursor.Call<string>("getString", nameIdx) : "Video";
                            string filePath = dataIdx >= 0 ? cursor.Call<string>("getString", dataIdx) : "";
                            long sizeBytes = sizeIdx >= 0 ? cursor.Call<long>("getLong", sizeIdx) : 0;
                            long mediaId = idIdx >= 0 ? cursor.Call<long>("getLong", idIdx) : -1;

                            string playableUrl = (!string.IsNullOrEmpty(filePath) && File.Exists(filePath))
                                ? filePath
                                : (mediaId >= 0 ? $"content://media/external/video/media/{mediaId}" : filePath);
                            if (string.IsNullOrEmpty(playableUrl)) continue;

                            target.Add(new FileEntry
                            {
                                DisplayName = displayName,
                                FullPath = playableUrl,
                                MetaText = FormatFileSize(sizeBytes),
                                IsDirectory = false
                            });
                        }
                    }
                }
            }
            catch (Exception ex)
            {
                Debug.LogWarning($"[FoveatedSR] MediaStore query failed: {ex.Message}");
            }
        }
#endif

        private void Update()
        {
            HandleToggleInput();

            if (!IsOpen)
            {
                HideLaser();
                return;
            }

            // Re-center when real OpenXR head pose updates (e.g. PICO Connect snaps seated height 1.60m -> 0.65m)
            if (_pendingInitialXrPlace)
            {
                if (_userInteractedSinceOpen)
                {
                    _pendingInitialXrPlace = false;
                }
                else
                {
                    _initialPlaceElapsed += Time.unscaledDeltaTime;
                    Camera cam = gazeProvider != null && gazeProvider.xrCamera != null ? gazeProvider.xrCamera : Camera.main;
                    if (cam != null)
                    {
                        float dPos = Vector3.Distance(cam.transform.position, _initialCamPos);
                        float dRot = Quaternion.Angle(cam.transform.rotation, _initialCamRot);
                        if (!_sawRealXrPose && (dPos > 0.05f || dRot > 0.8f))
                        {
                            _sawRealXrPose = true;
                            _initialCamPos = cam.transform.position;
                            _initialCamRot = cam.transform.rotation;
                            PositionPanelInFrontOfUser();
                        }
                        else if (_sawRealXrPose && dPos > 0.12f)
                        {
                            // Follow one more late height-floor snap if it happens inside the startup window
                            _initialCamPos = cam.transform.position;
                            _initialCamRot = cam.transform.rotation;
                            PositionPanelInFrontOfUser();
                        }
                    }
                    if (_initialPlaceElapsed >= 1.2f)
                        _pendingInitialXrPlace = false;
                }
            }

            if (_androidPermissionWasMissing && Time.unscaledTime >= _nextPermissionPollTime)
            {
                _nextPermissionPollTime = Time.unscaledTime + 1.0f;
                try
                {
                    if (Directory.Exists("/sdcard") && Directory.GetDirectories("/sdcard").Length > 0)
                    {
                        _androidPermissionWasMissing = false;
                        OpenDirectory("/sdcard");
                    }
                }
                catch { }
            }

            UpdateRayHoverAndScrolling();
            HandleKeyboardAndThumbstickInput();
            StepInertialScroll();
            LayoutVisibleRowsAndScrollbar();
            RefreshInteractiveColors();

            if (!IsOpen)
            {
                HideLaser();
                return;
            }

            if (Time.unscaledTime >= _nextUiRefreshTime)
            {
                _nextUiRefreshTime = Time.unscaledTime + 0.25f;
                UpdatePlaybackBarUI();
            }
        }

        private void HandleToggleInput()
        {
            bool togglePressed = false;
            if (Keyboard.current != null && (Keyboard.current.mKey.wasPressedThisFrame || Keyboard.current.tabKey.wasPressedThisFrame))
                togglePressed = true;

            var input = XRControllerInput.Instance;
            bool combined = input.LeftPrimaryDown || input.LeftMenuDown;
            if (combined && !_prevToggleBtn)
                togglePressed = true;
            _prevToggleBtn = combined;

            if (togglePressed)
                ToggleOpen();
        }

        private void UpdateRayHoverAndScrolling()
        {
            _hoveredEntryIndex = -1;
            _hoveredNavIdx = -1;
            _hoveredHeaderIdx = -1;

            if (browserCanvas == null || _laserLine == null)
            {
                HideLaser();
                return;
            }

            Camera cam = gazeProvider != null && gazeProvider.xrCamera != null ? gazeProvider.xrCamera : Camera.main;
            bool hasRay = XRControllerInput.Instance.TryGetRightAimRay(cam, out Ray ray);
            Vector3 hitWorld = Vector3.zero;
            bool hitPlane = false;

            if (hasRay)
            {
                Plane canvasPlane = new Plane(-browserCanvas.transform.forward, browserCanvas.transform.position);
                if (canvasPlane.Raycast(ray, out float enter) && enter > 0.1f && enter < 8f)
                {
                    hitWorld = ray.GetPoint(enter);
                    hitPlane = true;
                    if (!_laserLine.gameObject.activeSelf) _laserLine.gameObject.SetActive(true);
                    _laserLine.enabled = true;
                    _laserLine.SetPosition(0, ray.origin);
                    _laserLine.SetPosition(1, hitWorld);

                    var canvasRt = browserCanvas.GetComponent<RectTransform>();
                    Vector3 localCanvasPt = canvasRt.InverseTransformPoint(hitWorld);
                    bool insideCanvas = canvasRt.rect.Contains(new Vector2(localCanvasPt.x, localCanvasPt.y));

                    if (_hitCursorDot != null)
                    {
                        _hitCursorDot.SetActive(insideCanvas);
                        if (insideCanvas)
                            _hitCursorDot.transform.position = hitWorld - ray.direction * 0.01f;
                    }
                }
            }

            if (!hitPlane)
            {
                HideLaser();
            }
            else
            {
                // Hit-test sidebar nav items
                for (int i = 0; i < _navButtons.Count; i++)
                {
                    if (IsInside(_navButtons[i].Rect, hitWorld)) { _hoveredNavIdx = i; break; }
                }
                // Hit-test header buttons
                for (int i = 0; i < _headerButtons.Count; i++)
                {
                    if (IsInside(_headerButtons[i].Rect, hitWorld)) { _hoveredHeaderIdx = i; break; }
                }
                // Hit-test visible rows strictly clipped inside viewport!
                if (_viewportRect != null && IsInside(_viewportRect, hitWorld))
                {
                    for (int i = 0; i < _rowSlots.Count; i++)
                    {
                        var slot = _rowSlots[i];
                        if (!slot.Root.activeSelf || slot.BoundEntryIndex < 0) continue;
                        if (IsInside(slot.Rect, hitWorld))
                        {
                            _hoveredEntryIndex = slot.BoundEntryIndex;
                            break;
                        }
                    }
                }
            }

            // Trigger interaction: Drag-to-scroll list, drag scrollbar, scrub mini-bar, or click buttons!
            var input = XRControllerInput.Instance;
            bool trigger = input.RightTriggerDown;
            bool triggerJustPressed = trigger && !_prevTriggerBtn;
            bool triggerJustReleased = !trigger && _prevTriggerBtn;
            _prevTriggerBtn = trigger;

            if (triggerJustPressed && hitPlane)
            {
                _userInteractedSinceOpen = true;
                if (TryStartOrUpdateBrowserScrub(true, hitWorld))
                {
                    // Scrubbing playback bar
                }
                else if (_scrollbarTrackRect != null && IsInsideExpanded(_scrollbarTrackRect, hitWorld, 18f, 8f) && GetMaxScrollY() > 1f)
                {
                    _isDraggingScrollbar = true;
                    _scrollVelocity = 0f;
                    UpdateScrollbarDrag(hitWorld);
                }
                else if (_hoveredNavIdx >= 0)
                {
                    _navButtons[_hoveredNavIdx].Button.onClick.Invoke();
                }
                else if (_hoveredHeaderIdx >= 0)
                {
                    _headerButtons[_hoveredHeaderIdx].Button.onClick.Invoke();
                }
                else if (_viewportRect != null && IsInside(_viewportRect, hitWorld))
                {
                    // Begin ray drag-to-scroll (if user releases with < 14px movement, it opens the tapped row!)
                    Vector3 vpLocal = _viewportRect.InverseTransformPoint(hitWorld);
                    _isDraggingList = true;
                    _dragMovedBeyondTap = false;
                    _dragStartLocalY = vpLocal.y;
                    _lastDragLocalY = vpLocal.y;
                    _dragStartScrollY = _scrollY;
                    _dragStartEntryIdx = _hoveredEntryIndex;
                    _scrollVelocity = 0f;
                }
            }
            else if (trigger && hitPlane)
            {
                if (_isScrubbingBrowserBar)
                {
                    TryStartOrUpdateBrowserScrub(false, hitWorld);
                }
                else if (_isDraggingScrollbar)
                {
                    UpdateScrollbarDrag(hitWorld);
                }
                else if (_isDraggingList && _viewportRect != null)
                {
                    Vector3 vpLocal = _viewportRect.InverseTransformPoint(hitWorld);
                    float totalDy = vpLocal.y - _dragStartLocalY;
                    if (Mathf.Abs(totalDy) > DragThresholdPx)
                        _dragMovedBeyondTap = true;

                    if (_dragMovedBeyondTap)
                    {
                        // Natural touch-like dragging: dragging ray UP scrolls content DOWN (increases _scrollY)
                        float stepDy = vpLocal.y - _lastDragLocalY;
                        _scrollY = Mathf.Clamp(_dragStartScrollY + totalDy, 0f, GetMaxScrollY());
                        float dt = Mathf.Max(Time.unscaledDeltaTime, 0.004f);
                        _scrollVelocity = Mathf.Lerp(_scrollVelocity, stepDy / dt, 0.45f);
                    }
                    _lastDragLocalY = vpLocal.y;
                }
            }
            else if (triggerJustReleased)
            {
                if (_isDraggingList && !_dragMovedBeyondTap && _dragStartEntryIdx >= 0 && _dragStartEntryIdx < _entries.Count)
                {
                    _selectedIndex = _dragStartEntryIdx;
                    ActivateEntry(_dragStartEntryIdx);
                }
                _isDraggingList = false;
                _isDraggingScrollbar = false;
                _isScrubbingBrowserBar = false;
            }
        }

        private void UpdateScrollbarDrag(Vector3 hitWorld)
        {
            if (_scrollbarTrackRect == null) return;
            Vector3 lp = _scrollbarTrackRect.InverseTransformPoint(hitWorld);
            Rect r = _scrollbarTrackRect.rect;
            // Top of track (yMax) = scroll 0, bottom of track (yMin) = maxScroll
            float t = Mathf.InverseLerp(r.yMax, r.yMin, lp.y);
            _scrollY = Mathf.Clamp01(t) * GetMaxScrollY();
        }

        private void HandleKeyboardAndThumbstickInput()
        {
            float dt = Time.unscaledDeltaTime;

            // Mouse wheel scrolling on PC desktop
            if (Mouse.current != null)
            {
                float wheel = Mouse.current.scroll.ReadValue().y;
                if (Mathf.Abs(wheel) > 0.01f)
                {
                    _scrollY = Mathf.Clamp(_scrollY - wheel * 0.75f, 0f, GetMaxScrollY());
                    _scrollVelocity = 0f;
                }
            }

            if (Keyboard.current != null)
            {
                if (Keyboard.current.upArrowKey.wasPressedThisFrame || Keyboard.current.wKey.wasPressedThisFrame)
                {
                    _userInteractedSinceOpen = true;
                    StepSelection(-1);
                }
                if (Keyboard.current.downArrowKey.wasPressedThisFrame || Keyboard.current.sKey.wasPressedThisFrame)
                    StepSelection(1);
                if (Keyboard.current.pageUpKey.wasPressedThisFrame)
                    _scrollY = Mathf.Clamp(_scrollY - _viewportHeight * 0.85f, 0f, GetMaxScrollY());
                if (Keyboard.current.pageDownKey.wasPressedThisFrame)
                    _scrollY = Mathf.Clamp(_scrollY + _viewportHeight * 0.85f, 0f, GetMaxScrollY());
                if (Keyboard.current.enterKey.wasPressedThisFrame || Keyboard.current.numpadEnterKey.wasPressedThisFrame)
                    ActivateEntry(_selectedIndex);
                if (Keyboard.current.backspaceKey.wasPressedThisFrame || Keyboard.current.escapeKey.wasPressedThisFrame)
                    NavigateBackOrClose();
            }

            // Continuous silky-smooth thumbstick scrolling (both Right & Left sticks work!)
            var input = XRControllerInput.Instance;
            float stickY = Mathf.Abs(input.RightStick.y) > Mathf.Abs(input.LeftStick.y)
                ? input.RightStick.y
                : input.LeftStick.y;
            if (Mathf.Abs(stickY) > 0.16f && !_isDraggingList && !_isDraggingScrollbar)
            {
                float curved = Mathf.Sign(stickY) * Mathf.Pow(Mathf.InverseLerp(0.16f, 1.0f, Mathf.Abs(stickY)), 1.35f);
                // Stick DOWN (negative) scrolls list DOWN (increases _scrollY)
                _scrollY = Mathf.Clamp(_scrollY - curved * 920f * dt, 0f, GetMaxScrollY());
                _scrollVelocity = 0f;
            }

            bool primary = input.RightPrimaryDown;
            bool secondary = input.RightSecondaryDown;
            if (primary && !_prevPrimaryBtn)
            {
                int target = _hoveredEntryIndex >= 0 ? _hoveredEntryIndex : _selectedIndex;
                ActivateEntry(target);
            }
            if (secondary && !_prevSecondaryBtn)
            {
                NavigateBackOrClose();
            }
            _prevPrimaryBtn = primary;
            _prevSecondaryBtn = secondary;
        }

        private void StepSelection(int delta)
        {
            if (_entries.Count == 0) return;
            _selectedIndex = Mathf.Clamp(_selectedIndex + delta, 0, _entries.Count - 1);
            float rowTop = _selectedIndex * RowPitch;
            float rowBot = rowTop + RowHeight;
            if (rowTop < _scrollY) _scrollY = rowTop;
            else if (rowBot > _scrollY + _viewportHeight) _scrollY = rowBot - _viewportHeight;
            _scrollY = Mathf.Clamp(_scrollY, 0f, GetMaxScrollY());
        }

        private void StepInertialScroll()
        {
            if (_isDraggingList || _isDraggingScrollbar) return;
            if (Mathf.Abs(_scrollVelocity) > 1f)
            {
                float dt = Time.unscaledDeltaTime;
                _scrollY += _scrollVelocity * dt;
                float maxS = GetMaxScrollY();
                if (_scrollY < 0f) { _scrollY = 0f; _scrollVelocity = 0f; }
                else if (_scrollY > maxS) { _scrollY = maxS; _scrollVelocity = 0f; }
                else _scrollVelocity *= Mathf.Exp(-6.5f * dt);
            }
            else
            {
                _scrollVelocity = 0f;
            }
        }

        private void LayoutVisibleRowsAndScrollbar()
        {
            if (_viewportRect == null) return;
            _viewportHeight = Mathf.Max(_viewportRect.rect.height, 200f);
            float maxScroll = GetMaxScrollY();
            _scrollY = Mathf.Clamp(_scrollY, 0f, maxScroll);

            int firstVisible = Mathf.Max(0, Mathf.FloorToInt(_scrollY / RowPitch));
            for (int i = 0; i < _rowSlots.Count; i++)
            {
                var slot = _rowSlots[i];
                int entryIdx = firstVisible + i;
                if (entryIdx >= 0 && entryIdx < _entries.Count)
                {
                    if (!slot.Root.activeSelf) slot.Root.SetActive(true);
                    float yTop = -(entryIdx * RowPitch - _scrollY);
                    slot.Rect.anchoredPosition = new Vector2(0f, yTop);

                    if (slot.BoundEntryIndex != entryIdx)
                    {
                        BindRowSlot(slot, entryIdx);
                    }
                }
                else
                {
                    slot.BoundEntryIndex = -1;
                    if (slot.Root.activeSelf) slot.Root.SetActive(false);
                }
            }

            // Update proportional scrollbar thumb
            if (_scrollbarTrackRect != null && _scrollbarThumbRect != null)
            {
                float trackH = Mathf.Max(_scrollbarTrackRect.rect.height, 80f);
                float totalContentH = Mathf.Max(_entries.Count * RowPitch + 16f, _viewportHeight);
                bool needScroll = maxScroll > 2f;
                _scrollbarTrackRect.gameObject.SetActive(needScroll);
                if (needScroll)
                {
                    float thumbH = Mathf.Clamp(trackH * (_viewportHeight / totalContentH), 48f, trackH);
                    float t = _scrollY / maxScroll;
                    _scrollbarThumbRect.sizeDelta = new Vector2(0f, thumbH);
                    _scrollbarThumbRect.anchoredPosition = new Vector2(0f, -t * (trackH - thumbH));
                }
            }
        }

        private void BindRowSlot(RowPoolSlot slot, int entryIdx)
        {
            slot.BoundEntryIndex = entryIdx;
            var e = _entries[entryIdx];

            if (e.IsBuiltInChart)
            {
                slot.BadgeBg.color = SpatialUISkin.BadgeTestBg;
                slot.BadgeLabel.text = "测试";
            }
            else if (e.IsParentUp)
            {
                slot.BadgeBg.color = new Color(1f, 1f, 1f, 0.18f);
                slot.BadgeLabel.text = "上级";
            }
            else if (e.IsDrive)
            {
                slot.BadgeBg.color = SpatialUISkin.BadgeDriveBg;
                slot.BadgeLabel.text = "磁盘";
            }
            else if (e.IsDirectory)
            {
                slot.BadgeBg.color = SpatialUISkin.BadgeFolderBg;
                slot.BadgeLabel.text = "目录";
            }
            else
            {
                slot.BadgeBg.color = SpatialUISkin.BadgeVideoBg;
                slot.BadgeLabel.text = "▶";
            }

            string nameTrimmed = e.DisplayName.Length > 46
                ? e.DisplayName.Substring(0, 43) + "..."
                : e.DisplayName;
            slot.TitleLabel.text = e.IsDirectory || e.IsBuiltInChart ? $"<b>{nameTrimmed}</b>" : nameTrimmed;
            slot.MetaLabel.text = e.MetaText;
        }

        private void RefreshInteractiveColors()
        {
            // Sidebar navigation pills (Active = crisp luminous white pill with dark ink text!)
            for (int i = 0; i < _navButtons.Count; i++)
            {
                var n = _navButtons[i];
                bool active = n.IsActive != null && n.IsActive();
                bool hovered = (i == _hoveredNavIdx);
                n.Bg.color = active
                    ? (hovered ? SpatialUISkin.ToggleOnHover : SpatialUISkin.ToggleOn)
                    : (hovered ? SpatialUISkin.PillHover : SpatialUISkin.GhostIdle);
                n.Label.color = active ? SpatialUISkin.ToggleOnText : SpatialUISkin.TextPrimary;
            }

            // Header action pills
            for (int i = 0; i < _headerButtons.Count; i++)
            {
                var h = _headerButtons[i];
                bool hovered = (i == _hoveredHeaderIdx);
                bool isClose = h.Tag == "close";
                h.Bg.color = isClose
                    ? (hovered ? SpatialUISkin.DestructiveHover : SpatialUISkin.DestructiveIdle)
                    : (hovered ? SpatialUISkin.PillHover : SpatialUISkin.PillIdle);
            }

            // Scrollable row slots
            for (int i = 0; i < _rowSlots.Count; i++)
            {
                var slot = _rowSlots[i];
                if (!slot.Root.activeSelf || slot.BoundEntryIndex < 0) continue;
                bool hovered = (slot.BoundEntryIndex == _hoveredEntryIndex);
                bool selected = (slot.BoundEntryIndex == _selectedIndex && _hoveredEntryIndex < 0);
                slot.Bg.color = hovered ? RowHoverColor : (selected ? new Color(1f, 1f, 1f, 0.14f) : RowNormalColor);
            }

            if (_scrollbarThumbGraphic != null)
            {
                _scrollbarThumbGraphic.color = _isDraggingScrollbar
                    ? Color.white
                    : new Color(1f, 1f, 1f, 0.68f);
            }
        }

        private void UpdateListUI()
        {
            if (headerPathText != null)
            {
                string title = _isMediaStoreView
                    ? "全部视频"
                    : (_currentDirectory == "PC://Drives"
                        ? "快捷目录与本地磁盘"
                        : ShortenPathForHeader(_currentDirectory));
                headerPathText.text = $"<b>{title}</b>";
            }

            if (_countPillText != null)
                _countPillText.text = $"{_entries.Count} 项";

            // Force re-bind of all pooled row slots
            for (int i = 0; i < _rowSlots.Count; i++)
                _rowSlots[i].BoundEntryIndex = -1;

            LayoutVisibleRowsAndScrollbar();
            RefreshInteractiveColors();
            UpdatePlaybackBarUI();
        }

        private static string ShortenPathForHeader(string path)
        {
            if (string.IsNullOrEmpty(path)) return "视频片库";
            if (path.Length <= 42) return path;
            return "..." + path.Substring(path.Length - 39);
        }

        private void ActivateEntry(int entryIdx)
        {
            if (entryIdx < 0 || entryIdx >= _entries.Count) return;
            FileEntry entry = _entries[entryIdx];

            if (entry.IsBuiltInChart)
            {
                pipeline?.SelectBuiltInTestChart();
                SetOpen(false);
            }
            else if (entry.IsDirectory)
            {
                if (entry.FullPath == "PC://Drives")
                    OpenPcDrivesList();
                else if (entry.FullPath == "MediaStore://Videos")
                    OpenMediaStoreAllVideos();
                else
                    OpenDirectory(entry.FullPath);
            }
            else
            {
                pipeline?.LoadAndPlayVideo(entry.FullPath, entry.DisplayName, autoDetectLayout: true);
                SetOpen(false);
            }
        }

        private void NavigateBackOrClose()
        {
            if (!_isMediaStoreView && _currentDirectory != "PC://Drives")
            {
                try
                {
                    DirectoryInfo parent = Directory.GetParent(_currentDirectory);
                    if (parent != null && _currentDirectory != "/sdcard")
                    {
                        OpenDirectory(parent.FullName);
                        return;
                    }
                    if (parent == null && Application.platform != RuntimePlatform.Android)
                    {
                        OpenPcDrivesList();
                        return;
                    }
                }
                catch { }
            }
            SetOpen(false);
        }

        private bool TryStartOrUpdateBrowserScrub(bool isInitialPress, Vector3 hitWorld)
        {
            if (playbackTrackRect == null || !playbackTrackRect.gameObject.activeInHierarchy || pipeline == null || !pipeline.IsPlayingVideo)
                return false;

            if (isInitialPress && !IsInsideExpanded(playbackTrackRect, hitWorld, 16f, 22f))
                return false;

            _isScrubbingBrowserBar = true;
            Vector3 lp = playbackTrackRect.InverseTransformPoint(hitWorld);
            Rect r = playbackTrackRect.rect;
            float t = Mathf.InverseLerp(r.xMin, r.xMax, lp.x);
            pipeline.SeekNormalized(t);
            return true;
        }

        private void UpdatePlaybackBarUI()
        {
            if (pipeline == null) return;

            bool hasVideo = pipeline.IsPlayingVideo;
            if (playbackTrackRect != null)
                playbackTrackRect.gameObject.SetActive(hasVideo);
            if (statusHintText != null)
                statusHintText.gameObject.SetActive(!hasVideo);

            if (playbackInfoText != null)
            {
                if (!pipeline.HasSelectedMedia)
                {
                    playbackInfoText.text = "请选择任意文件夹或视频文件开始播放";
                }
                else
                {
                    string state = hasVideo ? (pipeline.IsVideoPaused ? "已暂停" : "播放中") : "测试图";
                    string layoutLabel = pipeline.videoLayout switch
                    {
                        PanoramicVideoLayout.Stereo180_SBS => "VR180 3D",
                        PanoramicVideoLayout.Stereo360_OverUnder => "360° 3D",
                        _ => "360° 2D"
                    };
                    playbackInfoText.text =
                        $"正在播放: <b>{pipeline.ActiveMediaLabel}</b>  ·  {state}  ·  {FormatTime(pipeline.VideoCurrentTime)} / {FormatTime(pipeline.VideoDuration)}  ·  {layoutLabel}";
                }
            }

            if (hasVideo && _playbackFillGraphic != null)
            {
                float progress = pipeline.VideoDuration > 0.01
                    ? Mathf.Clamp01((float)(pipeline.VideoCurrentTime / pipeline.VideoDuration))
                    : 0f;
                var rt = _playbackFillGraphic.rectTransform;
                rt.anchorMax = new Vector2(progress, 1f);
                if (playbackKnobRect != null)
                {
                    playbackKnobRect.anchorMin = new Vector2(progress, 0.5f);
                    playbackKnobRect.anchorMax = new Vector2(progress, 0.5f);
                    playbackKnobRect.anchoredPosition = Vector2.zero;
                }
            }
        }

        private static bool IsInside(RectTransform rt, Vector3 worldPt)
        {
            if (rt == null || !rt.gameObject.activeInHierarchy) return false;
            Vector3 lp = rt.InverseTransformPoint(worldPt);
            return rt.rect.Contains(new Vector2(lp.x, lp.y));
        }

        private static bool IsInsideExpanded(RectTransform rt, Vector3 worldPt, float padX, float padY)
        {
            if (rt == null || !rt.gameObject.activeInHierarchy) return false;
            Vector3 lp = rt.InverseTransformPoint(worldPt);
            Rect r = rt.rect;
            return lp.x >= r.xMin - padX && lp.x <= r.xMax + padX && lp.y >= r.yMin - padY && lp.y <= r.yMax + padY;
        }

        private static string FormatFileSize(long bytes)
        {
            if (bytes <= 0) return "—";
            if (bytes >= 1024L * 1024L * 1024L) return $"{bytes / (1024.0 * 1024.0 * 1024.0):F2} GB";
            if (bytes >= 1024L * 1024L) return $"{bytes / (1024.0 * 1024.0):F1} MB";
            return $"{bytes / 1024.0:F0} KB";
        }

        private static string FormatTime(double seconds)
        {
            if (seconds <= 0.0 || double.IsNaN(seconds)) return "00:00";
            int total = (int)seconds;
            int mins = total / 60;
            int secs = total % 60;
            return $"{mins:D2}:{secs:D2}";
        }
    }
}
