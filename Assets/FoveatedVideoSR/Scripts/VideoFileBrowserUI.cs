using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.UI;
#if UNITY_ANDROID && !UNITY_EDITOR
using UnityEngine.Android;
#endif

namespace PicoFoveatedSR
{
    public enum BrowserViewMode
    {
        List = 0,
        Grid = 1
    }

    public enum BrowserSortField
    {
        Name = 0,
        Time = 1,
        Size = 2
    }

    /// <summary>
    /// Minimalist Light-First Spatial Glass File Browser for PCVR & Android:
    ///   - Alabaster porcelain frosted glass split-pane (optional Dark Obsidian theme toggle)
    ///   - Dual-mode virtualized viewport: List view & 3-column Grid view
    ///   - Sort by Name / Modified Time / File Size with Asc/Desc direction toggle
    ///   - Hot-plug resilient Favorite Folders (auto drive-letter rebind on Windows via Volume Serial,
    ///     graceful offline state & unpin on disconnected USB drives / SD cards)
    ///   - Pixel-smooth inertial scrolling via ray trigger-drag, draggable scrollbar, thumbstick & mouse wheel
    ///   - Zero main-thread blocking disk I/O
    /// </summary>
    public class VideoFileBrowserUI : MonoBehaviour
    {
        public struct FileEntry
        {
            public string DisplayName;
            public string FullPath;
            public string MetaText;
            public string SubMetaText;
            public long FileSizeBytes;
            public long LastWriteUtcTicks;
            public bool IsDirectory;
            public bool IsDrive;
            public bool IsRemovableDrive;
            public bool IsParentUp;
            public bool IsBuiltInChart;
            public bool IsFavoriteItem;
            public string FavoriteId;
            public bool IsOffline;
        }

        private class UIButtonEntry
        {
            public string Tag;
            public Button Button;
            public SpatialGlassRect Bg;
            public Text Label;
            public Image Icon;
            public RectTransform Rect;
            public Func<bool> IsActive;
            public bool IsDestructive;
        }

        private class ItemSlot
        {
            public GameObject Root;
            public RectTransform Rect;
            public SpatialGlassRect Bg;
            public RectTransform IconRect;
            public Image IconImage;
            public RectTransform TitleRect;
            public Text TitleLabel;
            public RectTransform MetaRect;
            public Text MetaLabel;
            public RectTransform StarRect;
            public SpatialGlassRect StarBg;
            public Text StarLabel;
            public Button Button;
            public int BoundEntryIndex = -1;
            public BrowserViewMode AppliedMode = (BrowserViewMode)(-1);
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

        // Layout metrics (crisp airy proportions)
        private const float WindowWidth = 1380f;
        private const float WindowHeight = 860f;
        private const float SidebarWidth = 268f;

        private const float ListCardHeight = 62f;
        private const float ListGapY = 8f;
        private const float ListPitchY = ListCardHeight + ListGapY;

        private const int GridColumns = 4;
        private const float GridGapX = 16f;
        private const float GridGapY = 14f;
        private const float GridCardHeight = 190f;
        private const float GridPitchY = GridCardHeight + GridGapY;

        private const float DragThresholdPx = 14f;

        private const string PrefViewMode = "PicoFoveatedSR.Browser.ViewMode";
        private const string PrefSortField = "PicoFoveatedSR.Browser.SortField";
        private const string PrefSortAsc = "PicoFoveatedSR.Browser.SortAsc";

        private const string VirtualDrivesPath = "PC://Drives";
        private const string VirtualFavoritesPath = "Favorites://All";
        private const string VirtualMediaStorePath = "MediaStore://Videos";

        private readonly List<FileEntry> _entries = new List<FileEntry>();
        private readonly List<ItemSlot> _itemSlots = new List<ItemSlot>();
        private readonly List<UIButtonEntry> _navButtons = new List<UIButtonEntry>();
        private readonly List<UIButtonEntry> _headerButtons = new List<UIButtonEntry>();
        private readonly List<UIButtonEntry> _toolbarButtons = new List<UIButtonEntry>();

        private FavoriteFolderStore _favStore;
        private BrowserViewMode _viewMode = BrowserViewMode.List;
        private BrowserSortField _sortField = BrowserSortField.Name;
        private bool _sortAscending = true;

        // Cached visuals for instant theme switching
        private SpatialGlassRect _shellBg;
        private SpatialGlassRect _sidebarBg;
        private SpatialGlassRect _miniBarBg;
        private SpatialGlassRect _sortGroupBg;
        private SpatialGlassRect _viewGroupBg;
        private SpatialGlassRect _scrollbarTrackBg;
        private SpatialGlassRect _scrollbarThumbBg;
        private SpatialGlassRect _playbackTrackBg;
        private SpatialGlassRect _playbackFillBg;
        private SpatialGlassRect _playbackKnobBg;
        private Image _headerDividerImg;
        private Image _sidebarDividerImg;

        private Text _brandTitleText;
        private Text _brandSubText;
        private Text _sectionLocText;
        private Text _tipText;
        private Text _countPillText;
        private Text _navFavLabel;
        private Image _hdrThemeIcon;
        private Text _hdrFavLabel;
        private Text _sortDirLabel;
        private RectTransform _hdrFavRect;
        private RectTransform _headerPathRect;

        private RectTransform _viewportRect;
        private RectTransform _scrollbarTrackRect;
        private RectTransform _scrollbarThumbRect;
        private GameObject _miniPlayerBarObj;
        private CanvasGroup _canvasGroup;

        private string _currentDirectory = "";
        private bool _isMediaStoreView;
        private bool _isFavoritesView;
        private int _selectedIndex;

        // Temporary toast / status banner
        private string _toastText = "";
        private float _toastUntilTime;

        // Smooth pixel scrolling + inertia state
        private float _scrollY;
        private float _scrollVelocity;
        private float _viewportHeight = 584f;
        private float _viewportWidth = 1020f;

        // Drag / Scrollbar / Hover state
        private bool _isDraggingList;
        private bool _dragMovedBeyondTap;
        private float _dragStartLocalY;
        private float _dragStartScrollY;
        private float _lastDragLocalY;
        private int _dragStartEntryIdx = -1;
        private bool _dragStartedOnStar;
        private bool _isDraggingScrollbar;
        private bool _isScrubbingBrowserBar;

        private int _hoveredEntryIndex = -1;
        private bool _hoveredStar;
        private int _hoveredNavIdx = -1;
        private int _hoveredHeaderIdx = -1;
        private int _hoveredToolbarIdx = -1;

        // Hot-plug drive monitoring (zero I/O bitmask)
        private string _lastDriveSignature = "";
        private float _nextDrivePollTime;
        private List<MountedVolumeInfo> _cachedVolumes = new List<MountedVolumeInfo>();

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

        private void Awake()
        {
            if (pipeline == null)
                pipeline = FindFirstObjectByType<FoveatedVideoSRPipeline>();
            if (gazeProvider == null)
                gazeProvider = FindFirstObjectByType<EyeGazeProvider>();

            LoadPreferences();
            _favStore = new FavoriteFolderStore();
            SpatialUISkin.OnThemeChanged += HandleThemeChanged;

            RequestStoragePermission();
            RebuildModernSpatialBrowser();
            CreateLaserPointer();
        }

        private void OnDestroy()
        {
            SpatialUISkin.OnThemeChanged -= HandleThemeChanged;
            if (_laserLine != null) Destroy(_laserLine.gameObject);
            if (_hitCursorDot != null) Destroy(_hitCursorDot);
        }

        private void LoadPreferences()
        {
            _viewMode = (BrowserViewMode)Mathf.Clamp(PlayerPrefs.GetInt(PrefViewMode, 0), 0, 1);
            _sortField = (BrowserSortField)Mathf.Clamp(PlayerPrefs.GetInt(PrefSortField, 0), 0, 2);
            _sortAscending = PlayerPrefs.GetInt(PrefSortAsc, 1) != 0;
        }

        private void SavePreferences()
        {
            PlayerPrefs.SetInt(PrefViewMode, (int)_viewMode);
            PlayerPrefs.SetInt(PrefSortField, (int)_sortField);
            PlayerPrefs.SetInt(PrefSortAsc, _sortAscending ? 1 : 0);
            PlayerPrefs.Save();
        }

        private Font GetRuntimeFont() => UIFontHelper.GetCjkFont(26);

        private void HandleThemeChanged()
        {
            ApplyThemeColors();
            UpdateLaserColors();
        }

        private void RebuildModernSpatialBrowser()
        {
            if (browserCanvas == null)
                browserCanvas = GetComponentInChildren<Canvas>(true);
            if (browserCanvas == null)
                return;

            SpatialUISkin.EnsureCanvasShaderChannels(browserCanvas);
            Transform root = browserCanvas.transform;

            for (int i = root.childCount - 1; i >= 0; i--)
                Destroy(root.GetChild(i).gameObject);

            _itemSlots.Clear();
            _navButtons.Clear();
            _headerButtons.Clear();
            _toolbarButtons.Clear();
            shortcutButtons = null;

            var canvasRt = browserCanvas.GetComponent<RectTransform>();
            canvasRt.sizeDelta = new Vector2(WindowWidth, WindowHeight);
            canvasRt.localScale = Vector3.one * 0.00110f;

            _canvasGroup = browserCanvas.GetComponent<CanvasGroup>();
            if (_canvasGroup == null) _canvasGroup = browserCanvas.gameObject.AddComponent<CanvasGroup>();
            _canvasGroup.alpha = 1f;

            Font font = GetRuntimeFont();

            // 1. Main Alabaster Frosted Glass Shell
            var bgObj = new GameObject("SpatialBrowserShell");
            bgObj.transform.SetParent(root, false);
            StretchFull(bgObj.AddComponent<RectTransform>());
            _shellBg = SpatialUISkin.AddGlassCard(bgObj, SpatialUISkin.GlassWindowSurface, radiusPx: 36f, borderPx: 1.5f, rimAlpha: 0.36f, topSheen: 0.16f);

            // 2. Left Soft Stone Sidebar Rail
            var sideObj = new GameObject("SidebarRail");
            sideObj.transform.SetParent(root, false);
            var sideRt = sideObj.AddComponent<RectTransform>();
            sideRt.anchorMin = new Vector2(0f, 0f);
            sideRt.anchorMax = new Vector2(0f, 1f);
            sideRt.pivot = new Vector2(0f, 0.5f);
            sideRt.offsetMin = new Vector2(18f, 18f);
            sideRt.offsetMax = new Vector2(18f + SidebarWidth, -18f);
            _sidebarBg = SpatialUISkin.AddGlassCard(sideObj, SpatialUISkin.GlassSidebarSurface, radiusPx: 26f, borderPx: 1.1f, rimAlpha: 0.20f, topSheen: 0.10f);

            _brandTitleText = CreateText("BrandTitle", sideObj.transform, font, 27, TextAnchor.MiddleLeft,
                "<b>视频片库</b>", SpatialUISkin.TextPrimary);
            var brandRt = _brandTitleText.GetComponent<RectTransform>();
            brandRt.anchorMin = new Vector2(0f, 1f);
            brandRt.anchorMax = new Vector2(1f, 1f);
            brandRt.pivot = new Vector2(0.5f, 1f);
            brandRt.anchoredPosition = new Vector2(0f, -22f);
            brandRt.sizeDelta = new Vector2(-40f, 40f);

            _brandSubText = CreateText("BrandSub", sideObj.transform, font, 15, TextAnchor.MiddleLeft,
                Application.platform == RuntimePlatform.Android ? "PICO Space Pro · NPU" : "PCVR · RTX TensorRT",
                SpatialUISkin.TextSecondary);
            var subRt = _brandSubText.GetComponent<RectTransform>();
            subRt.anchorMin = new Vector2(0f, 1f);
            subRt.anchorMax = new Vector2(1f, 1f);
            subRt.pivot = new Vector2(0.5f, 1f);
            subRt.anchoredPosition = new Vector2(0f, -60f);
            subRt.sizeDelta = new Vector2(-40f, 24f);

            _sectionLocText = CreateText("SectionLoc", sideObj.transform, font, 14, TextAnchor.MiddleLeft,
                "位置", SpatialUISkin.TextSecondary);
            var locRt = _sectionLocText.GetComponent<RectTransform>();
            locRt.anchorMin = new Vector2(0f, 1f);
            locRt.anchorMax = new Vector2(1f, 1f);
            locRt.pivot = new Vector2(0.5f, 1f);
            locRt.anchoredPosition = new Vector2(0f, -104f);
            locRt.sizeDelta = new Vector2(-44f, 22f);

            float navY = -134f;
            const float navStep = 56f;
            if (Application.platform == RuntimePlatform.Android)
            {
                AddSidebarNavItem(sideObj.transform, font, "root", "存储目录", navY,
                    () => !_isMediaStoreView && !_isFavoritesView && _currentDirectory == "/sdcard");
                navY -= navStep;
                var favEntry = AddSidebarNavItem(sideObj.transform, font, "favorites", "★ 收藏夹", navY, () => _isFavoritesView);
                _navFavLabel = favEntry.Label;
                navY -= navStep;
                AddSidebarNavItem(sideObj.transform, font, "all", "全部视频", navY, () => _isMediaStoreView);
                navY -= navStep;
                AddSidebarNavItem(sideObj.transform, font, "movies", "Movies", navY, () => !_isMediaStoreView && !_isFavoritesView && _currentDirectory.EndsWith("/Movies"));
                navY -= navStep;
                AddSidebarNavItem(sideObj.transform, font, "download", "Download", navY, () => !_isMediaStoreView && !_isFavoritesView && _currentDirectory.EndsWith("/Download"));
                navY -= navStep;
                AddSidebarNavItem(sideObj.transform, font, "dcim", "DCIM 相册", navY, () => !_isMediaStoreView && !_isFavoritesView && _currentDirectory.EndsWith("/DCIM"));
            }
            else
            {
                AddSidebarNavItem(sideObj.transform, font, "root", "快捷与磁盘", navY,
                    () => !_isMediaStoreView && !_isFavoritesView && _currentDirectory == VirtualDrivesPath);
                navY -= navStep;
                var favEntry = AddSidebarNavItem(sideObj.transform, font, "favorites", "★ 收藏夹", navY, () => _isFavoritesView);
                _navFavLabel = favEntry.Label;
                navY -= navStep;
                AddSidebarNavItem(sideObj.transform, font, "all", "全部视频", navY, () => _isMediaStoreView);
                navY -= navStep;
                AddSidebarNavItem(sideObj.transform, font, "movies", "Videos", navY,
                    () => !_isMediaStoreView && !_isFavoritesView && string.Equals(_currentDirectory, Environment.GetFolderPath(Environment.SpecialFolder.MyVideos), StringComparison.OrdinalIgnoreCase));
                navY -= navStep;
                AddSidebarNavItem(sideObj.transform, font, "download", "Downloads", navY,
                    () => !_isMediaStoreView && !_isFavoritesView && _currentDirectory.EndsWith("Downloads", StringComparison.OrdinalIgnoreCase));
            }

            // Sidebar bottom divider + utility button
            var sDivObj = new GameObject("SidebarDivider");
            sDivObj.transform.SetParent(sideObj.transform, false);
            _sidebarDividerImg = sDivObj.AddComponent<Image>();
            _sidebarDividerImg.color = SpatialUISkin.DividerColor;
            var sDivRt = sDivObj.GetComponent<RectTransform>();
            sDivRt.anchorMin = new Vector2(0f, 0f);
            sDivRt.anchorMax = new Vector2(1f, 0f);
            sDivRt.offsetMin = new Vector2(20f, 150f);
            sDivRt.offsetMax = new Vector2(-20f, 151.2f);

            AddSidebarNavItem(sideObj.transform, font, "test", "内置测试图", 0f, () => false, anchorBottom: true, yFromBottom: 86f);

            _tipText = CreateText("ScrollTip", sideObj.transform, font, 14, TextAnchor.LowerLeft,
                "拖拽滚动 · 摇杆上下滚动\nB 返回上级 · ★ 收藏目录",
                SpatialUISkin.TextSecondary);
            _tipText.lineSpacing = 1.38f;
            var tipRt = _tipText.GetComponent<RectTransform>();
            tipRt.anchorMin = new Vector2(0f, 0f);
            tipRt.anchorMax = new Vector2(1f, 0f);
            tipRt.pivot = new Vector2(0.5f, 0f);
            tipRt.anchoredPosition = new Vector2(0f, 20f);
            tipRt.sizeDelta = new Vector2(-40f, 52f);

            // 3. Right Content Pane
            float contentLeft = 18f + SidebarWidth + 24f;
            float contentRight = 24f;

            // 3a. Header Row 1 (Back + Breadcrumb Path + Favorite Current + Refresh + Close)
            var headerObj = new GameObject("ContentHeader");
            headerObj.transform.SetParent(root, false);
            var hRt = headerObj.AddComponent<RectTransform>();
            hRt.anchorMin = new Vector2(0f, 1f);
            hRt.anchorMax = new Vector2(1f, 1f);
            hRt.pivot = new Vector2(0.5f, 1f);
            hRt.offsetMin = new Vector2(contentLeft, -76f);
            hRt.offsetMax = new Vector2(-contentRight, -20f);

            AddHeaderActionButton(headerObj.transform, font, "back", "← 返回", new Vector2(0f, -6f), new Vector2(96f, 44f),
                isCircle: false, isDestructive: false, anchorRight: false);

            headerPathText = CreateText("HeaderPathText", headerObj.transform, font, 24, TextAnchor.MiddleLeft,
                "<b>快捷目录与本地磁盘</b>", SpatialUISkin.TextPrimary);
            headerPathText.resizeTextForBestFit = true;
            headerPathText.resizeTextMinSize = 16;
            headerPathText.resizeTextMaxSize = 24;
            headerPathText.verticalOverflow = VerticalWrapMode.Truncate;
            _headerPathRect = headerPathText.GetComponent<RectTransform>();
            _headerPathRect.anchorMin = new Vector2(0f, 0f);
            _headerPathRect.anchorMax = new Vector2(1f, 1f);
            _headerPathRect.offsetMin = new Vector2(112f, 2f);
            _headerPathRect.offsetMax = new Vector2(-296f, -2f);

            var hdrFav = AddHeaderActionButton(headerObj.transform, font, "fav_current", "☆ 收藏", new Vector2(-164f, -6f), new Vector2(118f, 44f),
                isCircle: false, isDestructive: false, anchorRight: true, isActive: () => IsRealBrowsableDirectory(_currentDirectory) && _favStore.IsFavorited(_currentDirectory));
            _hdrFavLabel = hdrFav.Label;
            _hdrFavRect = hdrFav.Rect;

            var hdrTheme = AddHeaderActionButton(headerObj.transform, font, "theme", "", new Vector2(-108f, -6f), new Vector2(44f, 44f),
                isCircle: true, isDestructive: false, anchorRight: true);
            _hdrThemeIcon = AttachCenterIcon(hdrTheme.Rect, 24f, GetThemeIconSprite(), GetThemeIconTint());
            hdrTheme.Icon = _hdrThemeIcon;

            AddHeaderActionButton(headerObj.transform, font, "refresh", "↻", new Vector2(-54f, -6f), new Vector2(44f, 44f),
                isCircle: true, isDestructive: false, anchorRight: true);
            AddHeaderActionButton(headerObj.transform, font, "close", "×", new Vector2(0f, -6f), new Vector2(44f, 44f),
                isCircle: true, isDestructive: true, anchorRight: true);

            // 3b. Header Row 2 (Utility Toolbar: Count + Sort Segmented Pills + Asc/Desc + List/Grid Segmented Pills)
            var toolbarObj = new GameObject("ContentToolbar");
            toolbarObj.transform.SetParent(root, false);
            var tbRt = toolbarObj.AddComponent<RectTransform>();
            tbRt.anchorMin = new Vector2(0f, 1f);
            tbRt.anchorMax = new Vector2(1f, 1f);
            tbRt.pivot = new Vector2(0.5f, 1f);
            tbRt.offsetMin = new Vector2(contentLeft, -124f);
            tbRt.offsetMax = new Vector2(-contentRight, -80f);

            _countPillText = CreateText("CountTxt", toolbarObj.transform, font, 16, TextAnchor.MiddleLeft,
                "0 项", SpatialUISkin.TextSecondary);
            var cntRt = _countPillText.GetComponent<RectTransform>();
            cntRt.anchorMin = new Vector2(0f, 0f);
            cntRt.anchorMax = new Vector2(0.32f, 1f);
            cntRt.offsetMin = new Vector2(4f, 0f);
            cntRt.offsetMax = Vector2.zero;

            // Segmented Sort Track (anchored right)
            var sortTrackObj = new GameObject("SortSegmented");
            sortTrackObj.transform.SetParent(toolbarObj.transform, false);
            var stRt = sortTrackObj.AddComponent<RectTransform>();
            stRt.anchorMin = new Vector2(1f, 0.5f);
            stRt.anchorMax = new Vector2(1f, 0.5f);
            stRt.pivot = new Vector2(1f, 0.5f);
            stRt.anchoredPosition = new Vector2(-248f, 0f);
            stRt.sizeDelta = new Vector2(228f, 38f);
            _sortGroupBg = SpatialUISkin.AddPill(sortTrackObj, SpatialUISkin.SegmentedTrackBg, bordered: false);

            AddToolbarButton(sortTrackObj.transform, font, "sort_name", "名称", new Vector2(4f, 3f), new Vector2(72f, 32f),
                () => _sortField == BrowserSortField.Name);
            AddToolbarButton(sortTrackObj.transform, font, "sort_time", "时间", new Vector2(78f, 3f), new Vector2(72f, 32f),
                () => _sortField == BrowserSortField.Time);
            AddToolbarButton(sortTrackObj.transform, font, "sort_size", "大小", new Vector2(152f, 3f), new Vector2(72f, 32f),
                () => _sortField == BrowserSortField.Size);

            // Sort Direction Pill
            var dirBtn = AddToolbarAnchoredRight(toolbarObj.transform, font, "sort_dir", GetSortDirText(), new Vector2(-152f, 0f), new Vector2(86f, 38f));
            _sortDirLabel = dirBtn.Label;

            // Segmented View Mode Track (far right)
            var viewTrackObj = new GameObject("ViewSegmented");
            viewTrackObj.transform.SetParent(toolbarObj.transform, false);
            var vtRt = viewTrackObj.AddComponent<RectTransform>();
            vtRt.anchorMin = new Vector2(1f, 0.5f);
            vtRt.anchorMax = new Vector2(1f, 0.5f);
            vtRt.pivot = new Vector2(1f, 0.5f);
            vtRt.anchoredPosition = new Vector2(0f, 0f);
            vtRt.sizeDelta = new Vector2(142f, 38f);
            _viewGroupBg = SpatialUISkin.AddPill(viewTrackObj, SpatialUISkin.SegmentedTrackBg, bordered: false);

            AddToolbarButton(viewTrackObj.transform, font, "view_list", "列表", new Vector2(4f, 3f), new Vector2(66f, 32f),
                () => _viewMode == BrowserViewMode.List);
            AddToolbarButton(viewTrackObj.transform, font, "view_grid", "宫格", new Vector2(72f, 3f), new Vector2(66f, 32f),
                () => _viewMode == BrowserViewMode.Grid);

            // Hairline divider
            var divObj = new GameObject("HeaderDivider");
            divObj.transform.SetParent(root, false);
            _headerDividerImg = divObj.AddComponent<Image>();
            _headerDividerImg.color = SpatialUISkin.DividerColor;
            var divRt = divObj.GetComponent<RectTransform>();
            divRt.anchorMin = new Vector2(0f, 1f);
            divRt.anchorMax = new Vector2(1f, 1f);
            divRt.offsetMin = new Vector2(contentLeft, -133f);
            divRt.offsetMax = new Vector2(-contentRight, -131.8f);

            // 3c. Smooth Scrollable Virtualized Viewport (supports List + 3-col Grid!)
            var vpObj = new GameObject("ScrollViewport");
            vpObj.transform.SetParent(root, false);
            _viewportRect = vpObj.AddComponent<RectTransform>();
            _viewportRect.anchorMin = new Vector2(0f, 0f);
            _viewportRect.anchorMax = new Vector2(1f, 1f);
            _viewportRect.offsetMin = new Vector2(contentLeft, 102f);
            _viewportRect.offsetMax = new Vector2(-contentRight - 22f, -144f);
            vpObj.AddComponent<RectMask2D>();
            listContainer = _viewportRect;

            _viewportWidth = WindowWidth - contentLeft - contentRight - 22f;
            _viewportHeight = WindowHeight - 144f - 102f; // 614px

            const int poolCount = 28;
            for (int i = 0; i < poolCount; i++)
                _itemSlots.Add(CreateItemSlot(_viewportRect, font, i));

            // 3d. Slim Draggable Scrollbar
            var sbTrackObj = new GameObject("ScrollbarTrack");
            sbTrackObj.transform.SetParent(root, false);
            _scrollbarTrackRect = sbTrackObj.AddComponent<RectTransform>();
            _scrollbarTrackRect.anchorMin = new Vector2(1f, 0f);
            _scrollbarTrackRect.anchorMax = new Vector2(1f, 1f);
            _scrollbarTrackRect.pivot = new Vector2(1f, 0.5f);
            _scrollbarTrackRect.offsetMin = new Vector2(-contentRight - 10f, 106f);
            _scrollbarTrackRect.offsetMax = new Vector2(-contentRight - 1f, -148f);
            _scrollbarTrackBg = SpatialUISkin.AddPill(sbTrackObj, SpatialUISkin.ScrollbarTrack, bordered: false);

            var sbThumbObj = new GameObject("ScrollbarThumb");
            sbThumbObj.transform.SetParent(sbTrackObj.transform, false);
            _scrollbarThumbRect = sbThumbObj.AddComponent<RectTransform>();
            _scrollbarThumbRect.anchorMin = new Vector2(0f, 1f);
            _scrollbarThumbRect.anchorMax = new Vector2(1f, 1f);
            _scrollbarThumbRect.pivot = new Vector2(0.5f, 1f);
            _scrollbarThumbRect.anchoredPosition = Vector2.zero;
            _scrollbarThumbRect.sizeDelta = new Vector2(0f, 120f);
            _scrollbarThumbBg = SpatialUISkin.AddPill(sbThumbObj, SpatialUISkin.ScrollbarThumb, bordered: false);

            // 3e. Bottom Status / Mini-Player Bar
            _miniPlayerBarObj = new GameObject("BottomBar");
            _miniPlayerBarObj.transform.SetParent(root, false);
            var pbRt = _miniPlayerBarObj.AddComponent<RectTransform>();
            pbRt.anchorMin = new Vector2(0f, 0f);
            pbRt.anchorMax = new Vector2(1f, 0f);
            pbRt.pivot = new Vector2(0.5f, 0f);
            pbRt.offsetMin = new Vector2(contentLeft, 20f);
            pbRt.offsetMax = new Vector2(-contentRight, 88f);
            _miniBarBg = SpatialUISkin.AddGlassCard(_miniPlayerBarObj, SpatialUISkin.MiniBarSurface, radiusPx: 20f, borderPx: 1.0f, rimAlpha: 0.22f, topSheen: 0.08f);

            playbackInfoText = CreateText("PlaybackInfo", _miniPlayerBarObj.transform, font, 18, TextAnchor.MiddleLeft,
                "请选择上方任意文件夹或视频文件开始播放", SpatialUISkin.TextPrimary);
            var piRt = playbackInfoText.GetComponent<RectTransform>();
            piRt.anchorMin = new Vector2(0f, 0.5f);
            piRt.anchorMax = new Vector2(1f, 1f);
            piRt.offsetMin = new Vector2(20f, 0f);
            piRt.offsetMax = new Vector2(-20f, -4f);

            statusHintText = CreateText("StatusHint", _miniPlayerBarObj.transform, font, 15, TextAnchor.MiddleLeft,
                "支持列表/宫格切换 · 按名称/时间/大小排序 · 移动硬盘自动重连", SpatialUISkin.TextSecondary);
            var shRt = statusHintText.GetComponent<RectTransform>();
            shRt.anchorMin = new Vector2(0f, 0f);
            shRt.anchorMax = new Vector2(1f, 0.5f);
            shRt.offsetMin = new Vector2(20f, 4f);
            shRt.offsetMax = new Vector2(-20f, 0f);

            var trackObj = new GameObject("MiniTrack");
            trackObj.transform.SetParent(_miniPlayerBarObj.transform, false);
            playbackTrackRect = trackObj.AddComponent<RectTransform>();
            playbackTrackRect.anchorMin = new Vector2(0f, 0f);
            playbackTrackRect.anchorMax = new Vector2(1f, 0f);
            playbackTrackRect.offsetMin = new Vector2(20f, 11f);
            playbackTrackRect.offsetMax = new Vector2(-20f, 18f);
            _playbackTrackBg = SpatialUISkin.AddPill(trackObj, SpatialUISkin.TrackBg, bordered: false);

            // Default hidden until a real video is playing (never overlaps statusHintText!)
            trackObj.SetActive(false);

            var fillObj = new GameObject("MiniFill");
            fillObj.transform.SetParent(trackObj.transform, false);
            var fillRt = fillObj.AddComponent<RectTransform>();
            fillRt.anchorMin = Vector2.zero;
            fillRt.anchorMax = new Vector2(0f, 1f);
            fillRt.offsetMin = Vector2.zero;
            fillRt.offsetMax = Vector2.zero;
            _playbackFillBg = SpatialUISkin.AddPill(fillObj, SpatialUISkin.TrackFill, bordered: false);

            var knobObj = new GameObject("MiniKnob");
            knobObj.transform.SetParent(trackObj.transform, false);
            playbackKnobRect = knobObj.AddComponent<RectTransform>();
            playbackKnobRect.anchorMin = new Vector2(0f, 0.5f);
            playbackKnobRect.anchorMax = new Vector2(0f, 0.5f);
            playbackKnobRect.sizeDelta = new Vector2(16f, 16f);
            _playbackKnobBg = SpatialUISkin.AddCircle(knobObj, Color.white, bordered: true);
        }

        private UIButtonEntry AddSidebarNavItem(
            Transform parent, Font font, string tag, string label, float yPos, Func<bool> isActive,
            bool anchorBottom = false, float yFromBottom = 0f)
        {
            var obj = new GameObject($"Nav_{tag}");
            obj.transform.SetParent(parent, false);
            var rt = obj.AddComponent<RectTransform>();
            if (anchorBottom)
            {
                rt.anchorMin = new Vector2(0f, 0f);
                rt.anchorMax = new Vector2(1f, 0f);
                rt.pivot = new Vector2(0.5f, 0f);
                rt.anchoredPosition = new Vector2(0f, yFromBottom);
            }
            else
            {
                rt.anchorMin = new Vector2(0f, 1f);
                rt.anchorMax = new Vector2(1f, 1f);
                rt.pivot = new Vector2(0.5f, 1f);
                rt.anchoredPosition = new Vector2(0f, yPos);
            }
            rt.sizeDelta = new Vector2(-28f, 48f);

            var bg = SpatialUISkin.AddGlassCard(obj, SpatialUISkin.GhostIdle, radiusPx: 14f, borderPx: 0f, rimAlpha: 0f, topSheen: 0f);
            var btn = obj.AddComponent<Button>();
            btn.targetGraphic = bg;
            btn.transition = Selectable.Transition.None;
            btn.onClick.AddListener(() => OpenShortcut(tag));

            var txt = CreateText("Label", obj.transform, font, 19, TextAnchor.MiddleLeft, label, SpatialUISkin.TextPrimary);
            var trt = txt.GetComponent<RectTransform>();
            trt.anchorMin = Vector2.zero;
            trt.anchorMax = Vector2.one;
            trt.offsetMin = new Vector2(18f, 0f);
            trt.offsetMax = new Vector2(-14f, 0f);

            var entry = new UIButtonEntry
            {
                Tag = tag,
                Button = btn,
                Bg = bg,
                Label = txt,
                Rect = rt,
                IsActive = isActive
            };
            _navButtons.Add(entry);
            return entry;
        }

        private UIButtonEntry AddHeaderActionButton(
            Transform parent, Font font, string tag, string label, Vector2 pos, Vector2 size,
            bool isCircle, bool isDestructive, bool anchorRight, Func<bool> isActive = null)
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
                else if (tag == "fav_current") ToggleFavoriteOnPath(_currentDirectory);
                else OpenShortcut(tag);
            });

            var txt = CreateText("Label", obj.transform, font, isCircle ? 23 : 18, TextAnchor.MiddleCenter, label,
                isDestructive ? SpatialUISkin.DestructiveText : SpatialUISkin.TextPrimary);
            StretchFull(txt.GetComponent<RectTransform>());

            var entry = new UIButtonEntry
            {
                Tag = tag,
                Button = btn,
                Bg = bg,
                Label = txt,
                Rect = rt,
                IsActive = isActive,
                IsDestructive = isDestructive
            };
            _headerButtons.Add(entry);
            return entry;
        }

        private UIButtonEntry AddToolbarButton(
            Transform parent, Font font, string tag, string label, Vector2 posLeft, Vector2 size, Func<bool> isActive)
        {
            var obj = new GameObject($"Tb_{tag}");
            obj.transform.SetParent(parent, false);
            var rt = obj.AddComponent<RectTransform>();
            rt.anchorMin = new Vector2(0f, 0f);
            rt.anchorMax = new Vector2(0f, 0f);
            rt.pivot = new Vector2(0f, 0f);
            rt.anchoredPosition = posLeft;
            rt.sizeDelta = size;

            var bg = SpatialUISkin.AddPill(obj, Color.clear, bordered: false);
            var btn = obj.AddComponent<Button>();
            btn.targetGraphic = bg;
            btn.transition = Selectable.Transition.None;
            btn.onClick.AddListener(() => HandleToolbarAction(tag));

            var txt = CreateText("Label", obj.transform, font, 16, TextAnchor.MiddleCenter, label, SpatialUISkin.TextPrimary);
            StretchFull(txt.GetComponent<RectTransform>());

            var entry = new UIButtonEntry
            {
                Tag = tag,
                Button = btn,
                Bg = bg,
                Label = txt,
                Rect = rt,
                IsActive = isActive
            };
            _toolbarButtons.Add(entry);
            return entry;
        }

        private UIButtonEntry AddToolbarAnchoredRight(
            Transform parent, Font font, string tag, string label, Vector2 posRight, Vector2 size)
        {
            var obj = new GameObject($"Tb_{tag}");
            obj.transform.SetParent(parent, false);
            var rt = obj.AddComponent<RectTransform>();
            rt.anchorMin = new Vector2(1f, 0.5f);
            rt.anchorMax = new Vector2(1f, 0.5f);
            rt.pivot = new Vector2(1f, 0.5f);
            rt.anchoredPosition = posRight;
            rt.sizeDelta = size;

            var bg = SpatialUISkin.AddPill(obj, SpatialUISkin.PillIdle, bordered: true);
            var btn = obj.AddComponent<Button>();
            btn.targetGraphic = bg;
            btn.transition = Selectable.Transition.None;
            btn.onClick.AddListener(() => HandleToolbarAction(tag));

            var txt = CreateText("Label", obj.transform, font, 16, TextAnchor.MiddleCenter, label, SpatialUISkin.TextPrimary);
            StretchFull(txt.GetComponent<RectTransform>());

            var entry = new UIButtonEntry
            {
                Tag = tag,
                Button = btn,
                Bg = bg,
                Label = txt,
                Rect = rt,
                IsActive = () => false
            };
            _toolbarButtons.Add(entry);
            return entry;
        }

        private ItemSlot CreateItemSlot(Transform parent, Font font, int slotIdx)
        {
            var obj = new GameObject($"ItemSlot_{slotIdx}");
            obj.transform.SetParent(parent, false);
            var rt = obj.AddComponent<RectTransform>();
            rt.anchorMin = new Vector2(0f, 1f);
            rt.anchorMax = new Vector2(0f, 1f);
            rt.pivot = new Vector2(0f, 1f);
            rt.sizeDelta = new Vector2(_viewportWidth, ListCardHeight);

            var bg = SpatialUISkin.AddGlassCard(obj, SpatialUISkin.CardIdle, radiusPx: 18f, borderPx: 1.0f, rimAlpha: 0.22f, topSheen: 0.08f);
            var btn = obj.AddComponent<Button>();
            btn.targetGraphic = bg;
            btn.transition = Selectable.Transition.None;

            // Vector SDF Icon (layered folder / video / SSD / test chart)
            var iconObj = new GameObject("Icon");
            iconObj.transform.SetParent(obj.transform, false);
            var iconRt = iconObj.AddComponent<RectTransform>();
            var iconImg = iconObj.AddComponent<Image>();
            iconImg.preserveAspect = true;
            iconImg.raycastTarget = false;
            iconImg.sprite = SpatialUIIcons.Folder;

            // Title
            var titleLbl = CreateText("Title", obj.transform, font, 19, TextAnchor.MiddleLeft, "", SpatialUISkin.TextPrimary);
            titleLbl.verticalOverflow = VerticalWrapMode.Truncate;
            var titleRt = titleLbl.GetComponent<RectTransform>();

            // Secondary meta (size + date or volume status)
            var metaLbl = CreateText("Meta", obj.transform, font, 15, TextAnchor.MiddleRight, "", SpatialUISkin.TextSecondary);
            metaLbl.verticalOverflow = VerticalWrapMode.Truncate;
            var metaRt = metaLbl.GetComponent<RectTransform>();

            // Inline Favorite Star button
            var starObj = new GameObject("StarBtn");
            starObj.transform.SetParent(obj.transform, false);
            var starRt = starObj.AddComponent<RectTransform>();
            var starBg = SpatialUISkin.AddCircle(starObj, SpatialUISkin.GhostIdle, bordered: false);
            var starLbl = CreateText("StarTxt", starObj.transform, font, 20, TextAnchor.MiddleCenter, "☆", SpatialUISkin.TextSecondary);
            StretchFull(starLbl.GetComponent<RectTransform>());

            var slot = new ItemSlot
            {
                Root = obj,
                Rect = rt,
                Bg = bg,
                IconRect = iconRt,
                IconImage = iconImg,
                TitleRect = titleRt,
                TitleLabel = titleLbl,
                MetaRect = metaRt,
                MetaLabel = metaLbl,
                StarRect = starRt,
                StarBg = starBg,
                StarLabel = starLbl,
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
            ApplySlotGeometry(slot, _viewMode, 240f);
            obj.SetActive(false);
            return slot;
        }

        private void ApplySlotGeometry(ItemSlot slot, BrowserViewMode mode, float gridCardW)
        {
            slot.AppliedMode = mode;
            if (mode == BrowserViewMode.List)
            {
                slot.Bg.Configure(SpatialShapeKind.RoundedCard, SpatialUISkin.CardIdle, 16f, 1.0f, 0.20f, 0.06f);

                slot.IconRect.anchorMin = new Vector2(0f, 0.5f);
                slot.IconRect.anchorMax = new Vector2(0f, 0.5f);
                slot.IconRect.pivot = new Vector2(0f, 0.5f);
                slot.IconRect.anchoredPosition = new Vector2(16f, 0f);
                slot.IconRect.sizeDelta = new Vector2(40f, 34f);

                slot.TitleRect.anchorMin = new Vector2(0f, 0f);
                slot.TitleRect.anchorMax = new Vector2(1f, 1f);
                slot.TitleRect.offsetMin = new Vector2(70f, 4f);
                slot.TitleRect.offsetMax = new Vector2(-404f, -4f);
                slot.TitleLabel.fontSize = 19;
                slot.TitleLabel.alignment = TextAnchor.MiddleLeft;
                slot.TitleLabel.horizontalOverflow = HorizontalWrapMode.Overflow;
                slot.TitleLabel.lineSpacing = 1.0f;

                slot.MetaRect.anchorMin = new Vector2(1f, 0f);
                slot.MetaRect.anchorMax = new Vector2(1f, 1f);
                slot.MetaRect.offsetMin = new Vector2(-396f, 4f);
                slot.MetaRect.offsetMax = new Vector2(-58f, -4f);
                slot.MetaLabel.fontSize = 15;
                slot.MetaLabel.alignment = TextAnchor.MiddleRight;
                slot.MetaLabel.horizontalOverflow = HorizontalWrapMode.Overflow;

                slot.StarRect.anchorMin = new Vector2(1f, 0.5f);
                slot.StarRect.anchorMax = new Vector2(1f, 0.5f);
                slot.StarRect.pivot = new Vector2(1f, 0.5f);
                slot.StarRect.anchoredPosition = new Vector2(-12f, 0f);
                slot.StarRect.sizeDelta = new Vector2(36f, 36f);
                slot.StarLabel.fontSize = 20;
            }
            else
            {
                // Card-free floating folder / video icon grid (hover/selection halo only!)
                slot.Bg.Configure(SpatialShapeKind.RoundedCard, Color.clear, 22f, 0f, 0f, 0f);

                slot.IconRect.anchorMin = new Vector2(0.5f, 1f);
                slot.IconRect.anchorMax = new Vector2(0.5f, 1f);
                slot.IconRect.pivot = new Vector2(0.5f, 1f);
                slot.IconRect.anchoredPosition = new Vector2(0f, -10f);
                slot.IconRect.sizeDelta = new Vector2(114f, 97f);

                slot.StarRect.anchorMin = new Vector2(1f, 1f);
                slot.StarRect.anchorMax = new Vector2(1f, 1f);
                slot.StarRect.pivot = new Vector2(1f, 1f);
                slot.StarRect.anchoredPosition = new Vector2(-18f, -10f);
                slot.StarRect.sizeDelta = new Vector2(32f, 32f);
                slot.StarLabel.fontSize = 18;

                slot.TitleRect.anchorMin = new Vector2(0f, 0f);
                slot.TitleRect.anchorMax = new Vector2(1f, 0f);
                slot.TitleRect.offsetMin = new Vector2(8f, 26f);
                slot.TitleRect.offsetMax = new Vector2(-8f, 80f);
                slot.TitleLabel.fontSize = 15;
                slot.TitleLabel.alignment = TextAnchor.UpperCenter;
                slot.TitleLabel.horizontalOverflow = HorizontalWrapMode.Wrap;
                slot.TitleLabel.lineSpacing = 1.08f;

                slot.MetaRect.anchorMin = new Vector2(0f, 0f);
                slot.MetaRect.anchorMax = new Vector2(1f, 0f);
                slot.MetaRect.offsetMin = new Vector2(8f, 6f);
                slot.MetaRect.offsetMax = new Vector2(-8f, 28f);
                slot.MetaLabel.fontSize = 13;
                slot.MetaLabel.alignment = TextAnchor.MiddleCenter;
                slot.MetaLabel.horizontalOverflow = HorizontalWrapMode.Overflow;
            }
        }

        private void ApplyThemeColors()
        {
            if (_shellBg != null) _shellBg.color = SpatialUISkin.GlassWindowSurface;
            if (_sidebarBg != null) _sidebarBg.color = SpatialUISkin.GlassSidebarSurface;
            if (_miniBarBg != null) _miniBarBg.color = SpatialUISkin.MiniBarSurface;
            if (_sortGroupBg != null) _sortGroupBg.color = SpatialUISkin.SegmentedTrackBg;
            if (_viewGroupBg != null) _viewGroupBg.color = SpatialUISkin.SegmentedTrackBg;
            if (_scrollbarTrackBg != null) _scrollbarTrackBg.color = SpatialUISkin.ScrollbarTrack;
            if (_playbackTrackBg != null) _playbackTrackBg.color = SpatialUISkin.TrackBg;
            if (_playbackFillBg != null) _playbackFillBg.color = SpatialUISkin.TrackFill;
            if (_playbackKnobBg != null) _playbackKnobBg.color = Color.white;
            if (_headerDividerImg != null) _headerDividerImg.color = SpatialUISkin.DividerColor;
            if (_sidebarDividerImg != null) _sidebarDividerImg.color = SpatialUISkin.DividerColor;

            if (_brandTitleText != null) _brandTitleText.color = SpatialUISkin.TextPrimary;
            if (_brandSubText != null) _brandSubText.color = SpatialUISkin.TextSecondary;
            if (_sectionLocText != null) _sectionLocText.color = SpatialUISkin.TextSecondary;
            if (_tipText != null) _tipText.color = SpatialUISkin.TextSecondary;
            if (headerPathText != null) headerPathText.color = SpatialUISkin.TextPrimary;
            if (_countPillText != null) _countPillText.color = SpatialUISkin.TextSecondary;
            if (playbackInfoText != null) playbackInfoText.color = SpatialUISkin.TextPrimary;
            if (statusHintText != null) statusHintText.color = SpatialUISkin.TextSecondary;
            if (_hdrThemeIcon != null)
            {
                _hdrThemeIcon.sprite = GetThemeIconSprite();
                _hdrThemeIcon.color = GetThemeIconTint();
            }

            for (int i = 0; i < _itemSlots.Count; i++)
            {
                var s = _itemSlots[i];
                if (s.BoundEntryIndex >= 0 && s.BoundEntryIndex < _entries.Count)
                    BindItemSlot(s, s.BoundEntryIndex);
            }
            RefreshInteractiveColors();
        }

        private static Sprite GetThemeIconSprite() => SpatialUISkin.IsDarkTheme ? SpatialUIIcons.Moon : SpatialUIIcons.Sun;
        private static Color GetThemeIconTint() => SpatialUISkin.TextPrimary;

        private static Image AttachCenterIcon(RectTransform parent, float sizePx, Sprite sprite, Color tint)
        {
            var iconObj = new GameObject("Icon");
            iconObj.transform.SetParent(parent, false);
            var rt = iconObj.AddComponent<RectTransform>();
            rt.anchorMin = new Vector2(0.5f, 0.5f);
            rt.anchorMax = new Vector2(0.5f, 0.5f);
            rt.pivot = new Vector2(0.5f, 0.5f);
            rt.sizeDelta = new Vector2(sizePx, sizePx);
            var img = iconObj.AddComponent<Image>();
            img.sprite = sprite;
            img.color = tint;
            img.preserveAspect = true;
            img.raycastTarget = false;
            return img;
        }

        private string GetSortDirText() => _sortAscending ? "↑ 升序" : "↓ 降序";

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
            _lastDriveSignature = ComputeDriveSignature();
            _favStore.RequestAsyncRefresh(_ =>
            {
                UpdateFavoriteCountBadge();
                if (_isFavoritesView) OpenFavoritesView();
            });
            RefreshMountedVolumesSnapshot();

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
        }

        private void RefreshMountedVolumesSnapshot()
        {
            _favStore.QueryMountedVolumesAsync(vols =>
            {
                _cachedVolumes = vols ?? new List<MountedVolumeInfo>();
                if (!_isMediaStoreView && !_isFavoritesView &&
                    (_currentDirectory == VirtualDrivesPath || (Application.platform == RuntimePlatform.Android && _currentDirectory == "/sdcard")))
                {
                    if (Application.platform == RuntimePlatform.Android)
                        PopulateAndroidRootVolumesIntoEntries();
                    else
                        EnrichPcDriveLabelsFromSnapshot();
                }
            });
        }

        private void EnrichPcDriveLabelsFromSnapshot()
        {
            bool changed = false;
            for (int i = 0; i < _entries.Count; i++)
            {
                if (!_entries[i].IsDrive) continue;
                var e = _entries[i];
                for (int j = 0; j < _cachedVolumes.Count; j++)
                {
                    var v = _cachedVolumes[j];
                    if (!v.IsReady || !string.Equals(v.RootPath, e.FullPath, StringComparison.OrdinalIgnoreCase)) continue;
                    string drv = v.RootPath.TrimEnd('\\');
                    string newName = string.IsNullOrEmpty(v.VolumeLabel) ? $"本地磁盘 {drv}" : $"{v.VolumeLabel} ({drv})";
                    string newMeta = v.IsRemovable ? "可移动盘" : (drv.Equals("C:", StringComparison.OrdinalIgnoreCase) ? "系统磁盘" : "本地/外置盘");
                    e.DisplayName = newName;
                    e.MetaText = newMeta;
                    e.IsRemovableDrive = v.IsRemovable;
                    _entries[i] = e;
                    changed = true;
                    break;
                }
            }
            if (changed) UpdateListUI();
        }

        private void PopulateAndroidRootVolumesIntoEntries()
        {
            bool added = false;
            for (int i = 0; i < _cachedVolumes.Count; i++)
            {
                var v = _cachedVolumes[i];
                if (!v.IsReady || string.IsNullOrEmpty(v.AndroidVolumeId)) continue;
                bool exists = false;
                for (int j = 0; j < _entries.Count; j++)
                {
                    if (string.Equals(_entries[j].FullPath, v.RootPath, StringComparison.Ordinal))
                    { exists = true; break; }
                }
                if (exists) continue;
                _entries.Insert(Mathf.Min(1, _entries.Count), new FileEntry
                {
                    DisplayName = $"外置存储 ({v.AndroidVolumeId})",
                    FullPath = v.RootPath,
                    MetaText = "USB / SD 卡",
                    IsDirectory = true,
                    IsDrive = true,
                    IsRemovableDrive = true
                });
                added = true;
            }
            if (added) UpdateListUI();
        }

        private void ShowToast(string message, float duration = 3.2f)
        {
            _toastText = message ?? "";
            _toastUntilTime = Time.unscaledTime + duration;
            UpdatePlaybackBarUI();
        }

        private void UpdateFavoriteCountBadge()
        {
            if (_navFavLabel != null)
            {
                int c = _favStore != null ? _favStore.Count : 0;
                _navFavLabel.text = c > 0 ? $"★ 收藏夹  ({c})" : "★ 收藏夹";
            }
        }

        private static bool IsRealBrowsableDirectory(string path)
        {
            if (string.IsNullOrEmpty(path)) return false;
            return !path.StartsWith("PC://") && !path.StartsWith("MediaStore://") && !path.StartsWith("Favorites://");
        }

        private void ToggleFavoriteOnPath(string path)
        {
            if (!IsRealBrowsableDirectory(path)) return;
            _favStore.ToggleFavoriteAsync(path, (isNowFav, msg) =>
            {
                UpdateFavoriteCountBadge();
                ShowToast(msg);
                if (_isFavoritesView)
                    PopulateFavoritesFromCache();
                else
                    UpdateListUI();
            });
        }

        public void OpenFavoritesView()
        {
            _isMediaStoreView = false;
            _isFavoritesView = true;
            _currentDirectory = VirtualFavoritesPath;
            PopulateFavoritesFromCache();
            _favStore.RequestAsyncRefresh(resolved =>
            {
                UpdateFavoriteCountBadge();
                if (_isFavoritesView)
                    PopulateFavoritesFromCache();
            });
        }

        private void PopulateFavoritesFromCache()
        {
            _entries.Clear();
            var list = _favStore.CachedResolved;
            int onlineCount = 0;
            int offlineCount = 0;

            for (int i = 0; i < list.Count; i++)
            {
                var item = list[i];
                if (item.IsOnline) onlineCount++; else offlineCount++;
                _entries.Add(new FileEntry
                {
                    DisplayName = item.Record.displayName,
                    FullPath = item.ResolvedPath,
                    MetaText = item.IsOnline ? (item.DriveLetterRebound ? "已重连" : "可用") : "已断开",
                    SubMetaText = item.StatusSubtitle,
                    LastWriteUtcTicks = item.Record.addedUtcTicks,
                    IsDirectory = true,
                    IsDrive = false,
                    IsRemovableDrive = item.Record.isRemovable,
                    IsFavoriteItem = true,
                    FavoriteId = item.Record.id,
                    IsOffline = !item.IsOnline
                });
            }

            SortEntriesInPlace();
            ResetScrollAndRefresh();
            if (_countPillText != null)
            {
                if (list.Count == 0) _countPillText.text = "0 个收藏 · 在目录点 ☆ 可收藏";
                else if (offlineCount > 0) _countPillText.text = $"{onlineCount} 个可用 · {offlineCount} 个已断开";
                else _countPillText.text = $"{onlineCount} 个收藏文件夹";
            }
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
                PopulateAndroidRootVolumesIntoEntries();
                return;
            }

            _androidPermissionWasMissing = true;
            _isMediaStoreView = false;
            _isFavoritesView = false;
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
                FullPath = VirtualMediaStorePath,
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
            PopulateAndroidRootVolumesIntoEntries();
            SortEntriesInPlace();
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
            _laserLine.material = XRControllerInput.CreateLaserMaterial(SpatialUISkin.LaserStart);
            _laserLine.enabled = false;
            laserObj.SetActive(false);

            _hitCursorDot = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            _hitCursorDot.name = "BrowserLaserCursorDot";
            _hitCursorDot.transform.localScale = Vector3.one * 0.012f;
            var col = _hitCursorDot.GetComponent<Collider>();
            if (col != null) Destroy(col);
            var mr = _hitCursorDot.GetComponent<MeshRenderer>();
            mr.material = XRControllerInput.CreateLaserMaterial(SpatialUISkin.CursorDot);
            mr.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            mr.receiveShadows = false;
            _hitCursorDot.SetActive(false);

            UpdateLaserColors();
        }

        private void UpdateLaserColors()
        {
            if (_laserLine != null)
            {
                _laserLine.startColor = SpatialUISkin.LaserStart;
                _laserLine.endColor = SpatialUISkin.LaserEnd;
                if (_laserLine.material != null) _laserLine.material.color = SpatialUISkin.LaserEnd;
            }
            if (_hitCursorDot != null)
            {
                var mr = _hitCursorDot.GetComponent<MeshRenderer>();
                if (mr != null && mr.material != null) mr.material.color = SpatialUISkin.CursorDot;
            }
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
                UpdateFavoriteCountBadge();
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
            _isFavoritesView = false;
            _currentDirectory = VirtualMediaStorePath;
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
            SortEntriesInPlace();
            ResetScrollAndRefresh();
        }

        public void OpenDirectory(string dirPath)
        {
            _isMediaStoreView = false;
            _isFavoritesView = false;
            _entries.Clear();

            bool dirOk = false;
            try { dirOk = !string.IsNullOrEmpty(dirPath) && Directory.Exists(dirPath); }
            catch { dirOk = false; }

            if (!dirOk)
            {
                ShowToast("目录已断开或不可访问，已返回上级视图");
                if (Application.platform == RuntimePlatform.Android)
                    OpenAndroidStartFolder();
                else if (_favStore.Count > 0)
                    OpenFavoritesView();
                else
                    OpenPcDrivesList();
                return;
            }

            _currentDirectory = FavoriteFolderStore.NormalizePath(dirPath);

            try
            {
                DirectoryInfo parent = Directory.GetParent(_currentDirectory);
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
                        FullPath = VirtualDrivesPath,
                        MetaText = "磁盘",
                        IsDirectory = true,
                        IsParentUp = true
                    });
                }
            }
            catch { }

            try
            {
                string[] dirs = Directory.GetDirectories(_currentDirectory);
                foreach (string d in dirs)
                {
                    string name = Path.GetFileName(d);
                    if (string.IsNullOrEmpty(name) || name.StartsWith(".")) continue;
                    long ticks = 0;
                    try { ticks = Directory.GetLastWriteTimeUtc(d).Ticks; } catch { }
                    _entries.Add(new FileEntry
                    {
                        DisplayName = name,
                        FullPath = d,
                        MetaText = "文件夹",
                        SubMetaText = FormatDate(ticks),
                        LastWriteUtcTicks = ticks,
                        IsDirectory = true
                    });
                }

                string[] files = Directory.GetFiles(_currentDirectory);
                foreach (string f in files)
                {
                    string ext = Path.GetExtension(f);
                    if (!VideoExtensions.Contains(ext)) continue;

                    long bytes = 0;
                    long ticks = 0;
                    try
                    {
                        var fi = new FileInfo(f);
                        bytes = fi.Length;
                        ticks = fi.LastWriteTimeUtc.Ticks;
                    }
                    catch { }
                    _entries.Add(new FileEntry
                    {
                        DisplayName = Path.GetFileName(f),
                        FullPath = f,
                        FileSizeBytes = bytes,
                        LastWriteUtcTicks = ticks,
                        MetaText = FormatFileSize(bytes),
                        SubMetaText = FormatDate(ticks),
                        IsDirectory = false
                    });
                }
            }
            catch (Exception ex)
            {
                ShowToast($"读取目录失败: {ex.Message}");
            }

            _entries.Add(new FileEntry
            {
                DisplayName = "内置全景分辨率测试图",
                FullPath = "",
                MetaText = "内置",
                IsBuiltInChart = true
            });
            SortEntriesInPlace();
            ResetScrollAndRefresh();
        }

        private void SortEntriesInPlace()
        {
            _entries.Sort((a, b) =>
            {
                if (a.IsParentUp != b.IsParentUp) return a.IsParentUp ? -1 : 1;
                if (a.IsBuiltInChart != b.IsBuiltInChart) return a.IsBuiltInChart ? 1 : -1;

                // Keep online favorites ahead of offline disconnected favorites
                if (a.IsFavoriteItem && b.IsFavoriteItem && a.IsOffline != b.IsOffline)
                    return a.IsOffline ? 1 : -1;

                if (a.IsDirectory != b.IsDirectory) return a.IsDirectory ? -1 : 1;

                int cmp = 0;
                switch (_sortField)
                {
                    case BrowserSortField.Time:
                        cmp = a.LastWriteUtcTicks.CompareTo(b.LastWriteUtcTicks);
                        break;
                    case BrowserSortField.Size:
                        cmp = a.FileSizeBytes.CompareTo(b.FileSizeBytes);
                        break;
                    default:
                        cmp = string.Compare(a.DisplayName, b.DisplayName, StringComparison.OrdinalIgnoreCase);
                        break;
                }
                if (cmp != 0) return _sortAscending ? cmp : -cmp;
                return string.Compare(a.DisplayName, b.DisplayName, StringComparison.OrdinalIgnoreCase);
            });
        }

        private void HandleToolbarAction(string tag)
        {
            switch (tag)
            {
                case "view_list":
                    if (_viewMode != BrowserViewMode.List) { _viewMode = BrowserViewMode.List; SavePreferences(); ResetScrollAndRefresh(); }
                    break;
                case "view_grid":
                    if (_viewMode != BrowserViewMode.Grid) { _viewMode = BrowserViewMode.Grid; SavePreferences(); ResetScrollAndRefresh(); }
                    break;
                case "sort_name":
                    if (_sortField == BrowserSortField.Name) _sortAscending = !_sortAscending;
                    else { _sortField = BrowserSortField.Name; _sortAscending = true; }
                    SavePreferences();
                    if (_sortDirLabel != null) _sortDirLabel.text = GetSortDirText();
                    SortEntriesInPlace();
                    ResetScrollAndRefresh();
                    break;
                case "sort_time":
                    if (_sortField == BrowserSortField.Time) _sortAscending = !_sortAscending;
                    else { _sortField = BrowserSortField.Time; _sortAscending = false; } // newest first default
                    SavePreferences();
                    if (_sortDirLabel != null) _sortDirLabel.text = GetSortDirText();
                    SortEntriesInPlace();
                    ResetScrollAndRefresh();
                    break;
                case "sort_size":
                    if (_sortField == BrowserSortField.Size) _sortAscending = !_sortAscending;
                    else { _sortField = BrowserSortField.Size; _sortAscending = false; } // largest first default
                    SavePreferences();
                    if (_sortDirLabel != null) _sortDirLabel.text = GetSortDirText();
                    SortEntriesInPlace();
                    ResetScrollAndRefresh();
                    break;
                case "sort_dir":
                    _sortAscending = !_sortAscending;
                    SavePreferences();
                    if (_sortDirLabel != null) _sortDirLabel.text = GetSortDirText();
                    SortEntriesInPlace();
                    ResetScrollAndRefresh();
                    break;
            }
        }

        public void OpenShortcut(string tag)
        {
            switch (tag)
            {
                case "test":
                    pipeline?.SelectBuiltInTestChart();
                    SetOpen(false);
                    break;
                case "favorites":
                    OpenFavoritesView();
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
                case "theme":
                    SpatialUISkin.ToggleTheme();
                    ShowToast(SpatialUISkin.IsDarkTheme ? "已切换为深色毛玻璃主题" : "已切换为浅色简约主题");
                    break;
                case "refresh":
                    RequestStoragePermission();
                    RefreshMountedVolumesSnapshot();
                    _favStore.RequestAsyncRefresh(_ =>
                    {
                        UpdateFavoriteCountBadge();
                        if (_isFavoritesView) PopulateFavoritesFromCache();
                    });
                    RefreshCurrentView();
                    break;
                case "close":
                    SetOpen(false);
                    break;
            }
        }

        public void RefreshCurrentView()
        {
            if (_isFavoritesView)
                OpenFavoritesView();
            else if (_isMediaStoreView)
                OpenMediaStoreAllVideos();
            else if (_currentDirectory == VirtualDrivesPath)
                OpenPcDrivesList();
            else if (Application.platform == RuntimePlatform.Android && _currentDirectory == "/sdcard")
                OpenAndroidStartFolder();
            else
                OpenDirectory(_currentDirectory);
        }

        private void OpenPcDrivesList()
        {
            _isMediaStoreView = false;
            _isFavoritesView = false;
            _currentDirectory = VirtualDrivesPath;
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

            try
            {
                string[] logicalDrives = Environment.GetLogicalDrives();
                Array.Sort(logicalDrives, StringComparer.OrdinalIgnoreCase);
                foreach (string drv in logicalDrives)
                {
                    if (string.IsNullOrEmpty(drv)) continue;
                    _entries.Add(new FileEntry
                    {
                        DisplayName = $"本地磁盘 {drv.TrimEnd('\\')}",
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
            EnrichPcDriveLabelsFromSnapshot();
            ResetScrollAndRefresh();
        }

        private void ResetScrollAndRefresh()
        {
            _selectedIndex = 0;
            _scrollY = 0f;
            _scrollVelocity = 0f;
            UpdateListUI();
        }

        private float GetRowPitch() => _viewMode == BrowserViewMode.Grid ? GridPitchY : ListPitchY;

        private int GetTotalRows()
        {
            if (_viewMode == BrowserViewMode.Grid)
                return Mathf.CeilToInt(_entries.Count / (float)GridColumns);
            return _entries.Count;
        }

        private float GetMaxScrollY()
        {
            float contentH = GetTotalRows() * GetRowPitch() + 12f;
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
                foreach (string f in files)
                {
                    if (!VideoExtensions.Contains(Path.GetExtension(f))) continue;
                    if (existing.Contains(f)) continue;

                    long bytes = 0;
                    long ticks = 0;
                    try
                    {
                        var fi = new FileInfo(f);
                        bytes = fi.Length;
                        ticks = fi.LastWriteTimeUtc.Ticks;
                    }
                    catch { }
                    target.Add(new FileEntry
                    {
                        DisplayName = Path.GetFileName(f),
                        FullPath = f,
                        FileSizeBytes = bytes,
                        LastWriteUtcTicks = ticks,
                        MetaText = FormatFileSize(bytes),
                        SubMetaText = FormatDate(ticks),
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
                    string[] projection = { "_id", "_display_name", "_data", "_size", "date_modified" };
                    using (var cursor = resolver.Call<AndroidJavaObject>("query", externalUri, projection, null, null, "date_modified DESC"))
                    {
                        if (cursor == null) return;
                        int idIdx = cursor.Call<int>("getColumnIndex", "_id");
                        int nameIdx = cursor.Call<int>("getColumnIndex", "_display_name");
                        int dataIdx = cursor.Call<int>("getColumnIndex", "_data");
                        int sizeIdx = cursor.Call<int>("getColumnIndex", "_size");
                        int dateIdx = cursor.Call<int>("getColumnIndex", "date_modified");

                        while (cursor.Call<bool>("moveToNext"))
                        {
                            string displayName = nameIdx >= 0 ? cursor.Call<string>("getString", nameIdx) : "Video";
                            string filePath = dataIdx >= 0 ? cursor.Call<string>("getString", dataIdx) : "";
                            long sizeBytes = sizeIdx >= 0 ? cursor.Call<long>("getLong", sizeIdx) : 0;
                            long modSec = dateIdx >= 0 ? cursor.Call<long>("getLong", dateIdx) : 0;
                            long ticks = modSec > 0 ? DateTimeOffset.FromUnixTimeSeconds(modSec).UtcTicks : 0;
                            long mediaId = idIdx >= 0 ? cursor.Call<long>("getLong", idIdx) : -1;

                            string playableUrl = (!string.IsNullOrEmpty(filePath) && File.Exists(filePath))
                                ? filePath
                                : (mediaId >= 0 ? $"content://media/external/video/media/{mediaId}" : filePath);
                            if (string.IsNullOrEmpty(playableUrl)) continue;

                            target.Add(new FileEntry
                            {
                                DisplayName = displayName,
                                FullPath = playableUrl,
                                FileSizeBytes = sizeBytes,
                                LastWriteUtcTicks = ticks,
                                MetaText = FormatFileSize(sizeBytes),
                                SubMetaText = FormatDate(ticks),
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

        private static string ComputeDriveSignature()
        {
            if (Application.platform == RuntimePlatform.WindowsPlayer || Application.platform == RuntimePlatform.WindowsEditor)
            {
                try
                {
                    string[] drives = Environment.GetLogicalDrives();
                    Array.Sort(drives, StringComparer.OrdinalIgnoreCase);
                    return string.Join("|", drives);
                }
                catch { return ""; }
            }
            return "";
        }

        private void Update()
        {
            _favStore?.PumpMainThreadCallbacks();
            HandleToggleInput();

            if (!IsOpen)
            {
                HideLaser();
                return;
            }

            // Lightweight hot-plug detection (zero disk I/O kernel bitmask on Windows)
            if (Time.unscaledTime >= _nextDrivePollTime)
            {
                _nextDrivePollTime = Time.unscaledTime + 1.5f;
                if (Application.platform == RuntimePlatform.WindowsPlayer || Application.platform == RuntimePlatform.WindowsEditor)
                {
                    string sig = ComputeDriveSignature();
                    if (sig != _lastDriveSignature)
                    {
                        _lastDriveSignature = sig;
                        RefreshMountedVolumesSnapshot();
                        _favStore.RequestAsyncRefresh(_ =>
                        {
                            UpdateFavoriteCountBadge();
                            if (_isFavoritesView) PopulateFavoritesFromCache();
                        });
                        if (_currentDirectory == VirtualDrivesPath)
                            OpenPcDrivesList();
                        ShowToast("检测到磁盘插拔变化，已自动刷新");
                    }
                }
            }

            // Re-center once when real OpenXR head pose updates inside startup 1.2s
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
            LayoutVisibleItemsAndScrollbar();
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
            _hoveredStar = false;
            _hoveredNavIdx = -1;
            _hoveredHeaderIdx = -1;
            _hoveredToolbarIdx = -1;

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
                for (int i = 0; i < _navButtons.Count; i++)
                    if (IsInside(_navButtons[i].Rect, hitWorld)) { _hoveredNavIdx = i; break; }

                for (int i = 0; i < _headerButtons.Count; i++)
                    if (IsInside(_headerButtons[i].Rect, hitWorld)) { _hoveredHeaderIdx = i; break; }

                for (int i = 0; i < _toolbarButtons.Count; i++)
                    if (IsInside(_toolbarButtons[i].Rect, hitWorld)) { _hoveredToolbarIdx = i; break; }

                if (_viewportRect != null && IsInside(_viewportRect, hitWorld))
                {
                    for (int i = 0; i < _itemSlots.Count; i++)
                    {
                        var slot = _itemSlots[i];
                        if (!slot.Root.activeSelf || slot.BoundEntryIndex < 0) continue;
                        if (slot.StarRect.gameObject.activeSelf && IsInsideExpanded(slot.StarRect, hitWorld, 4f, 4f))
                        {
                            _hoveredEntryIndex = slot.BoundEntryIndex;
                            _hoveredStar = true;
                            break;
                        }
                        if (IsInside(slot.Rect, hitWorld))
                        {
                            _hoveredEntryIndex = slot.BoundEntryIndex;
                            break;
                        }
                    }
                }
            }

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
                else if (_hoveredToolbarIdx >= 0)
                {
                    _toolbarButtons[_hoveredToolbarIdx].Button.onClick.Invoke();
                }
                else if (_viewportRect != null && IsInside(_viewportRect, hitWorld))
                {
                    Vector3 vpLocal = _viewportRect.InverseTransformPoint(hitWorld);
                    _isDraggingList = true;
                    _dragMovedBeyondTap = false;
                    _dragStartLocalY = vpLocal.y;
                    _lastDragLocalY = vpLocal.y;
                    _dragStartScrollY = _scrollY;
                    _dragStartEntryIdx = _hoveredEntryIndex;
                    _dragStartedOnStar = _hoveredStar;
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
                    if (_dragStartedOnStar)
                        OnEntryStarClicked(_dragStartEntryIdx);
                    else
                    {
                        _selectedIndex = _dragStartEntryIdx;
                        ActivateEntry(_dragStartEntryIdx);
                    }
                }
                _isDraggingList = false;
                _isDraggingScrollbar = false;
                _isScrubbingBrowserBar = false;
                _dragStartedOnStar = false;
            }
        }

        private void OnEntryStarClicked(int entryIdx)
        {
            if (entryIdx < 0 || entryIdx >= _entries.Count) return;
            var e = _entries[entryIdx];
            if (e.IsFavoriteItem && !string.IsNullOrEmpty(e.FavoriteId))
            {
                _favStore.RemoveFavoriteById(e.FavoriteId);
                UpdateFavoriteCountBadge();
                ShowToast($"已移除收藏：{e.DisplayName}");
                PopulateFavoritesFromCache();
            }
            else if (IsRealBrowsableDirectory(e.FullPath) && e.IsDirectory)
            {
                ToggleFavoriteOnPath(e.FullPath);
            }
        }

        private void UpdateScrollbarDrag(Vector3 hitWorld)
        {
            if (_scrollbarTrackRect == null) return;
            Vector3 lp = _scrollbarTrackRect.InverseTransformPoint(hitWorld);
            Rect r = _scrollbarTrackRect.rect;
            float t = Mathf.InverseLerp(r.yMax, r.yMin, lp.y);
            _scrollY = Mathf.Clamp01(t) * GetMaxScrollY();
        }

        private void HandleKeyboardAndThumbstickInput()
        {
            float dt = Time.unscaledDeltaTime;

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
                int step = _viewMode == BrowserViewMode.Grid ? GridColumns : 1;
                if (Keyboard.current.upArrowKey.wasPressedThisFrame || Keyboard.current.wKey.wasPressedThisFrame)
                { _userInteractedSinceOpen = true; StepSelection(-step); }
                if (Keyboard.current.downArrowKey.wasPressedThisFrame || Keyboard.current.sKey.wasPressedThisFrame)
                    StepSelection(step);
                if (Keyboard.current.leftArrowKey.wasPressedThisFrame && _viewMode == BrowserViewMode.Grid)
                    StepSelection(-1);
                if (Keyboard.current.rightArrowKey.wasPressedThisFrame && _viewMode == BrowserViewMode.Grid)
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

            var input = XRControllerInput.Instance;
            float stickY = Mathf.Abs(input.RightStick.y) > Mathf.Abs(input.LeftStick.y)
                ? input.RightStick.y
                : input.LeftStick.y;
            if (Mathf.Abs(stickY) > 0.16f && !_isDraggingList && !_isDraggingScrollbar)
            {
                float curved = Mathf.Sign(stickY) * Mathf.Pow(Mathf.InverseLerp(0.16f, 1.0f, Mathf.Abs(stickY)), 1.35f);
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
            int rowIdx = _viewMode == BrowserViewMode.Grid ? (_selectedIndex / GridColumns) : _selectedIndex;
            float pitch = GetRowPitch();
            float cardH = _viewMode == BrowserViewMode.Grid ? GridCardHeight : ListCardHeight;
            float rowTop = rowIdx * pitch;
            float rowBot = rowTop + cardH;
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

        private void LayoutVisibleItemsAndScrollbar()
        {
            if (_viewportRect == null) return;
            _viewportHeight = Mathf.Max(_viewportRect.rect.height, 200f);
            _viewportWidth = Mathf.Max(_viewportRect.rect.width, 400f);

            float pitch = GetRowPitch();
            float maxScroll = GetMaxScrollY();
            _scrollY = Mathf.Clamp(_scrollY, 0f, maxScroll);

            int cols = _viewMode == BrowserViewMode.Grid ? GridColumns : 1;
            float cardW = cols == 1 ? (_viewportWidth - 2f) : ((_viewportWidth - GridGapX * (cols - 1) - 2f) / cols);
            float cardH = _viewMode == BrowserViewMode.Grid ? GridCardHeight : ListCardHeight;

            int firstRow = Mathf.Max(0, Mathf.FloorToInt(_scrollY / pitch));
            int firstEntry = firstRow * cols;

            for (int i = 0; i < _itemSlots.Count; i++)
            {
                var slot = _itemSlots[i];
                int entryIdx = firstEntry + i;
                if (entryIdx >= 0 && entryIdx < _entries.Count)
                {
                    if (!slot.Root.activeSelf) slot.Root.SetActive(true);
                    if (slot.AppliedMode != _viewMode)
                        ApplySlotGeometry(slot, _viewMode, cardW);

                    int row = entryIdx / cols;
                    int col = entryIdx % cols;
                    float xPos = cols == 1 ? 0f : col * (cardW + GridGapX);
                    float yTop = -(row * pitch - _scrollY);
                    slot.Rect.anchoredPosition = new Vector2(xPos, yTop);
                    slot.Rect.sizeDelta = new Vector2(cardW, cardH);

                    if (slot.BoundEntryIndex != entryIdx)
                        BindItemSlot(slot, entryIdx);
                }
                else
                {
                    slot.BoundEntryIndex = -1;
                    if (slot.Root.activeSelf) slot.Root.SetActive(false);
                }
            }

            if (_scrollbarTrackRect != null && _scrollbarThumbRect != null)
            {
                float trackH = Mathf.Max(_scrollbarTrackRect.rect.height, 80f);
                float totalContentH = Mathf.Max(GetTotalRows() * pitch + 12f, _viewportHeight);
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

        private void BindItemSlot(ItemSlot slot, int entryIdx)
        {
            slot.BoundEntryIndex = entryIdx;
            var e = _entries[entryIdx];

            if (e.IsOffline)
                slot.IconImage.sprite = SpatialUIIcons.FolderOffline;
            else if (e.IsBuiltInChart)
                slot.IconImage.sprite = SpatialUIIcons.TestChart;
            else if (e.IsParentUp)
                slot.IconImage.sprite = SpatialUIIcons.FolderUp;
            else if (e.IsDrive)
                slot.IconImage.sprite = e.IsRemovableDrive ? SpatialUIIcons.RemovableDrive : SpatialUIIcons.Drive;
            else if (e.IsFavoriteItem)
                slot.IconImage.sprite = SpatialUIIcons.FolderFav;
            else if (e.IsDirectory)
                slot.IconImage.sprite = SpatialUIIcons.Folder;
            else
                slot.IconImage.sprite = SpatialUIIcons.Video;

            slot.IconImage.color = e.IsOffline ? new Color(1f, 1f, 1f, 0.72f) : Color.white;

            int maxChars = _viewMode == BrowserViewMode.Grid ? 38 : 40;
            string nameTrimmed = e.DisplayName.Length > maxChars
                ? e.DisplayName.Substring(0, maxChars - 1) + "…"
                : e.DisplayName;
            slot.TitleLabel.text = e.IsDirectory || e.IsBuiltInChart ? $"<b>{nameTrimmed}</b>" : nameTrimmed;
            slot.TitleLabel.color = e.IsOffline ? SpatialUISkin.TextSecondary : SpatialUISkin.TextPrimary;

            if (e.IsFavoriteItem && !string.IsNullOrEmpty(e.SubMetaText))
                slot.MetaLabel.text = _viewMode == BrowserViewMode.Grid
                    ? (e.IsOffline ? "已断开" : (e.MetaText == "已重连" ? "已重连" : e.MetaText))
                    : e.SubMetaText;
            else if (!string.IsNullOrEmpty(e.SubMetaText) && !e.IsDirectory)
                slot.MetaLabel.text = _viewMode == BrowserViewMode.Grid ? e.MetaText : $"{e.MetaText}  ·  {e.SubMetaText}";
            else if (!string.IsNullOrEmpty(e.SubMetaText) && e.IsDirectory)
                slot.MetaLabel.text = e.SubMetaText;
            else
                slot.MetaLabel.text = e.MetaText;
            slot.MetaLabel.color = SpatialUISkin.TextSecondary;

            bool showStar = e.IsFavoriteItem || (e.IsDirectory && !e.IsParentUp && IsRealBrowsableDirectory(e.FullPath));
            slot.StarRect.gameObject.SetActive(showStar);
            if (showStar)
            {
                bool isFav = e.IsFavoriteItem || _favStore.IsFavorited(e.FullPath);
                slot.StarLabel.text = isFav ? "★" : "☆";
                slot.StarLabel.color = isFav ? SpatialUISkin.BadgeFavGoldText : SpatialUISkin.TextSecondary;
                slot.StarBg.color = isFav ? SpatialUISkin.BadgeFavGoldBg : SpatialUISkin.GhostIdle;
            }
        }

        private void RefreshInteractiveColors()
        {
            for (int i = 0; i < _navButtons.Count; i++)
            {
                var n = _navButtons[i];
                bool active = n.IsActive != null && n.IsActive();
                bool hovered = (i == _hoveredNavIdx);
                n.Bg.color = active
                    ? (hovered ? SpatialUISkin.ToggleOnHover : SpatialUISkin.ToggleOn)
                    : (hovered ? SpatialUISkin.GhostHover : (n.Tag == "theme" || n.Tag == "test" ? SpatialUISkin.GhostIdle : Color.clear));
                n.Label.color = active ? SpatialUISkin.ToggleOnText : SpatialUISkin.TextPrimary;
            }

            for (int i = 0; i < _headerButtons.Count; i++)
            {
                var h = _headerButtons[i];
                bool hovered = (i == _hoveredHeaderIdx);
                bool active = h.IsActive != null && h.IsActive();
                if (h.IsDestructive)
                {
                    h.Bg.color = hovered ? SpatialUISkin.DestructiveHover : SpatialUISkin.DestructiveIdle;
                    h.Label.color = SpatialUISkin.DestructiveText;
                }
                else if (h.Tag == "fav_current")
                {
                    h.Bg.color = active
                        ? SpatialUISkin.BadgeFavGoldBg
                        : (hovered ? SpatialUISkin.PillHover : SpatialUISkin.PillIdle);
                    h.Label.color = active ? SpatialUISkin.BadgeFavGoldText : SpatialUISkin.TextPrimary;
                    h.Label.text = active ? "★ 已收藏" : "☆ 收藏";
                }
                else
                {
                    h.Bg.color = hovered ? SpatialUISkin.PillHover : SpatialUISkin.PillIdle;
                    h.Label.color = SpatialUISkin.TextPrimary;
                }
            }

            for (int i = 0; i < _toolbarButtons.Count; i++)
            {
                var tb = _toolbarButtons[i];
                bool hovered = (i == _hoveredToolbarIdx);
                bool active = tb.IsActive != null && tb.IsActive();
                if (tb.Tag == "sort_dir")
                {
                    tb.Bg.color = hovered ? SpatialUISkin.PillHover : SpatialUISkin.PillIdle;
                    tb.Label.color = SpatialUISkin.TextPrimary;
                }
                else
                {
                    tb.Bg.color = active
                        ? (hovered ? SpatialUISkin.ToggleOnHover : SpatialUISkin.ToggleOn)
                        : (hovered ? SpatialUISkin.GhostHover : Color.clear);
                    tb.Label.color = active ? SpatialUISkin.ToggleOnText : SpatialUISkin.TextSecondary;
                }
            }

            for (int i = 0; i < _itemSlots.Count; i++)
            {
                var slot = _itemSlots[i];
                if (!slot.Root.activeSelf || slot.BoundEntryIndex < 0 || slot.BoundEntryIndex >= _entries.Count) continue;
                var e = _entries[slot.BoundEntryIndex];
                bool hovered = (slot.BoundEntryIndex == _hoveredEntryIndex);
                bool selected = (slot.BoundEntryIndex == _selectedIndex && _hoveredEntryIndex < 0);

                if (_viewMode == BrowserViewMode.Grid)
                {
                    // Card-free floating icons: transparent at rest, soft translucent halo on hover/selection only
                    Color gridHalo = SpatialUISkin.IsDarkTheme
                        ? new Color(1f, 1f, 1f, hovered ? 0.14f : (selected ? 0.09f : 0f))
                        : new Color(0.08f, 0.44f, 0.94f, hovered ? 0.12f : (selected ? 0.07f : 0f));
                    slot.Bg.color = (hovered && !_hoveredStar) ? gridHalo : (selected ? gridHalo : Color.clear);
                }
                else
                {
                    if (e.IsOffline)
                        slot.Bg.color = hovered ? SpatialUISkin.CardSelected : SpatialUISkin.CardOffline;
                    else
                        slot.Bg.color = (hovered && !_hoveredStar) ? SpatialUISkin.CardHover
                            : (selected ? SpatialUISkin.CardSelected : SpatialUISkin.CardIdle);
                }

                if (slot.StarRect.gameObject.activeSelf)
                {
                    bool isFav = e.IsFavoriteItem || _favStore.IsFavorited(e.FullPath);
                    bool starHov = hovered && _hoveredStar;
                    slot.StarBg.color = isFav
                        ? (starHov ? SpatialUISkin.DestructiveIdle : SpatialUISkin.BadgeFavGoldBg)
                        : (starHov ? SpatialUISkin.BadgeFavGoldBg : SpatialUISkin.GhostIdle);
                    slot.StarLabel.color = (isFav && starHov)
                        ? SpatialUISkin.DestructiveText
                        : (isFav || starHov ? SpatialUISkin.BadgeFavGoldText : SpatialUISkin.TextSecondary);
                }
            }

            if (_scrollbarThumbBg != null)
                _scrollbarThumbBg.color = _isDraggingScrollbar ? SpatialUISkin.ScrollbarThumbDrag : SpatialUISkin.ScrollbarThumb;
        }

        private void UpdateListUI()
        {
            bool showFavBtn = IsRealBrowsableDirectory(_currentDirectory);
            if (_hdrFavRect != null)
                _hdrFavRect.gameObject.SetActive(showFavBtn);
            if (_headerPathRect != null)
                _headerPathRect.offsetMax = new Vector2(showFavBtn ? -296f : -170f, -2f);

            if (headerPathText != null)
            {
                string title = _isFavoritesView
                    ? "收藏夹"
                    : (_isMediaStoreView
                        ? "全部视频"
                        : (_currentDirectory == VirtualDrivesPath
                            ? "快捷目录与本地磁盘"
                            : ShortenPathForHeader(_currentDirectory)));
                headerPathText.text = $"<b>{title}</b>";
            }

            if (_countPillText != null && !_isFavoritesView)
                _countPillText.text = $"{_entries.Count} 项";

            if (_sortDirLabel != null)
                _sortDirLabel.text = GetSortDirText();

            for (int i = 0; i < _itemSlots.Count; i++)
                _itemSlots[i].BoundEntryIndex = -1;

            LayoutVisibleItemsAndScrollbar();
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

            if (entry.IsOffline)
            {
                ShowToast($"设备未连接（{entry.SubMetaText}），请插入后点击刷新");
                _favStore.RequestAsyncRefresh(_ =>
                {
                    if (_isFavoritesView) PopulateFavoritesFromCache();
                });
                return;
            }

            if (entry.IsBuiltInChart)
            {
                pipeline?.SelectBuiltInTestChart();
                SetOpen(false);
            }
            else if (entry.IsDirectory)
            {
                if (entry.FullPath == VirtualDrivesPath)
                    OpenPcDrivesList();
                else if (entry.FullPath == VirtualMediaStorePath)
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
            if (!_isMediaStoreView && !_isFavoritesView && _currentDirectory != VirtualDrivesPath)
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

            bool hasToast = !string.IsNullOrEmpty(_toastText) && Time.unscaledTime < _toastUntilTime;
            bool hasVideo = pipeline.IsPlayingVideo;
            if (playbackTrackRect != null)
                playbackTrackRect.gameObject.SetActive(hasVideo && !hasToast);
            if (statusHintText != null)
            {
                statusHintText.gameObject.SetActive(!hasVideo || hasToast);
                statusHintText.text = hasToast
                    ? $"<color={SpatialUISkin.HexAccent}><b>{_toastText}</b></color>"
                    : "支持列表/宫格切换 · 按名称/时间/大小排序 · 移动硬盘自动重连";
            }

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

            if (hasVideo && _playbackFillBg != null)
            {
                float progress = pipeline.VideoDuration > 0.01
                    ? Mathf.Clamp01((float)(pipeline.VideoCurrentTime / pipeline.VideoDuration))
                    : 0f;
                _playbackFillBg.rectTransform.anchorMax = new Vector2(progress, 1f);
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

        private static string FormatDate(long utcTicks)
        {
            if (utcTicks <= 0) return "";
            try
            {
                var dt = new DateTime(utcTicks, DateTimeKind.Utc).ToLocalTime();
                return dt.ToString("yyyy-MM-dd");
            }
            catch { return ""; }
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
