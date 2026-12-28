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
    /// Self-contained World-Space VR File Browser & Video Player Control Panel for PICO Space Pro.
    /// Supports:
    ///   - Android 13-16 MediaStore video scan (works under Scoped Storage!)
    ///   - Direct folder browsing (/sdcard/Movies, /sdcard/Download, /sdcard/DCIM, /sdcard, StreamingAssets)
    ///   - Controller Thumbstick + A/B/Trigger navigation, 3D Controller Laser Pointer, AND Editor Mouse/Keyboard
    ///   - Playback controls (Play/Pause, -15s/+15s seek, timeline bar, stereo layout switcher)
    /// </summary>
    public class VideoFileBrowserUI : MonoBehaviour
    {
        public struct FileEntry
        {
            public string DisplayName;
            public string FullPath;
            public string MetaText;
            public bool IsDirectory;
            public bool IsParentUp;
            public bool IsBuiltInChart;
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
        public float panelDistance = 2.1f;
        public int visibleRows = 8;
        public bool startOpen = false;

        public bool IsOpen { get; private set; }

        private readonly List<FileEntry> _entries = new List<FileEntry>();
        private readonly List<Button> _rowButtons = new List<Button>();
        private readonly List<Graphic> _rowBackgrounds = new List<Graphic>();
        private readonly List<Text> _rowLabels = new List<Text>();
        private Graphic _playbackFillGraphic;

        private string _currentDirectory = "";
        private bool _isMediaStoreView = false;
        private int _selectedIndex = 0;
        private int _scrollOffset = 0;

        // Input debounce
        private bool _prevToggleBtn;
        private bool _prevPrimaryBtn;
        private bool _prevSecondaryBtn;
        private bool _prevTriggerBtn;
        private float _nextStickMoveTime;
        private float _nextUiRefreshTime;

        // Visual laser pointer & 3D hit dot for VR controller clicking & progress scrubbing
        private LineRenderer _laserLine;
        private GameObject _hitCursorDot;
        private int _hoveredRowIndex = -1;
        private bool _isScrubbingBrowserBar;

        private static readonly HashSet<string> VideoExtensions = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            ".mp4", ".mkv", ".mov", ".webm", ".m4v", ".ts", ".avi"
        };

        private static readonly Color RowNormalColor = new Color(1.00f, 1.00f, 1.00f, 0.06f);
        private static readonly Color RowSelectedColor = new Color(0.22f, 0.74f, 0.98f, 0.34f);
        private static readonly Color RowHoverColor = new Color(1.00f, 1.00f, 1.00f, 0.18f);

        private void Awake()
        {
            if (pipeline == null)
                pipeline = FindFirstObjectByType<FoveatedVideoSRPipeline>();
            if (gazeProvider == null)
                gazeProvider = FindFirstObjectByType<EyeGazeProvider>();

            RequestStoragePermission();
            ApplySpatialGlassSkinToBrowser();
            UIFontHelper.ApplyCjkFontToHierarchy(gameObject);
            BuildRowPoolIfNeeded();
            CreateLaserPointer();
        }

        private void ApplySpatialGlassSkinToBrowser()
        {
            if (browserCanvas == null) return;
            SpatialUISkin.EnsureCanvasShaderChannels(browserCanvas);
            Transform root = browserCanvas.transform;

            var bgTf = root.Find("PanelBG");
            if (bgTf != null) SpatialUISkin.AddGlassCard(bgTf.gameObject, SpatialUISkin.GlassDrawerSurface, radiusPx: 32f, borderPx: 1.6f, rimAlpha: 0.28f);

            var headerTf = root.Find("HeaderBar");
            if (headerTf != null) SpatialUISkin.AddGlassCard(headerTf.gameObject, new Color(1f, 1f, 1f, 0.05f), radiusPx: 20f, borderPx: 1.2f, rimAlpha: 0.16f);

            var pbTf = root.Find("PlaybackBar");
            if (pbTf != null) SpatialUISkin.AddGlassCard(pbTf.gameObject, new Color(1f, 1f, 1f, 0.05f), radiusPx: 20f, borderPx: 1.2f, rimAlpha: 0.16f);

            if (playbackTrackRect != null)
                SpatialUISkin.AddPill(playbackTrackRect.gameObject, SpatialUISkin.TrackBg, bordered: false);
            if (playbackProgressFill != null)
            {
                _playbackFillGraphic = SpatialUISkin.AddPill(playbackProgressFill.gameObject, SpatialUISkin.TrackFill, bordered: false);
                playbackProgressFill = null;
            }
            if (playbackKnobRect != null)
                SpatialUISkin.AddCircle(playbackKnobRect.gameObject, Color.white, bordered: false);

            if (shortcutButtons != null)
            {
                for (int i = 0; i < shortcutButtons.Length; i++)
                {
                    if (shortcutButtons[i] == null) continue;
                    bool isClose = shortcutButtons[i].name.Contains("close");
                    bool isPrimary = shortcutButtons[i].name.Contains("all") || shortcutButtons[i].name.Contains("PlayPause");
                    Color tint = isClose
                        ? SpatialUISkin.DestructiveIdle
                        : (isPrimary ? SpatialUISkin.ToggleOn : SpatialUISkin.PillIdle);
                    SpatialUISkin.AddPill(shortcutButtons[i].gameObject, tint, bordered: true);
                }
            }
        }

        private void OnDestroy()
        {
            if (_laserLine != null) Destroy(_laserLine.gameObject);
            if (_hitCursorDot != null) Destroy(_hitCursorDot);
        }

        private Font GetRuntimeFont()
        {
            return UIFontHelper.GetCjkFont(26);
        }

        private void Start()
        {
            SetOpen(startOpen);

            // Start on MediaStore all-videos view on Android, or StreamingAssets/Desktop Videos in Editor
            if (Application.platform == RuntimePlatform.Android)
            {
                OpenMediaStoreAllVideos();
            }
            else
            {
                string defaultDir = GetBestDesktopVideoFolder();
                OpenDirectory(defaultDir);
            }
        }

        private void RequestStoragePermission()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            const string readMediaVideo = "android.permission.READ_MEDIA_VIDEO";
            const string readExtStorage = "android.permission.READ_EXTERNAL_STORAGE";
            if (!Permission.HasUserAuthorizedPermission(readMediaVideo))
            {
                Permission.RequestUserPermission(readMediaVideo);
            }
            if (!Permission.HasUserAuthorizedPermission(readExtStorage))
            {
                Permission.RequestUserPermission(readExtStorage);
            }
#endif
        }

        private static string GetCustomDesktopVideoFolder()
        {
            string envDir = Environment.GetEnvironmentVariable("PICO_FOVEATED_SR_VIDEO_DIR");
            if (!string.IsNullOrEmpty(envDir) && Directory.Exists(envDir))
                return envDir;
            return null;
        }

        private string GetBestDesktopVideoFolder()
        {
            string customDir = GetCustomDesktopVideoFolder();
            if (!string.IsNullOrEmpty(customDir))
                return customDir;

            string myVideos = Environment.GetFolderPath(Environment.SpecialFolder.MyVideos);
            if (!string.IsNullOrEmpty(myVideos) && Directory.Exists(myVideos))
                return myVideos;

            string downloads = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "Downloads");
            if (!string.IsNullOrEmpty(downloads) && Directory.Exists(downloads))
                return downloads;

            return Application.streamingAssetsPath;
        }

        private void CreateLaserPointer()
        {
            var laserObj = new GameObject("BrowserLaserPointer");
            _laserLine = laserObj.AddComponent<LineRenderer>();
            _laserLine.positionCount = 2;
            _laserLine.startWidth = 0.0028f;
            _laserLine.endWidth = 0.0014f;
            _laserLine.useWorldSpace = true;
            _laserLine.material = XRControllerInput.CreateLaserMaterial(new Color(0.20f, 0.92f, 1.0f, 0.86f));
            _laserLine.startColor = new Color(0.20f, 0.92f, 1.0f, 0.86f);
            _laserLine.endColor = new Color(0.85f, 0.97f, 1.0f, 0.95f);
            _laserLine.enabled = false;
            laserObj.SetActive(false);

            _hitCursorDot = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            _hitCursorDot.name = "BrowserLaserCursorDot";
            _hitCursorDot.transform.localScale = Vector3.one * 0.014f;
            var col = _hitCursorDot.GetComponent<Collider>();
            if (col != null) Destroy(col);
            var mr = _hitCursorDot.GetComponent<MeshRenderer>();
            mr.material = XRControllerInput.CreateLaserMaterial(new Color(0.85f, 0.98f, 1.0f, 1.0f));
            mr.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            mr.receiveShadows = false;
            _hitCursorDot.SetActive(false);
        }

        private void BuildRowPoolIfNeeded()
        {
            if (listContainer == null || _rowButtons.Count > 0)
                return;

            Font font = GetRuntimeFont();
            float rowHeight = 52f;
            float spacing = 6f;

            for (int i = 0; i < visibleRows; i++)
            {
                int rowSlot = i;
                var rowObj = new GameObject($"FileRow_{i}");
                rowObj.transform.SetParent(listContainer, false);

                var rt = rowObj.AddComponent<RectTransform>();
                rt.anchorMin = new Vector2(0f, 1f);
                rt.anchorMax = new Vector2(1f, 1f);
                rt.pivot = new Vector2(0.5f, 1f);
                rt.anchoredPosition = new Vector2(0f, -i * (rowHeight + spacing));
                rt.sizeDelta = new Vector2(0f, rowHeight);

                var bg = SpatialUISkin.AddPill(rowObj, RowNormalColor, bordered: true);

                var btn = rowObj.AddComponent<Button>();
                btn.targetGraphic = bg;
                btn.onClick.AddListener(() => OnRowClicked(rowSlot));

                var txtObj = new GameObject("Label");
                txtObj.transform.SetParent(rowObj.transform, false);
                var txt = txtObj.AddComponent<Text>();
                txt.font = font;
                txt.fontSize = 26;
                txt.color = Color.white;
                txt.alignment = TextAnchor.MiddleLeft;
                txt.supportRichText = true;
                txt.horizontalOverflow = HorizontalWrapMode.Overflow;
                var txtRt = txtObj.GetComponent<RectTransform>();
                txtRt.anchorMin = Vector2.zero;
                txtRt.anchorMax = Vector2.one;
                txtRt.offsetMin = new Vector2(18f, 4f);
                txtRt.offsetMax = new Vector2(-18f, -4f);

                _rowButtons.Add(btn);
                _rowBackgrounds.Add(bg);
                _rowLabels.Add(txt);
            }
        }

        public void ToggleOpen()
        {
            SetOpen(!IsOpen);
        }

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

        public void SetOpen(bool open)
        {
            IsOpen = open;
            if (browserCanvas != null)
            {
                browserCanvas.gameObject.SetActive(open);
            }
            HideLaser();
            if (open)
            {
                PositionPanelInFrontOfUser();
                RefreshCurrentView();
            }
        }

        private void PositionPanelInFrontOfUser()
        {
            Camera cam = gazeProvider != null && gazeProvider.xrCamera != null ? gazeProvider.xrCamera : Camera.main;
            if (cam == null || browserCanvas == null) return;

            Vector3 forward = cam.transform.forward;
            forward.y = Mathf.Clamp(forward.y, -0.35f, 0.35f);
            if (forward.sqrMagnitude < 0.001f) forward = Vector3.forward;
            forward.Normalize();

            browserCanvas.transform.position = cam.transform.position + forward * panelDistance;
            browserCanvas.transform.rotation = Quaternion.LookRotation(forward, Vector3.up);
        }

        public void OpenMediaStoreAllVideos()
        {
            _isMediaStoreView = true;
            _currentDirectory = "MediaStore://Videos";
            _entries.Clear();

            _entries.Add(new FileEntry
            {
                DisplayName = "[测试图] 内置 4K 模拟 8K 全景西门子星测试图",
                FullPath = "",
                MetaText = "内置",
                IsBuiltInChart = true
            });

#if UNITY_ANDROID && !UNITY_EDITOR
            RequestStoragePermission();
            QueryAndroidMediaStoreVideos(_entries);
            // Also scan standard folders in case MediaStore hasn't indexed newly copied files yet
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

            _selectedIndex = 0;
            _scrollOffset = 0;
            UpdateListUI();
        }

        public void OpenDirectory(string dirPath)
        {
            _isMediaStoreView = false;
            _entries.Clear();

            if (string.IsNullOrEmpty(dirPath) || !Directory.Exists(dirPath))
            {
                dirPath = Application.platform == RuntimePlatform.Android
                    ? "/sdcard"
                    : GetBestDesktopVideoFolder();
            }

            _currentDirectory = dirPath;

            // Always keep a quick switch to built-in test chart
            _entries.Add(new FileEntry
            {
                DisplayName = "[测试图] 内置全景分辨率测试图",
                FullPath = "",
                MetaText = "内置",
                IsBuiltInChart = true
            });

            // Parent directory entry
            try
            {
                DirectoryInfo parent = Directory.GetParent(dirPath);
                if (parent != null)
                {
                    _entries.Add(new FileEntry
                    {
                        DisplayName = "[..] 返回上一级目录",
                        FullPath = parent.FullName,
                        MetaText = "上级",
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
                        DisplayName = $"[文件夹] {name}/",
                        FullPath = d,
                        MetaText = "目录",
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
                        DisplayName = $"[视频] {Path.GetFileName(f)}",
                        FullPath = f,
                        MetaText = FormatFileSize(bytes),
                        IsDirectory = false
                    });
                }
            }
            catch (Exception ex)
            {
                if (statusHintText != null)
                    statusHintText.text = $"读取目录失败: {ex.Message}（请允许视频存储权限或点击「全部视频」）";
            }

            _selectedIndex = 0;
            _scrollOffset = 0;
            UpdateListUI();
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
                        OpenDirectory("/sdcard");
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
            else
                OpenDirectory(_currentDirectory);
        }

        private void OpenPcDrivesList()
        {
            _isMediaStoreView = false;
            _currentDirectory = "PC://Drives";
            _entries.Clear();
            _entries.Add(new FileEntry
            {
                DisplayName = "[测试图] 内置全景分辨率测试图",
                FullPath = "",
                MetaText = "内置",
                IsBuiltInChart = true
            });
            string customDir = GetCustomDesktopVideoFolder();
            if (!string.IsNullOrEmpty(customDir))
            {
                _entries.Add(new FileEntry
                {
                    DisplayName = $"[快捷目录] {Path.GetFileName(customDir)}",
                    FullPath = customDir,
                    MetaText = "自定义",
                    IsDirectory = true
                });
            }
            string myVideos = Environment.GetFolderPath(Environment.SpecialFolder.MyVideos);
            if (!string.IsNullOrEmpty(myVideos) && Directory.Exists(myVideos))
            {
                _entries.Add(new FileEntry
                {
                    DisplayName = "[快捷目录] Videos",
                    FullPath = myVideos,
                    MetaText = "系统视频",
                    IsDirectory = true
                });
            }
            try
            {
                foreach (var d in DriveInfo.GetDrives())
                {
                    if (!d.IsReady) continue;
                    _entries.Add(new FileEntry
                    {
                        DisplayName = $"[磁盘] {d.Name} ({d.VolumeLabel})",
                        FullPath = d.RootDirectory.FullName,
                        MetaText = $"可用 {FormatFileSize(d.AvailableFreeSpace)}",
                        IsDirectory = true
                    });
                }
            }
            catch { }
            _selectedIndex = 0;
            _scrollOffset = 0;
            UpdateListUI();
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
                        DisplayName = $"[视频] {Path.GetFileName(f)}",
                        FullPath = f,
                        MetaText = $"{FormatFileSize(bytes)} · {Path.GetFileName(dirPath)}",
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

                            // Prefer direct path if readable, else content:// URI (works under Android 14-16 Scoped Storage!)
                            string playableUrl = (!string.IsNullOrEmpty(filePath) && File.Exists(filePath))
                                ? filePath
                                : (mediaId >= 0 ? $"content://media/external/video/media/{mediaId}" : filePath);

                            if (string.IsNullOrEmpty(playableUrl)) continue;

                            target.Add(new FileEntry
                            {
                                DisplayName = $"[视频] {displayName}",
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

            UpdateControllerRayPointer();
            HandleNavigationInput();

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

            if (Keyboard.current != null)
            {
                if (Keyboard.current.mKey.wasPressedThisFrame || Keyboard.current.tabKey.wasPressedThisFrame)
                    togglePressed = true;
            }

            var input = XRControllerInput.Instance;
            bool combined = input.LeftPrimaryDown || input.LeftMenuDown;
            if (combined && !_prevToggleBtn)
                togglePressed = true;
            _prevToggleBtn = combined;

            if (togglePressed)
            {
                ToggleOpen();
            }
        }

        private void HandleNavigationInput()
        {
            if (Keyboard.current != null)
            {
                if (Keyboard.current.upArrowKey.wasPressedThisFrame || Keyboard.current.wKey.wasPressedThisFrame)
                    MoveSelection(-1);
                if (Keyboard.current.downArrowKey.wasPressedThisFrame || Keyboard.current.sKey.wasPressedThisFrame)
                    MoveSelection(1);
                if (Keyboard.current.enterKey.wasPressedThisFrame || Keyboard.current.numpadEnterKey.wasPressedThisFrame)
                    ActivateEntry(_selectedIndex);
                if (Keyboard.current.backspaceKey.wasPressedThisFrame || Keyboard.current.escapeKey.wasPressedThisFrame)
                    NavigateBackOrClose();
                if (Keyboard.current.leftArrowKey.wasPressedThisFrame)
                    pipeline?.SeekRelative(-15.0);
                if (Keyboard.current.rightArrowKey.wasPressedThisFrame)
                    pipeline?.SeekRelative(15.0);
                if (Keyboard.current.pKey.wasPressedThisFrame)
                    pipeline?.TogglePlayPause();
            }

            var input = XRControllerInput.Instance;
            Vector2 stick = input.RightStick;
            bool primary = input.RightPrimaryDown;
            bool secondary = input.RightSecondaryDown;
            bool trigger = input.RightTriggerDown;

            if (Time.unscaledTime >= _nextStickMoveTime)
            {
                if (stick.y > 0.55f)
                {
                    MoveSelection(-1);
                    _nextStickMoveTime = Time.unscaledTime + 0.18f;
                }
                else if (stick.y < -0.55f)
                {
                    MoveSelection(1);
                    _nextStickMoveTime = Time.unscaledTime + 0.18f;
                }
                else if (stick.x > 0.65f)
                {
                    pipeline?.SeekRelative(15.0);
                    _nextStickMoveTime = Time.unscaledTime + 0.35f;
                }
                else if (stick.x < -0.65f)
                {
                    pipeline?.SeekRelative(-15.0);
                    _nextStickMoveTime = Time.unscaledTime + 0.35f;
                }
            }

            if (primary && !_prevPrimaryBtn)
            {
                ActivateEntry(_hoveredRowIndex >= 0 ? _hoveredRowIndex : _selectedIndex);
            }
            if (trigger && !_prevTriggerBtn)
            {
                if (TryStartOrUpdateBrowserScrub(true))
                {
                    // Started dragging progress bar
                }
                else if (!TryClickHoveredShortcut())
                {
                    ActivateEntry(_hoveredRowIndex >= 0 ? _hoveredRowIndex : _selectedIndex);
                }
            }
            else if (trigger && _isScrubbingBrowserBar)
            {
                TryStartOrUpdateBrowserScrub(false);
            }
            else if (!trigger)
            {
                _isScrubbingBrowserBar = false;
            }
            if (secondary && !_prevSecondaryBtn)
            {
                NavigateBackOrClose();
            }

            _prevPrimaryBtn = primary;
            _prevSecondaryBtn = secondary;
            _prevTriggerBtn = trigger;
        }

        private void UpdateControllerRayPointer()
        {
            _hoveredRowIndex = -1;
            if (!IsOpen || browserCanvas == null || _laserLine == null)
            {
                HideLaser();
                return;
            }

            Camera cam = gazeProvider != null && gazeProvider.xrCamera != null ? gazeProvider.xrCamera : Camera.main;
            if (!XRControllerInput.Instance.TryGetRightAimRay(cam, out Ray ray))
            {
                _laserLine.enabled = false;
                _laserLine.gameObject.SetActive(false);
                if (_hitCursorDot != null) _hitCursorDot.SetActive(false);
                return;
            }

            Plane canvasPlane = new Plane(-browserCanvas.transform.forward, browserCanvas.transform.position);
            if (canvasPlane.Raycast(ray, out float enter) && enter > 0.1f && enter < 8f)
            {
                Vector3 hitWorld = ray.GetPoint(enter);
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

                for (int i = 0; i < _rowButtons.Count; i++)
                {
                    if (!_rowButtons[i].gameObject.activeSelf) continue;
                    var rt = _rowButtons[i].GetComponent<RectTransform>();
                    Vector3 localPt = rt.InverseTransformPoint(hitWorld);
                    if (rt.rect.Contains(new Vector2(localPt.x, localPt.y)))
                    {
                        _hoveredRowIndex = _scrollOffset + i;
                        break;
                    }
                }
                RefreshRowColors();
            }
            else
            {
                _laserLine.enabled = false;
                _laserLine.gameObject.SetActive(false);
                if (_hitCursorDot != null) _hitCursorDot.SetActive(false);
            }
        }

        private bool TryStartOrUpdateBrowserScrub(bool isInitialPress)
        {
            if (playbackTrackRect == null || pipeline == null || _laserLine == null || !_laserLine.enabled)
                return false;

            Vector3 hitWorld = _laserLine.GetPosition(1);
            Vector3 lp = playbackTrackRect.InverseTransformPoint(hitWorld);
            Rect r = playbackTrackRect.rect;
            bool onTrack = lp.x >= r.xMin - 16f && lp.x <= r.xMax + 16f && lp.y >= r.yMin - 28f && lp.y <= r.yMax + 28f;

            if (isInitialPress && !onTrack)
                return false;

            _isScrubbingBrowserBar = true;
            float t = Mathf.InverseLerp(r.xMin, r.xMax, lp.x);
            pipeline.SeekNormalized(t);
            return true;
        }

        private bool TryClickHoveredShortcut()
        {
            if (shortcutButtons == null || browserCanvas == null || _laserLine == null || !_laserLine.enabled)
                return false;

            Vector3 hitWorld = _laserLine.GetPosition(1);
            for (int i = 0; i < shortcutButtons.Length; i++)
            {
                var btn = shortcutButtons[i];
                if (btn == null || !btn.gameObject.activeSelf) continue;
                var rt = btn.GetComponent<RectTransform>();
                Vector3 localPt = rt.InverseTransformPoint(hitWorld);
                if (rt.rect.Contains(new Vector2(localPt.x, localPt.y)))
                {
                    btn.onClick.Invoke();
                    return true;
                }
            }
            return false;
        }

        private void MoveSelection(int delta)
        {
            if (_entries.Count == 0) return;
            _selectedIndex = Mathf.Clamp(_selectedIndex + delta, 0, _entries.Count - 1);

            if (_selectedIndex < _scrollOffset)
                _scrollOffset = _selectedIndex;
            else if (_selectedIndex >= _scrollOffset + visibleRows)
                _scrollOffset = _selectedIndex - visibleRows + 1;

            UpdateListUI();
        }

        private void OnRowClicked(int rowSlot)
        {
            int entryIdx = _scrollOffset + rowSlot;
            if (entryIdx < 0 || entryIdx >= _entries.Count) return;
            _selectedIndex = entryIdx;
            ActivateEntry(entryIdx);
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
                OpenDirectory(entry.FullPath);
            }
            else
            {
                pipeline?.LoadAndPlayVideo(entry.FullPath, entry.DisplayName.Replace("[视频] ", "").Replace("[VID] ", ""), autoDetectLayout: true);
                SetOpen(false);
            }
        }

        private void NavigateBackOrClose()
        {
            if (!_isMediaStoreView)
            {
                try
                {
                    DirectoryInfo parent = Directory.GetParent(_currentDirectory);
                    if (parent != null && _currentDirectory != "/sdcard")
                    {
                        OpenDirectory(parent.FullName);
                        return;
                    }
                }
                catch { }
            }
            SetOpen(false);
        }

        private void UpdateListUI()
        {
            if (headerPathText != null)
            {
                string title = _isMediaStoreView
                    ? $"全部视频（自动扫描头显媒体库 + 常用目录）— 共 {Mathf.Max(0, _entries.Count - 1)} 个视频"
                    : $"当前目录: {_currentDirectory}";
                headerPathText.text = $"<b>{title}</b>";
            }

            if (statusHintText != null)
            {
                statusHintText.text =
                    $"第 {(_entries.Count > 0 ? _selectedIndex + 1 : 0)}/{_entries.Count} 项  |  " +
                    $"[摇杆上下/↑↓] 选择  [A/扳机/Enter] 播放或进入  [B/Esc] 返回/关闭  [左手X/Menu/M] 开关面板";
            }

            for (int i = 0; i < _rowButtons.Count; i++)
            {
                int entryIdx = _scrollOffset + i;
                if (entryIdx < _entries.Count)
                {
                    _rowButtons[i].gameObject.SetActive(true);
                    var e = _entries[entryIdx];
                    string colorTag = e.IsBuiltInChart ? "#66FFCC" : (e.IsDirectory ? "#FFD666" : "#FFFFFF");
                    string nameTrimmed = e.DisplayName.Length > 52
                        ? e.DisplayName.Substring(0, 49) + "..."
                        : e.DisplayName;
                    _rowLabels[i].text = $"<color={colorTag}>{nameTrimmed}</color>   <color=#9EB6CC><size=22>({e.MetaText})</size></color>";
                }
                else
                {
                    _rowButtons[i].gameObject.SetActive(false);
                }
            }

            RefreshRowColors();
            UpdatePlaybackBarUI();
        }

        private void RefreshRowColors()
        {
            for (int i = 0; i < _rowBackgrounds.Count; i++)
            {
                int entryIdx = _scrollOffset + i;
                if (entryIdx == _selectedIndex)
                    _rowBackgrounds[i].color = RowSelectedColor;
                else if (entryIdx == _hoveredRowIndex)
                    _rowBackgrounds[i].color = RowHoverColor;
                else
                    _rowBackgrounds[i].color = RowNormalColor;
            }
        }

        private void UpdatePlaybackBarUI()
        {
            if (pipeline == null) return;

            if (playbackInfoText != null)
            {
                string state = pipeline.IsPlayingVideo
                    ? (pipeline.IsVideoPaused ? "已暂停" : "播放中")
                    : "测试图";
                string layoutLabel = pipeline.videoLayout switch
                {
                    PanoramicVideoLayout.Mono360 => "360° 2D全景",
                    PanoramicVideoLayout.Stereo180_SBS => "VR180 左右3D",
                    PanoramicVideoLayout.Stereo360_OverUnder => "360° 上下3D",
                    _ => pipeline.videoLayout.ToString()
                };
                playbackInfoText.text =
                    $"当前: <b>{pipeline.ActiveMediaLabel}</b>  |  {state}  |  {FormatTime(pipeline.VideoCurrentTime)} / {FormatTime(pipeline.VideoDuration)}  |  {layoutLabel}";
            }

            Graphic fill = _playbackFillGraphic != null ? _playbackFillGraphic : playbackProgressFill;
            if (fill != null)
            {
                float progress = pipeline.VideoDuration > 0.01
                    ? Mathf.Clamp01((float)(pipeline.VideoCurrentTime / pipeline.VideoDuration))
                    : 0f;
                var rt = fill.rectTransform;
                rt.anchorMax = new Vector2(progress, 1f);
                if (playbackKnobRect != null)
                {
                    playbackKnobRect.anchorMin = new Vector2(progress, 0.5f);
                    playbackKnobRect.anchorMax = new Vector2(progress, 0.5f);
                    playbackKnobRect.anchoredPosition = Vector2.zero;
                }
            }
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
