using System.Collections.Generic;
using UnityEditor;
using UnityEditor.Events;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.InputSystem.UI;
using UnityEngine.SceneManagement;
using UnityEngine.UI;
using UnityEngine.Video;
using UnityEngine.XR.OpenXR;
using UnityEngine.XR.OpenXR.Features.Interactions;

namespace PicoFoveatedSR.Editor
{
    public static class FoveatedSRDemoSetup
    {
        private const string DemoScenePath = "Assets/Scenes/SampleScene.unity";

        [MenuItem("PICO Foveated SR/Setup Demo Scene & Enable Eye Gaze")]
        public static void SetupDemoScene()
        {
            EnableOpenXREyeGaze();
            ConfigureScene();
        }

        public static void EnableOpenXREyeGaze()
        {
            EnableEyeGazeForGroup(BuildTargetGroup.Android);
            EnableEyeGazeForGroup(BuildTargetGroup.Standalone);
#if ENABLE_PICO_OPENXR_SDK
            var picoOxrCfg = ByteDance.PICO.OpenXR.PXR_OpenXRProjectSetting.GetProjectConfig();
            if (picoOxrCfg != null)
            {
                picoOxrCfg.isEyeTracking = true;
                picoOxrCfg.isEyeTrackingCalibration = true;
                EditorUtility.SetDirty(picoOxrCfg);
                Debug.Log("[FoveatedSR] Enabled PXR_OpenXRProjectSetting.isEyeTracking = true.");
            }
#endif
            AssetDatabase.SaveAssets();
        }

        private static void EnableEyeGazeForGroup(BuildTargetGroup group)
        {
            var settings = OpenXRSettings.GetSettingsForBuildTargetGroup(group);
            if (settings == null)
            {
                Debug.LogWarning($"[FoveatedSR] OpenXRSettings not found for {group}.");
                return;
            }

            var eyeGaze = settings.GetFeature<EyeGazeInteraction>();
            if (eyeGaze != null && !eyeGaze.enabled)
            {
                eyeGaze.enabled = true;
                EditorUtility.SetDirty(eyeGaze);
                EditorUtility.SetDirty(settings);
                Debug.Log($"[FoveatedSR] Enabled OpenXR EyeGazeInteraction for {group}.");
            }
        }

        private static void ConfigureScene()
        {
            Scene scene = EditorSceneManager.OpenScene(DemoScenePath, OpenSceneMode.Single);

            DestroyIfFound("FoveatedVideoSR_Rig");
            DestroyIfFound("FoveatedSR_HUD");
            DestroyIfFound("FoveatedSR_FileBrowser");

            EnsureEventSystem();

            Camera mainCam = Camera.main;
            Transform xrOriginTf = null;
            var xrOriginObj = GameObject.Find("XR Origin (VR)");
            if (xrOriginObj != null) xrOriginTf = xrOriginObj.transform;
            if (mainCam == null && xrOriginTf != null)
                mainCam = xrOriginTf.GetComponentInChildren<Camera>(true);

            if (mainCam != null)
            {
                mainCam.clearFlags = CameraClearFlags.SolidColor;
                mainCam.backgroundColor = Color.black;
                mainCam.farClipPlane = 200f;
            }

            Font uiFont = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");

            // 1. Create FoveatedVideoSR Rig + Viewing Sphere
            var rigObj = new GameObject("FoveatedVideoSR_Rig");
            var gazeProvider = rigObj.AddComponent<EyeGazeProvider>();
            gazeProvider.xrOrigin = xrOriginTf;
            gazeProvider.xrCamera = mainCam;

            var videoPlayer = rigObj.AddComponent<VideoPlayer>();
            videoPlayer.playOnAwake = false;
            videoPlayer.renderMode = VideoRenderMode.APIOnly;
            videoPlayer.isLooping = true;

            var sphereObj = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            sphereObj.name = "PanoramicVideoSphere";
            sphereObj.transform.SetParent(rigObj.transform, false);
            sphereObj.transform.localScale = Vector3.one * 80f;
            var col = sphereObj.GetComponent<Collider>();
            if (col != null) Object.DestroyImmediate(col);

            var sphereRenderer = sphereObj.GetComponent<MeshRenderer>();
            sphereRenderer.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            sphereRenderer.receiveShadows = false;

            var pipeline = rigObj.AddComponent<FoveatedVideoSRPipeline>();
            pipeline.gazeProvider = gazeProvider;
            pipeline.panoramaSphereRenderer = sphereRenderer;
            pipeline.videoPlayer = videoPlayer;
            pipeline.reprojectShader = Shader.Find("PicoFoveatedSR/FoveatedReproject");
            pipeline.superResShader = Shader.Find("PicoFoveatedSR/FoveatedSuperRes");
            pipeline.compositeShader = Shader.Find("PicoFoveatedSR/FoveatedPanoramaComposite");

            // 2. Create World-Space VR File Browser & Playback Panel (Full Chinese)
            var browser = BuildFileBrowserUI(pipeline, gazeProvider, uiFont, mainCam);
            pipeline.fileBrowser = browser;

            // 3. Create crisp World-Space Bottom HUD with Interactive Progress Bar & Chinese Controls
            BuildBottomHudUI(pipeline, gazeProvider, browser, uiFont, mainCam);

            EditorSceneManager.MarkSceneDirty(scene);
            EditorSceneManager.SaveScene(scene);

            EditorBuildSettings.scenes = new[]
            {
                new EditorBuildSettingsScene(DemoScenePath, true)
            };

            AssetDatabase.SaveAssets();
            Debug.Log("[FoveatedSR] Demo scene, Chinese UI, interactive progress bar & Eye Gaze configured successfully!");
        }

        private static void BuildBottomHudUI(
            FoveatedVideoSRPipeline pipeline,
            EyeGazeProvider gazeProvider,
            VideoFileBrowserUI browser,
            Font uiFont,
            Camera mainCam)
        {
            var hudObj = new GameObject("FoveatedSR_HUD");
            var hudCanvas = hudObj.AddComponent<Canvas>();
            hudCanvas.renderMode = RenderMode.WorldSpace;
            hudCanvas.worldCamera = mainCam;
            hudObj.AddComponent<GraphicRaycaster>();

            var hudScaler = hudObj.AddComponent<CanvasScaler>();
            hudScaler.dynamicPixelsPerUnit = 3f;

            var hudRect = hudObj.GetComponent<RectTransform>();
            hudRect.sizeDelta = new Vector2(1560f, 340f);
            hudRect.localScale = Vector3.one * 0.00098f;

            var bgObj = CreatePanel("Background", hudObj.transform, new Color(0.03f, 0.06f, 0.11f, 0.88f));
            StretchFull(bgObj.GetComponent<RectTransform>());

            // Top 3-line status summary
            var textObj = CreateText("StatusText", hudObj.transform, uiFont, 27, TextAnchor.UpperLeft,
                "PICO Space Pro — 注视点视频超分初始化中...");
            var txtRect = textObj.GetComponent<RectTransform>();
            txtRect.anchorMin = new Vector2(0f, 1f);
            txtRect.anchorMax = new Vector2(1f, 1f);
            txtRect.pivot = new Vector2(0.5f, 1f);
            txtRect.anchoredPosition = new Vector2(0f, -18f);
            txtRect.sizeDelta = new Vector2(-56f, 128f);
            textObj.GetComponent<Text>().lineSpacing = 1.22f;

            // Interactive Progress Bar Row (Y = -162)
            var trackObj = CreatePanel("HudProgressTrack", hudObj.transform, new Color(0.16f, 0.23f, 0.32f, 1f));
            var trackRt = trackObj.GetComponent<RectTransform>();
            trackRt.anchorMin = new Vector2(0f, 1f);
            trackRt.anchorMax = new Vector2(1f, 1f);
            trackRt.pivot = new Vector2(0.5f, 1f);
            trackRt.anchoredPosition = new Vector2(-160f, -162f);
            trackRt.sizeDelta = new Vector2(-380f, 22f);

            var fillObj = CreatePanel("HudProgressFill", trackObj.transform, new Color(0.18f, 0.86f, 1.0f, 1f));
            var fillRt = fillObj.GetComponent<RectTransform>();
            fillRt.anchorMin = Vector2.zero;
            fillRt.anchorMax = new Vector2(0f, 1f);
            fillRt.offsetMin = Vector2.zero;
            fillRt.offsetMax = Vector2.zero;

            var knobObj = CreatePanel("HudProgressKnob", trackObj.transform, Color.white);
            var knobRt = knobObj.GetComponent<RectTransform>();
            knobRt.anchorMin = new Vector2(0f, 0.5f);
            knobRt.anchorMax = new Vector2(0f, 0.5f);
            knobRt.pivot = new Vector2(0.5f, 0.5f);
            knobRt.sizeDelta = new Vector2(20f, 34f);
            knobRt.anchoredPosition = Vector2.zero;

            var timeTextObj = CreateText("HudTimeText", hudObj.transform, uiFont, 25, TextAnchor.MiddleRight,
                "00:00 / 00:00");
            var timeRt = timeTextObj.GetComponent<RectTransform>();
            timeRt.anchorMin = new Vector2(1f, 1f);
            timeRt.anchorMax = new Vector2(1f, 1f);
            timeRt.pivot = new Vector2(1f, 1f);
            timeRt.anchoredPosition = new Vector2(-28f, -153f);
            timeRt.sizeDelta = new Vector2(290f, 40f);
            timeTextObj.GetComponent<Text>().color = new Color(0.85f, 0.94f, 1f, 1f);

            var hudCtrl = hudObj.AddComponent<FoveatedHUDController>();
            hudCtrl.pipeline = pipeline;
            hudCtrl.gazeProvider = gazeProvider;
            hudCtrl.fileBrowser = browser;
            hudCtrl.hudCanvas = hudCanvas;
            hudCtrl.statusText = textObj.GetComponent<Text>();
            hudCtrl.timeText = timeTextObj.GetComponent<Text>();
            hudCtrl.progressTrackRect = trackRt;
            hudCtrl.progressFillImage = fillObj.GetComponent<Image>();
            hudCtrl.progressKnobRect = knobRt;

            // Add mouse click/drag EventTrigger for Editor testing too
            var trigger = trackObj.AddComponent<EventTrigger>();
            AddEventTriggerListener(trigger, EventTriggerType.PointerDown, hudCtrl.OnProgressBarPointerEvent);
            AddEventTriggerListener(trigger, EventTriggerType.Drag, hudCtrl.OnProgressBarPointerEvent);

            // Bottom Quick Action Buttons Row (Y = -210) — All 10 buttons fit cleanly inside 1560px canvas
            var quickBtns = new List<Button>();
            float qx = 24f;
            float qy = -210f;
            float qh = 54f;
            float gap = 10f;

            var bFiles = CreateActionButton("HudBtn_Files", hudObj.transform, uiFont, "选择视频",
                new Color(0.11f, 0.44f, 0.66f, 0.96f), new Vector2(qx, qy), new Vector2(146f, qh));
            UnityEventTools.AddPersistentListener(bFiles.onClick, browser.ToggleOpen);
            quickBtns.Add(bFiles);
            qx += 146f + gap;

            var bPlay = CreateActionButton("HudBtn_PlayPause", hudObj.transform, uiFont, "暂停",
                new Color(0.14f, 0.36f, 0.48f, 0.96f), new Vector2(qx, qy), new Vector2(110f, qh));
            UnityEventTools.AddPersistentListener(bPlay.onClick, pipeline.TogglePlayPause);
            hudCtrl.playPauseButtonLabel = bPlay.GetComponentInChildren<Text>();
            quickBtns.Add(bPlay);
            qx += 110f + gap;

            var bBack = CreateActionButton("HudBtn_SeekBack", hudObj.transform, uiFont, "-15秒",
                new Color(0.16f, 0.25f, 0.36f, 0.96f), new Vector2(qx, qy), new Vector2(114f, qh));
            UnityEventTools.AddPersistentListener(bBack.onClick, pipeline.SeekBack15);
            quickBtns.Add(bBack);
            qx += 114f + gap;

            var bFwd = CreateActionButton("HudBtn_SeekFwd", hudObj.transform, uiFont, "+15秒",
                new Color(0.16f, 0.25f, 0.36f, 0.96f), new Vector2(qx, qy), new Vector2(114f, qh));
            UnityEventTools.AddPersistentListener(bFwd.onClick, pipeline.SeekForward15);
            quickBtns.Add(bFwd);
            qx += 114f + gap;

            var bSr = CreateActionButton("HudBtn_SRMode", hudObj.transform, uiFont, "切换超分模型",
                new Color(0.12f, 0.44f, 0.48f, 0.96f), new Vector2(qx, qy), new Vector2(182f, qh));
            UnityEventTools.AddPersistentListener(bSr.onClick, pipeline.CycleSRMode);
            quickBtns.Add(bSr);
            qx += 182f + gap;

            var bAiSz = CreateActionButton("HudBtn_AISize", hudObj.transform, uiFont, "AI输入:192",
                new Color(0.16f, 0.36f, 0.56f, 0.96f), new Vector2(qx, qy), new Vector2(162f, qh));
            UnityEventTools.AddPersistentListener(bAiSz.onClick, pipeline.CycleNeuralPatchSize);
            hudCtrl.neuralSizeButtonLabel = bAiSz.GetComponentInChildren<Text>();
            quickBtns.Add(bAiSz);
            qx += 162f + gap;

            var bSplit = CreateActionButton("HudBtn_SplitAB", hudObj.transform, uiFont, "A/B对比",
                new Color(0.26f, 0.32f, 0.48f, 0.96f), new Vector2(qx, qy), new Vector2(142f, qh));
            UnityEventTools.AddPersistentListener(bSplit.onClick, pipeline.ToggleSplitAB);
            quickBtns.Add(bSplit);
            qx += 142f + gap;

            var bLayout = CreateActionButton("HudBtn_Layout", hudObj.transform, uiFont, "切换3D",
                new Color(0.24f, 0.30f, 0.44f, 0.96f), new Vector2(qx, qy), new Vector2(138f, qh));
            UnityEventTools.AddPersistentListener(bLayout.onClick, pipeline.CycleVideoLayout);
            quickBtns.Add(bLayout);
            qx += 138f + gap;

            var bRing = CreateActionButton("HudBtn_Ring", hudObj.transform, uiFont, "注视环",
                new Color(0.22f, 0.26f, 0.36f, 0.96f), new Vector2(qx, qy), new Vector2(114f, qh));
            UnityEventTools.AddPersistentListener(bRing.onClick, pipeline.ToggleFovealRing);
            quickBtns.Add(bRing);
            qx += 114f + gap;

            var bDepth = CreateActionButton("HudBtn_RingDepth", hudObj.transform, uiFont, "环距:1.5m",
                new Color(0.16f, 0.34f, 0.52f, 0.96f), new Vector2(qx, qy), new Vector2(152f, qh));
            UnityEventTools.AddPersistentListener(bDepth.onClick, pipeline.CycleRingDepth);
            hudCtrl.ringDepthButtonLabel = bDepth.GetComponentInChildren<Text>();
            quickBtns.Add(bDepth);

            hudCtrl.quickButtons = quickBtns.ToArray();

            // Shortcut hint footer line
            var hintObj = CreateText("HudFooterHint", hudObj.transform, uiFont, 21, TextAnchor.MiddleLeft,
                "提示: [右手扳机] 拖进度条/点按钮  |  [左摇杆上下] 调环远近(0.4–15m)  [左摇杆左右] ±10秒  [左手扳机] A/B对比  [左手X] 选视频  [右手A] 超分");
            var hintRt = hintObj.GetComponent<RectTransform>();
            hintRt.anchorMin = new Vector2(0f, 0f);
            hintRt.anchorMax = new Vector2(1f, 0f);
            hintRt.pivot = new Vector2(0.5f, 0f);
            hintRt.anchoredPosition = new Vector2(0f, 12f);
            hintRt.sizeDelta = new Vector2(-56f, 38f);
            hintObj.GetComponent<Text>().color = new Color(0.70f, 0.82f, 0.92f, 1f);
        }

        private static VideoFileBrowserUI BuildFileBrowserUI(
            FoveatedVideoSRPipeline pipeline,
            EyeGazeProvider gazeProvider,
            Font uiFont,
            Camera mainCam)
        {
            var rootObj = new GameObject("FoveatedSR_FileBrowser");
            var browser = rootObj.AddComponent<VideoFileBrowserUI>();
            browser.pipeline = pipeline;
            browser.gazeProvider = gazeProvider;
            browser.startOpen = false;

            var canvasObj = new GameObject("BrowserCanvas");
            canvasObj.transform.SetParent(rootObj.transform, false);
            var canvas = canvasObj.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.WorldSpace;
            canvas.worldCamera = mainCam;
            canvasObj.AddComponent<GraphicRaycaster>();

            var scaler = canvasObj.AddComponent<CanvasScaler>();
            scaler.dynamicPixelsPerUnit = 3f;

            var canvasRect = canvasObj.GetComponent<RectTransform>();
            canvasRect.sizeDelta = new Vector2(1320f, 820f);
            canvasRect.localScale = Vector3.one * 0.00115f;
            canvasRect.position = new Vector3(0f, 1.4f, 2.1f);

            var panelBg = CreatePanel("PanelBG", canvasObj.transform, new Color(0.04f, 0.07f, 0.13f, 0.94f));
            StretchFull(panelBg.GetComponent<RectTransform>());

            var headerBar = CreatePanel("HeaderBar", canvasObj.transform, new Color(0.07f, 0.13f, 0.22f, 0.96f));
            var headerRt = headerBar.GetComponent<RectTransform>();
            headerRt.anchorMin = new Vector2(0f, 1f);
            headerRt.anchorMax = new Vector2(1f, 1f);
            headerRt.pivot = new Vector2(0.5f, 1f);
            headerRt.anchoredPosition = Vector2.zero;
            headerRt.sizeDelta = new Vector2(0f, 72f);

            var headerTextObj = CreateText("HeaderPathText", headerBar.transform, uiFont, 29, TextAnchor.MiddleLeft,
                "<b>PICO 视频文件浏览器</b>");
            StretchFull(headerTextObj.GetComponent<RectTransform>(), 28f, 8f, 28f, 8f);

            // Shortcut button bar (Full Chinese)
            var shortcutDefs = new (string label, string actionTag, Color color)[]
            {
                ("全部视频", "all", new Color(0.11f, 0.42f, 0.62f, 0.95f)),
                ("电影目录", "movies", new Color(0.15f, 0.24f, 0.36f, 0.95f)),
                ("下载目录", "download", new Color(0.15f, 0.24f, 0.36f, 0.95f)),
                ("相册目录", "dcim", new Color(0.15f, 0.24f, 0.36f, 0.95f)),
                ("根目录", "root", new Color(0.15f, 0.24f, 0.36f, 0.95f)),
                ("测试图", "test", new Color(0.14f, 0.38f, 0.32f, 0.95f)),
                ("刷新", "refresh", new Color(0.20f, 0.26f, 0.36f, 0.95f)),
                ("关闭", "close", new Color(0.50f, 0.18f, 0.20f, 0.95f))
            };

            var shortcutButtons = new List<Button>();
            float btnW = 148f;
            float btnGap = 10f;
            float startX = 28f;
            for (int i = 0; i < shortcutDefs.Length; i++)
            {
                var def = shortcutDefs[i];
                var btn = CreateActionButton($"Btn_{def.actionTag}", canvasObj.transform, uiFont, def.label, def.color,
                    new Vector2(startX + i * (btnW + btnGap), -86f), new Vector2(btnW, 54f));
                UnityEventTools.AddStringPersistentListener(btn.onClick, browser.OpenShortcut, def.actionTag);
                shortcutButtons.Add(btn);
            }

            // File list container
            var listObj = new GameObject("FileListContainer");
            listObj.transform.SetParent(canvasObj.transform, false);
            var listRt = listObj.AddComponent<RectTransform>();
            listRt.anchorMin = new Vector2(0f, 1f);
            listRt.anchorMax = new Vector2(1f, 1f);
            listRt.pivot = new Vector2(0.5f, 1f);
            listRt.anchoredPosition = new Vector2(0f, -156f);
            listRt.sizeDelta = new Vector2(-56f, 464f);

            // Playback info + scrubbable progress bar + transport controls
            var bottomBar = CreatePanel("PlaybackBar", canvasObj.transform, new Color(0.06f, 0.10f, 0.17f, 0.96f));
            var botRt = bottomBar.GetComponent<RectTransform>();
            botRt.anchorMin = new Vector2(0f, 0f);
            botRt.anchorMax = new Vector2(1f, 0f);
            botRt.pivot = new Vector2(0.5f, 0f);
            botRt.anchoredPosition = new Vector2(0f, 54f);
            botRt.sizeDelta = new Vector2(0f, 134f);

            var pbTextObj = CreateText("PlaybackInfoText", bottomBar.transform, uiFont, 25, TextAnchor.MiddleLeft,
                "当前: 内置测试图  |  00:00 / 00:00");
            var pbTextRt = pbTextObj.GetComponent<RectTransform>();
            pbTextRt.anchorMin = new Vector2(0f, 1f);
            pbTextRt.anchorMax = new Vector2(1f, 1f);
            pbTextRt.pivot = new Vector2(0.5f, 1f);
            pbTextRt.anchoredPosition = new Vector2(0f, -8f);
            pbTextRt.sizeDelta = new Vector2(-56f, 36f);

            // Progress bar track + fill + knob
            var progBg = CreatePanel("ProgressTrack", bottomBar.transform, new Color(0.16f, 0.22f, 0.30f, 1f));
            var progBgRt = progBg.GetComponent<RectTransform>();
            progBgRt.anchorMin = new Vector2(0f, 1f);
            progBgRt.anchorMax = new Vector2(1f, 1f);
            progBgRt.pivot = new Vector2(0.5f, 1f);
            progBgRt.anchoredPosition = new Vector2(0f, -52f);
            progBgRt.sizeDelta = new Vector2(-56f, 18f);

            var progFill = CreatePanel("ProgressFill", progBg.transform, new Color(0.20f, 0.85f, 1.0f, 1f));
            var progFillRt = progFill.GetComponent<RectTransform>();
            progFillRt.anchorMin = Vector2.zero;
            progFillRt.anchorMax = new Vector2(0f, 1f);
            progFillRt.offsetMin = Vector2.zero;
            progFillRt.offsetMax = Vector2.zero;

            var progKnob = CreatePanel("ProgressKnob", progBg.transform, Color.white);
            var progKnobRt = progKnob.GetComponent<RectTransform>();
            progKnobRt.anchorMin = new Vector2(0f, 0.5f);
            progKnobRt.anchorMax = new Vector2(0f, 0.5f);
            progKnobRt.pivot = new Vector2(0.5f, 0.5f);
            progKnobRt.sizeDelta = new Vector2(18f, 28f);
            progKnobRt.anchoredPosition = Vector2.zero;

            // Playback transport buttons (Chinese)
            var btnPlayPause = CreateActionButton("Btn_PlayPause", bottomBar.transform, uiFont, "播放 / 暂停",
                new Color(0.14f, 0.44f, 0.56f, 0.95f), new Vector2(28f, -80f), new Vector2(190f, 44f));
            UnityEventTools.AddPersistentListener(btnPlayPause.onClick, pipeline.TogglePlayPause);
            shortcutButtons.Add(btnPlayPause);

            var btnBack = CreateActionButton("Btn_Back15", bottomBar.transform, uiFont, "快退 15秒",
                new Color(0.18f, 0.26f, 0.38f, 0.95f), new Vector2(232f, -80f), new Vector2(170f, 44f));
            UnityEventTools.AddPersistentListener(btnBack.onClick, pipeline.SeekBack15);
            shortcutButtons.Add(btnBack);

            var btnFwd = CreateActionButton("Btn_Fwd15", bottomBar.transform, uiFont, "快进 15秒",
                new Color(0.18f, 0.26f, 0.38f, 0.95f), new Vector2(416f, -80f), new Vector2(170f, 44f));
            UnityEventTools.AddPersistentListener(btnFwd.onClick, pipeline.SeekForward15);
            shortcutButtons.Add(btnFwd);

            var btnLayout = CreateActionButton("Btn_Layout", bottomBar.transform, uiFont, "切换 3D 布局",
                new Color(0.24f, 0.32f, 0.46f, 0.95f), new Vector2(600f, -80f), new Vector2(200f, 44f));
            UnityEventTools.AddPersistentListener(btnLayout.onClick, pipeline.CycleVideoLayout);
            shortcutButtons.Add(btnLayout);

            var btnSrMode = CreateActionButton("Btn_SRMode", bottomBar.transform, uiFont, "切换超分模式",
                new Color(0.18f, 0.38f, 0.46f, 0.95f), new Vector2(814f, -80f), new Vector2(200f, 44f));
            UnityEventTools.AddPersistentListener(btnSrMode.onClick, pipeline.CycleSRMode);
            shortcutButtons.Add(btnSrMode);

            // Status hint footer
            var hintTextObj = CreateText("StatusHintText", canvasObj.transform, uiFont, 22, TextAnchor.MiddleLeft,
                "[摇杆上下/↑↓] 选择  [A/扳机/Enter] 播放或进入  [B/Esc] 返回/关闭");
            var hintRt = hintTextObj.GetComponent<RectTransform>();
            hintRt.anchorMin = new Vector2(0f, 0f);
            hintRt.anchorMax = new Vector2(1f, 0f);
            hintRt.pivot = new Vector2(0.5f, 0f);
            hintRt.anchoredPosition = new Vector2(0f, 8f);
            hintRt.sizeDelta = new Vector2(-56f, 40f);
            hintTextObj.GetComponent<Text>().color = new Color(0.72f, 0.82f, 0.90f, 1f);

            browser.browserCanvas = canvas;
            browser.headerPathText = headerTextObj.GetComponent<Text>();
            browser.statusHintText = hintTextObj.GetComponent<Text>();
            browser.playbackInfoText = pbTextObj.GetComponent<Text>();
            browser.playbackTrackRect = progBgRt;
            browser.playbackProgressFill = progFill.GetComponent<Image>();
            browser.playbackKnobRect = progKnobRt;
            browser.listContainer = listRt;
            browser.shortcutButtons = shortcutButtons.ToArray();

            return browser;
        }

        private static void AddEventTriggerListener(
            EventTrigger trigger,
            EventTriggerType type,
            UnityEngine.Events.UnityAction<BaseEventData> callback)
        {
            var entry = new EventTrigger.Entry { eventID = type };
            UnityEventTools.AddPersistentListener(entry.callback, callback);
            trigger.triggers.Add(entry);
        }

        private static void EnsureEventSystem()
        {
            if (Object.FindFirstObjectByType<EventSystem>() != null)
                return;

            var esObj = new GameObject("EventSystem");
            esObj.AddComponent<EventSystem>();
            esObj.AddComponent<InputSystemUIInputModule>();
        }

        private static void DestroyIfFound(string name)
        {
            var existing = GameObject.Find(name);
            if (existing != null) Object.DestroyImmediate(existing);
        }

        private static GameObject CreatePanel(string name, Transform parent, Color color)
        {
            var obj = new GameObject(name);
            obj.transform.SetParent(parent, false);
            var img = obj.AddComponent<Image>();
            img.color = color;
            return obj;
        }

        private static GameObject CreateText(string name, Transform parent, Font font, int size, TextAnchor align, string content)
        {
            var obj = new GameObject(name);
            obj.transform.SetParent(parent, false);
            var txt = obj.AddComponent<Text>();
            txt.font = font;
            txt.fontSize = size;
            txt.color = Color.white;
            txt.alignment = align;
            txt.supportRichText = true;
            txt.text = content;
            return obj;
        }

        private static Button CreateActionButton(
            string name, Transform parent, Font font, string label, Color bgColor, Vector2 topLeftPos, Vector2 size)
        {
            var obj = CreatePanel(name, parent, bgColor);
            var rt = obj.GetComponent<RectTransform>();
            rt.anchorMin = new Vector2(0f, 1f);
            rt.anchorMax = new Vector2(0f, 1f);
            rt.pivot = new Vector2(0f, 1f);
            rt.anchoredPosition = topLeftPos;
            rt.sizeDelta = size;

            var btn = obj.AddComponent<Button>();
            btn.targetGraphic = obj.GetComponent<Image>();

            var txtObj = CreateText("Label", obj.transform, font, 24, TextAnchor.MiddleCenter, label);
            StretchFull(txtObj.GetComponent<RectTransform>(), 6f, 4f, 6f, 4f);
            return btn;
        }

        private static void StretchFull(RectTransform rt, float left = 0f, float bottom = 0f, float right = 0f, float top = 0f)
        {
            rt.anchorMin = Vector2.zero;
            rt.anchorMax = Vector2.one;
            rt.offsetMin = new Vector2(left, bottom);
            rt.offsetMax = new Vector2(-right, -top);
        }
    }
}
