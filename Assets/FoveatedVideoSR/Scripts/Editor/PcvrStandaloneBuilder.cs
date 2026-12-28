using System.IO;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.XR.Management;
using UnityEditor.XR.Management.Metadata;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.XR.Management;
using UnityEngine.XR.OpenXR;
using UnityEngine.XR.OpenXR.Features.Interactions;

namespace PicoFoveatedSR.Editor
{
    public static class PcvrStandaloneBuilder
    {
        private const string DemoScenePath = "Assets/Scenes/SampleScene.unity";
        private const string OutputExePath = "Builds/PCVR/PicoFoveatedVideoSR_PCVR.exe";

        [MenuItem("PICO Foveated SR/Build Windows PCVR (NVIDIA CUDA OpenXR)")]
        public static void BuildWindowsPcvr()
        {
            ConfigureStandaloneOpenXR();

            // Force Direct3D11 first so zero-copy cudaGraphicsD3D11RegisterResource binds cleanly!
            PlayerSettings.SetUseDefaultGraphicsAPIs(BuildTarget.StandaloneWindows64, false);
            PlayerSettings.SetGraphicsAPIs(BuildTarget.StandaloneWindows64, new[] { GraphicsDeviceType.Direct3D11 });
            PlayerSettings.runInBackground = true;

            // Ensure plugin DLLs under Assets/FoveatedVideoSR/Plugins/x86_64 are configured for Win64
            ConfigureNativeWin64Plugins();

            string dir = Path.GetDirectoryName(OutputExePath);
            if (!string.IsNullOrEmpty(dir))
                Directory.CreateDirectory(dir);

            var opts = new BuildPlayerOptions
            {
                scenes = new[] { DemoScenePath },
                locationPathName = OutputExePath,
                target = BuildTarget.StandaloneWindows64,
                options = BuildOptions.None
            };

            BuildReport report = BuildPipeline.BuildPlayer(opts);
            if (report.summary.result == BuildResult.Succeeded)
            {
                Debug.Log($"[PcvrBuilder] SUCCESS: {Path.GetFullPath(OutputExePath)} ({report.summary.totalSize / (1024f * 1024f):F1} MB, {report.summary.totalTime.TotalSeconds:F1}s)");
                if (Application.isBatchMode) EditorApplication.Exit(0);
            }
            else
            {
                Debug.LogError($"[PcvrBuilder] FAILED: {report.summary.result} ({report.summary.totalErrors} errors)");
                if (Application.isBatchMode) EditorApplication.Exit(1);
            }
        }

        private static void ConfigureStandaloneOpenXR()
        {
            var perTarget = XRGeneralSettingsPerBuildTarget.XRGeneralSettingsForBuildTarget(BuildTargetGroup.Standalone);
            if (perTarget != null)
            {
                perTarget.InitManagerOnStart = true;
                var mgr = perTarget.Manager;
                if (mgr != null)
                {
                    bool hasOpenXr = false;
                    foreach (var l in mgr.activeLoaders)
                    {
                        if (l is OpenXRLoader) { hasOpenXr = true; break; }
                    }
                    if (!hasOpenXr)
                    {
                        XRPackageMetadataStore.AssignLoader(mgr, typeof(OpenXRLoader).FullName, BuildTargetGroup.Standalone);
                        Debug.Log("[PcvrBuilder] Assigned OpenXRLoader for Standalone Windows.");
                    }
                }
                EditorUtility.SetDirty(perTarget);
            }

            var oxr = OpenXRSettings.GetSettingsForBuildTargetGroup(BuildTargetGroup.Standalone);
            if (oxr != null)
            {
                oxr.renderMode = OpenXRSettings.RenderMode.SinglePassInstanced;

                EnableFeatureIfFound<EyeGazeInteraction>(oxr);
                EnableFeatureIfFound<OculusTouchControllerProfile>(oxr);
                EnableFeatureIfFound<KHRSimpleControllerProfile>(oxr);
                // Also enable PICO controller interaction profile if present in Standalone features
                foreach (var feat in oxr.GetFeatures<UnityEngine.XR.OpenXR.Features.OpenXRFeature>())
                {
                    if (feat == null) continue;
                    string n = feat.GetType().Name;
                    if (n.Contains("PICO") && n.Contains("Controller"))
                    {
                        feat.enabled = true;
                        EditorUtility.SetDirty(feat);
                        Debug.Log($"[PcvrBuilder] Enabled Standalone OpenXR feature: {n}");
                    }
                }
                EditorUtility.SetDirty(oxr);
            }

            AssetDatabase.SaveAssets();
        }

        private static void EnableFeatureIfFound<T>(OpenXRSettings oxr) where T : UnityEngine.XR.OpenXR.Features.OpenXRFeature
        {
            var f = oxr.GetFeature<T>();
            if (f != null && !f.enabled)
            {
                f.enabled = true;
                EditorUtility.SetDirty(f);
                Debug.Log($"[PcvrBuilder] Enabled Standalone OpenXR feature: {typeof(T).Name}");
            }
        }

        private static void ConfigureNativeWin64Plugins()
        {
            string relDir = "Assets/FoveatedVideoSR/Plugins/x86_64";
            if (!Directory.Exists(relDir)) return;

            AssetDatabase.Refresh(ImportAssetOptions.ForceUpdate);
            foreach (string path in Directory.GetFiles(relDir, "*.dll"))
            {
                string assetPath = path.Replace("\\", "/");
                var imp = AssetImporter.GetAtPath(assetPath) as PluginImporter;
                if (imp == null) continue;
                imp.SetCompatibleWithAnyPlatform(false);
                imp.SetCompatibleWithEditor(true);
                imp.SetCompatibleWithPlatform(BuildTarget.StandaloneWindows64, true);
                imp.SetCompatibleWithPlatform(BuildTarget.Android, false);
                imp.SetPlatformData(BuildTarget.StandaloneWindows64, "CPU", "x86_64");
                imp.SetEditorData("CPU", "x86_64");
                imp.SetEditorData("OS", "Windows");
                imp.SaveAndReimport();
            }
        }
    }
}
