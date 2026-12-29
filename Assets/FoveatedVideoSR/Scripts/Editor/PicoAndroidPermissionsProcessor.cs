using System.IO;
using System.Xml;
using UnityEditor.Android;
using UnityEngine;

namespace PicoFoveatedSR.Editor
{
    /// <summary>
    /// Automatically injects:
    ///   1. Android media-video & PICO eye-tracking permissions into AndroidManifest.xml
    ///   2. Vendor/system public native library declarations (libcdsprpc.so, libQnnHtpV81Stub.so, libOpenCL.so)
    ///      so Android 16 linker exposes Hexagon HTP v81 FastRPC to our app
    ///   3. Google LiteRT 2.5.0 + Qualcomm NPU Runtime + QNN 2.53.0 (V81-only stripped) into Gradle
    /// </summary>
    public class PicoAndroidPermissionsProcessor : IPostGenerateGradleAndroidProject
    {
        public int callbackOrder => 10000;

        private static readonly (string name, int? maxSdkVersion)[] RequiredPermissions =
        {
            ("android.permission.READ_MEDIA_VIDEO", null),
            ("android.permission.READ_EXTERNAL_STORAGE", 32),
            ("com.picovr.permission.EYE_TRACKING", null),
            ("android.permission.EYE_TRACKING", null)
        };

        private static readonly string[] RequiredNativeLibs =
        {
            "libcdsprpc.so",
            "libQnnHtpV81Stub.so",
            "libOpenCL.so"
        };

        public void OnPostGenerateGradleAndroidProject(string unityLibraryPath)
        {
            InjectPermissionsManifest(Path.Combine(unityLibraryPath, "src", "main", "AndroidManifest.xml"));

            string rootGradleDir = Directory.GetParent(unityLibraryPath)?.FullName;
            if (!string.IsNullOrEmpty(rootGradleDir))
            {
                string launcherManifest = Path.Combine(rootGradleDir, "launcher", "src", "main", "AndroidManifest.xml");
                InjectNativeLibsAndExtractFlag(launcherManifest);

                string unityGradle = Path.Combine(unityLibraryPath, "build.gradle");
                InjectLiteRtDependencies(unityGradle);

                string launcherGradle = Path.Combine(rootGradleDir, "launcher", "build.gradle");
                InjectLauncherPackaging(launcherGradle);
            }

            if (System.Environment.GetEnvironmentVariable("PICO_ANDROID_LITE_BUILD") == "1")
            {
                PruneAssetsForAndroidLite(Path.Combine(unityLibraryPath, "src", "main", "assets"));
            }
        }

        private static void PruneAssetsForAndroidLite(string assetsDir)
        {
            if (!Directory.Exists(assetsDir)) return;

            long savedBytes = 0;
            int removedCount = 0;

            string rtxDir = Path.Combine(assetsDir, "RTXModels");
            if (Directory.Exists(rtxDir))
            {
                foreach (string f in Directory.GetFiles(rtxDir, "*", SearchOption.AllDirectories))
                {
                    try { savedBytes += new FileInfo(f).Length; removedCount++; } catch { }
                }
                Directory.Delete(rtxDir, true);
                Debug.Log($"[FoveatedSR] Android Lite: removed assets/RTXModels/ ({removedCount} files)");
            }

            string npuDir = Path.Combine(assetsDir, "NpuModels");
            int npuRemoved = 0;
            int npuKept = 0;
            if (Directory.Exists(npuDir))
            {
                foreach (string f in Directory.GetFiles(npuDir, "*.tflite"))
                {
                    string name = Path.GetFileName(f);
                    if (!name.StartsWith("clearreality_4x_", System.StringComparison.OrdinalIgnoreCase))
                    {
                        try { savedBytes += new FileInfo(f).Length; } catch { }
                        File.Delete(f);
                        npuRemoved++;
                    }
                    else
                    {
                        npuKept++;
                    }
                }
            }

            Debug.Log($"[FoveatedSR] Android Lite prune complete: kept {npuKept} clearreality_4x_*.tflite, removed {npuRemoved} NPU models + {removedCount} RTX files (saved ~{savedBytes / (1024f * 1024f):F1} MB).");
        }

        private static void InjectPermissionsManifest(string manifestPath)
        {
            if (!File.Exists(manifestPath))
            {
                Debug.LogWarning($"[FoveatedSR] AndroidManifest.xml not found at: {manifestPath}");
                return;
            }

            var doc = new XmlDocument();
            doc.Load(manifestPath);
            XmlElement manifestRoot = doc.DocumentElement;
            if (manifestRoot == null) return;

            const string androidNs = "http://schemas.android.com/apk/res/android";
            bool modified = false;

            foreach (var (permName, maxSdk) in RequiredPermissions)
            {
                bool exists = false;
                foreach (XmlNode node in manifestRoot.ChildNodes)
                {
                    if (node.Name == "uses-permission" && node.Attributes != null)
                    {
                        var attr = node.Attributes["name", androidNs];
                        if (attr != null && attr.Value == permName) { exists = true; break; }
                    }
                }

                if (!exists)
                {
                    XmlElement elem = doc.CreateElement("uses-permission");
                    elem.SetAttribute("name", androidNs, permName);
                    if (maxSdk.HasValue)
                        elem.SetAttribute("maxSdkVersion", androidNs, maxSdk.Value.ToString());
                    manifestRoot.PrependChild(elem);
                    modified = true;
                }
            }

            if (modified)
            {
                doc.Save(manifestPath);
                Debug.Log($"[FoveatedSR] Injected Android media & eye-tracking permissions into {manifestPath}");
            }
        }

        private static void InjectNativeLibsAndExtractFlag(string launcherManifestPath)
        {
            if (!File.Exists(launcherManifestPath))
            {
                Debug.LogWarning($"[FoveatedSR] Launcher AndroidManifest.xml not found at: {launcherManifestPath}");
                return;
            }

            var doc = new XmlDocument();
            doc.Load(launcherManifestPath);
            const string androidNs = "http://schemas.android.com/apk/res/android";
            XmlNode appNode = doc.SelectSingleNode("/manifest/application");
            if (appNode is not XmlElement appElem) return;

            bool modified = false;
            if (appElem.GetAttribute("extractNativeLibs", androidNs) != "true")
            {
                appElem.SetAttribute("extractNativeLibs", androidNs, "true");
                modified = true;
            }

            foreach (string lib in RequiredNativeLibs)
            {
                bool exists = false;
                foreach (XmlNode child in appElem.ChildNodes)
                {
                    if (child.Name == "uses-native-library" && child.Attributes != null)
                    {
                        var attr = child.Attributes["name", androidNs];
                        if (attr != null && attr.Value == lib) { exists = true; break; }
                    }
                }

                if (!exists)
                {
                    XmlElement libElem = doc.CreateElement("uses-native-library");
                    libElem.SetAttribute("name", androidNs, lib);
                    libElem.SetAttribute("required", androidNs, "false");
                    appElem.AppendChild(libElem);
                    modified = true;
                }
            }

            if (modified)
            {
                doc.Save(launcherManifestPath);
                Debug.Log($"[FoveatedSR] Injected Hexagon HTP v81 uses-native-library entries into {launcherManifestPath}");
            }
        }

        private static void InjectLiteRtDependencies(string unityGradlePath)
        {
            if (!File.Exists(unityGradlePath)) return;
            string text = File.ReadAllText(unityGradlePath);
            if (text.Contains("com.google.ai.edge.litert:litert:")) return;

            const string anchor = "dependencies {";
            int idx = text.IndexOf(anchor);
            if (idx < 0)
            {
                Debug.LogWarning($"[FoveatedSR] Could not find '{anchor}' in {unityGradlePath}");
                return;
            }

            string injection = anchor + "\n" +
                "    implementation 'com.google.ai.edge.litert:litert:2.5.0'\n" +
                "    implementation 'com.google.ai.edge.litert:litert-npu-runtime-qualcomm:2.5.0'\n" +
                "    implementation 'com.qualcomm.qti:qnn-runtime:2.53.0'\n";

            text = text.Substring(0, idx) + injection + text.Substring(idx + anchor.Length);
            File.WriteAllText(unityGradlePath, text);
            Debug.Log($"[FoveatedSR] Injected LiteRT 2.5.0 + Qualcomm QNN 2.53.0 into {unityGradlePath}");
        }

        private static void InjectLauncherPackaging(string launcherGradlePath)
        {
            if (!File.Exists(launcherGradlePath)) return;
            string text = File.ReadAllText(launcherGradlePath);
            if (text.Contains("PICO_NPU_PACKAGING")) return;

            string packagingBlock = @"
// PICO_NPU_PACKAGING: Keep only SM8850P HTP v81 libraries & enable legacy packaging for QNN Skel loading
android {
    packaging {
        jniLibs {
            useLegacyPackaging = true
            excludes += [
                'lib/arm64-v8a/*V68*',
                'lib/arm64-v8a/*V69*',
                'lib/arm64-v8a/*V73*',
                'lib/arm64-v8a/*V75*',
                'lib/arm64-v8a/*V79*',
                'lib/arm64-v8a/*V85*',
                'lib/arm64-v8a/*Dsp*',
                'lib/arm64-v8a/*Gpu*'
            ]
        }
    }
    androidResources {
        noCompress.add('.tflite')
    }
}
";
            File.WriteAllText(launcherGradlePath, text + packagingBlock);
            Debug.Log($"[FoveatedSR] Injected HTP v81 packaging options into {launcherGradlePath}");
        }
    }
}
