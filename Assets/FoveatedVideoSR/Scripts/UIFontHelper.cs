using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;

namespace PicoFoveatedSR
{
    /// <summary>
    /// Resolves a crisp system CJK dynamic font at runtime (e.g. NotoSansCJK on PICO Space Pro / Android 16,
    /// Microsoft YaHei on Windows) so all Chinese UI labels and Chinese video filenames render cleanly
    /// without missing glyphs.
    /// </summary>
    public static class UIFontHelper
    {
        private static Font _cachedCjkFont;
        private static bool _searched;

        public static Font GetCjkFont(int defaultSize = 28)
        {
            if (_searched && _cachedCjkFont != null)
                return _cachedCjkFont;

            _searched = true;

            try
            {
                string[] installed = Font.GetOSInstalledFontNames();
                var preferred = new List<string>();

                // Priority keywords covering Android/PICO OS 6 (NotoSansCJK-Regular.ttc) & Windows/macOS
                string[] keywords =
                {
                    "Noto Sans CJK SC",
                    "Noto Sans CJK",
                    "NotoSansCJK",
                    "Noto Sans SC",
                    "Source Han Sans",
                    "Microsoft YaHei",
                    "PingFang SC",
                    "Droid Sans Fallback",
                    "SimHei",
                    "CJK"
                };

                if (installed != null && installed.Length > 0)
                {
                    foreach (string kw in keywords)
                    {
                        foreach (string name in installed)
                        {
                            if (name.IndexOf(kw, StringComparison.OrdinalIgnoreCase) >= 0 && !preferred.Contains(name))
                            {
                                preferred.Add(name);
                            }
                        }
                    }
                }

                // Always append explicit fallback family names
                foreach (string kw in keywords)
                {
                    if (!preferred.Contains(kw))
                        preferred.Add(kw);
                }

                _cachedCjkFont = Font.CreateDynamicFontFromOSFont(preferred.ToArray(), defaultSize);
            }
            catch (Exception ex)
            {
                Debug.LogWarning($"[FoveatedSR] OS CJK font lookup failed: {ex.Message}");
                _cachedCjkFont = null;
            }

            if (_cachedCjkFont == null)
            {
                _cachedCjkFont = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            }

            return _cachedCjkFont;
        }

        public static void ApplyCjkFontToHierarchy(GameObject root)
        {
            if (root == null) return;
            Font font = GetCjkFont(28);
            if (font == null) return;

            var texts = root.GetComponentsInChildren<Text>(true);
            for (int i = 0; i < texts.Length; i++)
            {
                texts[i].font = font;
            }
        }
    }
}
