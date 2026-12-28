using UnityEngine;

namespace PicoFoveatedSR
{
    /// <summary>
    /// Generates an equirectangular panoramic test chart simulating an 8K-class VR video
    /// (with subtle compression softness, Siemens resolution stars, diagonal fine lines,
    /// architectural grids, and color checker patches) so Foveated SR quality gains can be
    /// inspected immediately without needing an external 8K MP4 file.
    /// </summary>
    public static class ProceduralVRTestPattern
    {
        public static Texture2D CreateEquirectangularChart(int width = 4096, int height = 2048)
        {
            var tex = new Texture2D(width, height, TextureFormat.RGBA32, false, false)
            {
                name = "Procedural_VR_ResolutionChart",
                wrapModeU = TextureWrapMode.Repeat,
                wrapModeV = TextureWrapMode.Clamp,
                filterMode = FilterMode.Bilinear
            };

            Color32[] pixels = new Color32[width * height];

            for (int y = 0; y < height; y++)
            {
                float v = (y + 0.5f) / height;
                float lat = (v - 0.5f) * Mathf.PI; // [-PI/2, PI/2]
                int rowOffset = y * width;

                // Subtle sky-to-ground gradient
                float horizon = Mathf.Exp(-Mathf.Abs(lat) * 3.5f);
                float baseR = Mathf.Lerp(0.08f, 0.22f, v) + horizon * 0.14f;
                float baseG = Mathf.Lerp(0.10f, 0.28f, v) + horizon * 0.16f;
                float baseB = Mathf.Lerp(0.14f, 0.36f, v) + horizon * 0.18f;

                for (int x = 0; x < width; x++)
                {
                    float u = (x + 0.5f) / width;
                    float lon = (u - 0.5f) * Mathf.PI * 2f; // [-PI, PI]

                    float r = baseR;
                    float g = baseG;
                    float b = baseB;

                    // 1. World architectural latitude/longitude grid (every 10 deg + fine 2 deg subgrid)
                    float lonDeg = lon * Mathf.Rad2Deg;
                    float latDeg = lat * Mathf.Rad2Deg;

                    float majorLon = Mathf.Abs(Mathf.Repeat(lonDeg + 5f, 10f) - 5f);
                    float majorLat = Mathf.Abs(Mathf.Repeat(latDeg + 5f, 10f) - 5f);
                    if (majorLon < 0.14f || majorLat < 0.14f)
                    {
                        r = 0.72f; g = 0.78f; b = 0.85f;
                    }

                    // 2. High-frequency resolution panels around the horizon (every 30 deg yaw)
                    if (Mathf.Abs(latDeg) < 28f)
                    {
                        float cellLon = Mathf.Repeat(lonDeg + 15f, 30f) - 15f; // [-15, 15]
                        float cellLat = latDeg;

                        // Siemens star resolution target (center of each 30-deg panel)
                        float distStar = Mathf.Sqrt(cellLon * cellLon + cellLat * cellLat);
                        if (distStar < 8.5f && distStar > 0.6f)
                        {
                            float angle = Mathf.Atan2(cellLat, cellLon);
                            // 36 spoke pairs -> sharp radial frequency gradient to test SR!
                            float spoke = Mathf.Sin(angle * 36f);
                            // Simulate slight 8K video optical/codec roll-off (softened edge)
                            float softSpoke = Mathf.Clamp01(spoke * 1.4f + 0.5f);
                            float fade = Mathf.Clamp01((8.5f - distStar) * 1.5f);
                            float val = Mathf.Lerp(0.12f, 0.92f, softSpoke);
                            r = Mathf.Lerp(r, val, fade);
                            g = Mathf.Lerp(g, val, fade);
                            b = Mathf.Lerp(b, val, fade);
                        }

                        // Diagonal frequency sweep bars above the star (tests directional EASU/CNN)
                        if (cellLat > 10.5f && cellLat < 22f && Mathf.Abs(cellLon) < 11f)
                        {
                            float freq = Mathf.Lerp(0.8f, 3.8f, (cellLon + 11f) / 22f);
                            float diag = Mathf.Sin((cellLon * 0.707f + cellLat * 0.707f) * freq * Mathf.PI);
                            float stripe = Mathf.Clamp01(diag * 1.6f + 0.5f);
                            r = Mathf.Lerp(0.10f, 0.94f, stripe);
                            g = Mathf.Lerp(0.12f, 0.92f, stripe);
                            b = Mathf.Lerp(0.15f, 0.88f, stripe);
                        }

                        // Fine architectural checkerboard & colorful edge bars below the star
                        if (cellLat < -10.5f && cellLat > -22f && Mathf.Abs(cellLon) < 11f)
                        {
                            int bx = Mathf.FloorToInt((cellLon + 11f) * 1.8f);
                            int by = Mathf.FloorToInt((cellLat + 22f) * 1.8f);
                            bool even = ((bx + by) & 1) == 0;
                            float accent = (cellLon > 0f) ? 0.85f : 0.25f;
                            if (even)
                            {
                                r = 0.88f;
                                g = Mathf.Lerp(0.30f, 0.86f, accent);
                                b = Mathf.Lerp(0.82f, 0.25f, accent);
                            }
                            else
                            {
                                r = 0.10f;
                                g = 0.13f;
                                b = 0.18f;
                            }
                        }
                    }

                    // 3. Mild simulated 4:2:0 / codec softness noise so SR deblocking & sharpening are tested realistically
                    float grain = (Mathf.Sin(x * 12.9898f + y * 78.233f) * 43758.5453f);
                    grain = (grain - Mathf.Floor(grain) - 0.5f) * 0.015f;

                    pixels[rowOffset + x] = new Color32(
                        (byte)Mathf.Clamp(Mathf.RoundToInt((r + grain) * 255f), 0, 255),
                        (byte)Mathf.Clamp(Mathf.RoundToInt((g + grain) * 255f), 0, 255),
                        (byte)Mathf.Clamp(Mathf.RoundToInt((b + grain) * 255f), 0, 255),
                        255
                    );
                }
            }

            tex.SetPixels32(pixels);
            tex.Apply(false, false);
            return tex;
        }
    }
}
