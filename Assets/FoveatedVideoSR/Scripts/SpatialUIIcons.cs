using System;
using UnityEngine;

namespace PicoFoveatedSR
{
    /// <summary>
    /// Crisp, cross-platform procedural SDF vector icon sprites (zero external PNG dependencies,
    /// zero missing emoji boxes on Windows or Android PICO).
    /// Generates macOS / visionOS inspired layered folder silhouettes, video tiles, SSD/USB drives,
    /// calibration test chart icon, and clean Sun / Crescent Moon theme icons.
    /// </summary>
    public static class SpatialUIIcons
    {
        private static Sprite _folder;
        private static Sprite _folderOffline;
        private static Sprite _folderUp;
        private static Sprite _folderFav;
        private static Sprite _video;
        private static Sprite _drive;
        private static Sprite _removableDrive;
        private static Sprite _testChart;
        private static Sprite _sun;
        private static Sprite _moon;

        public static Sprite Folder => _folder ??= BuildFolderSprite(
            backTop: Hex(0x3D93F6), backBot: Hex(0x2F7FE8),
            frontTop: Hex(0x88C8FF), frontBot: Hex(0x459AF7),
            specular: new Color(1f, 1f, 1f, 0.55f),
            glyph: FolderGlyphKind.None);

        public static Sprite FolderFav => _folderFav ??= BuildFolderSprite(
            backTop: Hex(0x3D93F6), backBot: Hex(0x2F7FE8),
            frontTop: Hex(0x8AC9FF), frontBot: Hex(0x4296F5),
            specular: new Color(1f, 1f, 1f, 0.58f),
            glyph: FolderGlyphKind.Star);

        public static Sprite FolderOffline => _folderOffline ??= BuildFolderSprite(
            backTop: Hex(0x9BA6B8), backBot: Hex(0x8893A5),
            frontTop: Hex(0xCED5DF), frontBot: Hex(0xABB5C4),
            specular: new Color(1f, 1f, 1f, 0.40f),
            glyph: FolderGlyphKind.OfflineSlash);

        public static Sprite FolderUp => _folderUp ??= BuildFolderSprite(
            backTop: Hex(0x8CA1BE), backBot: Hex(0x788FAD),
            frontTop: Hex(0xD3DFEE), frontBot: Hex(0xADC0D8),
            specular: new Color(1f, 1f, 1f, 0.50f),
            glyph: FolderGlyphKind.BackArrow);

        public static Sprite Video => _video ??= BuildVideoSprite();
        public static Sprite Drive => _drive ??= BuildDriveSprite(isRemovable: false);
        public static Sprite RemovableDrive => _removableDrive ??= BuildDriveSprite(isRemovable: true);
        public static Sprite TestChart => _testChart ??= BuildTestChartSprite();
        public static Sprite Sun => _sun ??= BuildSunSprite();
        public static Sprite Moon => _moon ??= BuildMoonSprite();

        private enum FolderGlyphKind { None, BackArrow, OfflineSlash, Star }

        private static Color Hex(int rgb)
        {
            return new Color(
                ((rgb >> 16) & 0xFF) / 255f,
                ((rgb >> 8) & 0xFF) / 255f,
                (rgb & 0xFF) / 255f,
                1f);
        }

        private static float Smoothstep(float e0, float e1, float x)
        {
            float t = Mathf.Clamp01((x - e0) / Mathf.Max(e1 - e0, 1e-6f));
            return t * t * (3f - 2f * t);
        }

        private static float SdRoundBox(float px, float py, float cx, float cy, float hx, float hy, float r)
        {
            float dx = Mathf.Abs(px - cx) - (hx - r);
            float dy = Mathf.Abs(py - cy) - (hy - r);
            float outside = Mathf.Sqrt(Mathf.Max(dx, 0f) * Mathf.Max(dx, 0f) + Mathf.Max(dy, 0f) * Mathf.Max(dy, 0f));
            float inside = Mathf.Min(Mathf.Max(dx, dy), 0f);
            return outside + inside - r;
        }

        private static float SdSegment(float px, float py, float ax, float ay, float bx, float by)
        {
            float pax = px - ax, pay = py - ay;
            float bax = bx - ax, bay = by - ay;
            float h = Mathf.Clamp01((pax * bax + pay * bay) / Mathf.Max(bax * bax + bay * bay, 1e-6f));
            float dx = pax - bax * h;
            float dy = pay - bay * h;
            return Mathf.Sqrt(dx * dx + dy * dy);
        }

        private static float SdTriangle(float px, float py, float ax, float ay, float bx, float by, float cx, float cy)
        {
            float e0x = bx - ax, e0y = by - ay;
            float e1x = cx - bx, e1y = cy - by;
            float e2x = ax - cx, e2y = ay - cy;
            float v0x = px - ax, v0y = py - ay;
            float v1x = px - bx, v1y = py - by;
            float v2x = px - cx, v2y = py - cy;

            float d0 = SdSegment(px, py, ax, ay, bx, by);
            float d1 = SdSegment(px, py, bx, by, cx, cy);
            float d2 = SdSegment(px, py, cx, cy, ax, ay);
            float d = Mathf.Min(d0, Mathf.Min(d1, d2));

            float c0 = e0x * v0y - e0y * v0x;
            float c1 = e1x * v1y - e1y * v1x;
            float c2 = e2x * v2y - e2y * v2x;
            bool inside = (c0 >= 0 && c1 >= 0 && c2 >= 0) || (c0 <= 0 && c1 <= 0 && c2 <= 0);
            return inside ? -d : d;
        }

        private static float SdStar5(float px, float py, float rOuter, float rInner)
        {
            // Rotate so top point faces +Y
            float ang = Mathf.Atan2(py, px) - Mathf.PI * 0.5f;
            float sector = (Mathf.PI * 2f) / 5f;
            float a = ((ang % sector) + sector) % sector;
            if (a > sector * 0.5f) a = sector - a;

            float rad = Mathf.Sqrt(px * px + py * py);
            float ux = Mathf.Cos(a) * rad;
            float uy = Mathf.Sin(a) * rad;

            float p1x = rOuter, p1y = 0f;
            float p2x = Mathf.Cos(sector * 0.5f) * rInner;
            float p2y = Mathf.Sin(sector * 0.5f) * rInner;

            float seg = SdSegment(ux, uy, p1x, p1y, p2x, p2y);
            // Cross product sign to determine inside/outside
            float cross = (p2x - p1x) * (uy - p1y) - (p2y - p1y) * (ux - p1x);
            return cross >= 0f ? -seg : seg;
        }

        private static Color BlendOver(Color dst, Color src, float alpha)
        {
            float a = Mathf.Clamp01(alpha * src.a);
            float outA = a + dst.a * (1f - a);
            if (outA <= 1e-5f) return Color.clear;
            return new Color(
                (src.r * a + dst.r * dst.a * (1f - a)) / outA,
                (src.g * a + dst.g * dst.a * (1f - a)) / outA,
                (src.b * a + dst.b * dst.a * (1f - a)) / outA,
                outA);
        }

        private static Sprite FinalizeSprite(Color[] pixels, int w, int h, string name)
        {
            var tex = new Texture2D(w, h, TextureFormat.RGBA32, mipChain: true)
            {
                name = name,
                filterMode = FilterMode.Bilinear,
                wrapMode = TextureWrapMode.Clamp
            };
            tex.SetPixels(pixels);
            tex.Apply(updateMipmaps: true, makeNoLongerReadable: false);
            return Sprite.Create(tex, new Rect(0, 0, w, h), new Vector2(0.5f, 0.5f), 100f);
        }

        private static Sprite BuildFolderSprite(Color backTop, Color backBot, Color frontTop, Color frontBot, Color specular, FolderGlyphKind glyph)
        {
            const int W = 160, H = 136;
            var pixels = new Color[W * H];
            float aa = 1.15f;

            for (int y = 0; y < H; y++)
            {
                for (int x = 0; x < W; x++)
                {
                    float px = x + 0.5f;
                    float py = y + 0.5f; // y=0 bottom, y=H top

                    Color col = Color.clear;

                    // Soft grounded drop shadow under folder
                    float sdShadow = SdRoundBox(px, py + 4f, W * 0.5f, 52f, 68f, 44f, 16f);
                    float shadowA = (1f - Smoothstep(-2f, 10f, sdShadow)) * 0.14f;
                    col = BlendOver(col, new Color(0.06f, 0.12f, 0.22f, 1f), shadowA);

                    // Back folder body + rounded top-left tab (smooth union)
                    float sdBackMain = SdRoundBox(px, py, W * 0.5f, 60f, 70f, 48f, 15f);
                    float sdTab = SdRoundBox(px, py, 44f, 104f, 34f, 19f, 12f);
                    float sdBack = Mathf.Min(sdBackMain, sdTab);
                    float backMask = 1f - Smoothstep(-aa, aa, sdBack);
                    if (backMask > 0.001f)
                    {
                        float tBack = Mathf.Clamp01((py - 12f) / 112f);
                        Color bCol = Color.Lerp(backBot, backTop, tBack);
                        col = BlendOver(col, bCol, backMask);
                    }

                    // Soft recessed crease shadow cast onto back folder right above front flap
                    float sdFlap = SdRoundBox(px, py, W * 0.5f, 54f, 70f, 42f, 15f);
                    float crease = (1f - Smoothstep(-2f, 5f, sdFlap)) * backMask * 0.16f;
                    col = BlendOver(col, new Color(0.04f, 0.10f, 0.24f, 1f), crease);

                    // Subtle crisp white paper peek right between back & front flap (classic Finder detail!)
                    float sdPaper = SdRoundBox(px, py, W * 0.5f, 60f, 61f, 39f, 8f);
                    float paperMask = (1f - Smoothstep(-aa, aa, sdPaper)) * (py > 88f ? 1f : 0f);
                    if (paperMask > 0.001f && glyph != FolderGlyphKind.OfflineSlash)
                        col = BlendOver(col, new Color(0.97f, 0.985f, 1f, 0.88f), paperMask);

                    // Front flap gradient
                    float flapMask = 1f - Smoothstep(-aa, aa, sdFlap);
                    if (flapMask > 0.001f)
                    {
                        float tFlap = Mathf.Clamp01((py - 12f) / 84f);
                        Color fCol = Color.Lerp(frontBot, frontTop, tFlap);
                        col = BlendOver(col, fCol, flapMask);

                        // Top specular lip highlight on front flap
                        float topLip = Smoothstep(88f, 94.5f, py) * (1f - Smoothstep(94.8f, 96.5f, py));
                        col = BlendOver(col, specular, topLip * flapMask);

                        // Soft bottom edge shade for gentle 3D volume
                        float botShade = (1f - Smoothstep(12f, 20f, py)) * 0.12f;
                        col = BlendOver(col, new Color(0.05f, 0.14f, 0.30f, 1f), botShade * flapMask);

                        // Optional subtle centered glyph
                        if (glyph == FolderGlyphKind.BackArrow)
                        {
                            float cx = W * 0.5f, cy = 53f;
                            float dStem = SdSegment(px, py, cx + 16f, cy - 2f, cx - 14f, cy - 2f) - 4.0f;
                            float dUp = SdSegment(px, py, cx - 14f, cy - 2f, cx - 2f, cy + 10f) - 4.0f;
                            float dDn = SdSegment(px, py, cx - 14f, cy - 2f, cx - 2f, cy - 14f) - 4.0f;
                            float dg = Mathf.Min(dStem, Mathf.Min(dUp, dDn));
                            float gm = 1f - Smoothstep(-aa, aa, dg);
                            col = BlendOver(col, new Color(1f, 1f, 1f, 0.85f), gm * flapMask);
                        }
                        else if (glyph == FolderGlyphKind.OfflineSlash)
                        {
                            float cx = W * 0.5f, cy = 53f;
                            float dRing = Mathf.Abs(Mathf.Sqrt((px - cx) * (px - cx) + (py - cy) * (py - cy)) - 17f) - 3.6f;
                            float dSlash = SdSegment(px, py, cx - 11f, cy - 11f, cx + 11f, cy + 11f) - 3.6f;
                            float dg = Mathf.Min(dRing, dSlash);
                            float gm = 1f - Smoothstep(-aa, aa, dg);
                            col = BlendOver(col, new Color(1f, 1f, 1f, 0.78f), gm * flapMask);
                        }
                        else if (glyph == FolderGlyphKind.Star)
                        {
                            float dg = SdStar5(px - W * 0.5f, py - 52f, 19f, 8.2f);
                            float gm = 1f - Smoothstep(-aa, aa, dg);
                            col = BlendOver(col, new Color(1f, 1f, 1f, 0.62f), gm * flapMask);
                        }
                    }

                    pixels[y * W + x] = col;
                }
            }
            return FinalizeSprite(pixels, W, H, $"SpatialIcon_Folder_{glyph}");
        }

        private static Sprite BuildVideoSprite()
        {
            const int W = 160, H = 136;
            var pixels = new Color[W * H];
            float aa = 1.15f;

            for (int y = 0; y < H; y++)
            {
                for (int x = 0; x < W; x++)
                {
                    float px = x + 0.5f, py = y + 0.5f;
                    Color col = Color.clear;

                    // Soft shadow
                    float sdSh = SdRoundBox(px, py + 4f, W * 0.5f, 64f, 66f, 44f, 16f);
                    col = BlendOver(col, new Color(0.06f, 0.12f, 0.24f, 1f), (1f - Smoothstep(-2f, 10f, sdSh)) * 0.14f);

                    // Rounded 16:10 film card
                    float sdBox = SdRoundBox(px, py, W * 0.5f, 68f, 68f, 46f, 16f);
                    float boxM = 1f - Smoothstep(-aa, aa, sdBox);
                    if (boxM > 0.001f)
                    {
                        float t = Mathf.Clamp01((py - 22f) / 92f);
                        float diag = Mathf.Clamp01(t * 0.65f + (1f - px / W) * 0.35f);
                        Color bg = Color.Lerp(Hex(0xC9DDF8), Hex(0xEDF4FE), diag);
                        col = BlendOver(col, bg, boxM);

                        // Subtle diagonal film sheen
                        float sheen = Mathf.Clamp01((px * 0.45f + py * 0.75f - 108f) / 28f) * 0.22f;
                        col = BlendOver(col, Color.white, sheen * boxM);

                        // Crisp inner rim border
                        float rim = 1f - Smoothstep(0f, 2.2f, Mathf.Abs(sdBox + 1.2f));
                        col = BlendOver(col, new Color(0.18f, 0.42f, 0.80f, 0.26f), rim * boxM);

                        // Subtle film strip corner ticks (top & bottom soft bars)
                        float cx = W * 0.5f, cy = 68f;
                        float dCircle = Mathf.Sqrt((px - cx) * (px - cx) + (py - cy) * (py - cy)) - 23f;
                        float cMask = 1f - Smoothstep(-aa, aa, dCircle);
                        if (cMask > 0.001f)
                        {
                            float tc = Mathf.Clamp01((py - (cy - 23f)) / 46f);
                            Color playBg = Color.Lerp(Hex(0x0B5ED7), Hex(0x2B8BFF), tc);
                            col = BlendOver(col, playBg, cMask);

                            // White rounded play triangle inside circle
                            float dTri = SdTriangle(px, py, cx - 6f, cy + 10.5f, cx - 6f, cy - 10.5f, cx + 11.5f, cy) - 1.2f;
                            float triM = 1f - Smoothstep(-aa, aa, dTri);
                            col = BlendOver(col, Color.white, triM * cMask);
                        }
                    }

                    pixels[y * W + x] = col;
                }
            }
            return FinalizeSprite(pixels, W, H, "SpatialIcon_Video");
        }

        private static Sprite BuildDriveSprite(bool isRemovable)
        {
            const int W = 160, H = 136;
            var pixels = new Color[W * H];
            float aa = 1.15f;

            for (int y = 0; y < H; y++)
            {
                for (int x = 0; x < W; x++)
                {
                    float px = x + 0.5f, py = y + 0.5f;
                    Color col = Color.clear;

                    float sdSh = SdRoundBox(px, py + 4f, W * 0.5f, 52f, 66f, 34f, 14f);
                    col = BlendOver(col, new Color(0.06f, 0.12f, 0.24f, 1f), (1f - Smoothstep(-2f, 10f, sdSh)) * 0.15f);

                    // Top chassis surface (gentle perspective)
                    float sdTop = SdRoundBox(px, py, W * 0.5f, 62f, 66f, 38f, 16f);
                    float topM = 1f - Smoothstep(-aa, aa, sdTop);
                    if (topM > 0.001f)
                    {
                        float t = Mathf.Clamp01((py - 24f) / 76f);
                        Color topCol = isRemovable
                            ? Color.Lerp(Hex(0xBDCCE3), Hex(0xE9F0FA), t)
                            : Color.Lerp(Hex(0xC5CDD8), Hex(0xEEF2F6), t);
                        col = BlendOver(col, topCol, topM);

                        // Front beveled face
                        float sdFront = SdRoundBox(px, py, W * 0.5f, 40f, 66f, 16f, 12f);
                        float fM = 1f - Smoothstep(-aa, aa, sdFront);
                        if (fM > 0.001f)
                        {
                            float tf = Mathf.Clamp01((py - 24f) / 32f);
                            Color fCol = isRemovable
                                ? Color.Lerp(Hex(0x6C88B2), Hex(0x8FA9CF), tf)
                                : Color.Lerp(Hex(0x7E8A9C), Hex(0xA4AFBF), tf);
                            col = BlendOver(col, fCol, fM * topM);
                        }

                        // Thin cobalt accent stripe on removable SSD/USB
                        if (isRemovable)
                        {
                            float sdStripe = SdRoundBox(px, py, W * 0.5f, 76f, 30f, 3.2f, 2f);
                            col = BlendOver(col, Hex(0x1473F2), (1f - Smoothstep(-aa, aa, sdStripe)) * topM);
                        }

                        // Subtle rim border
                        float rim = 1f - Smoothstep(0f, 2.0f, Mathf.Abs(sdTop + 1.0f));
                        col = BlendOver(col, new Color(0.14f, 0.22f, 0.34f, 0.24f), rim * topM);

                        // Front status LED dot
                        float lx = 116f, ly = 40f;
                        float dLed = Mathf.Sqrt((px - lx) * (px - lx) + (py - ly) * (py - ly)) - 4.5f;
                        Color ledCol = isRemovable ? Hex(0x38BDF8) : Hex(0x22C55E);
                        col = BlendOver(col, ledCol, (1f - Smoothstep(-aa, aa, dLed)) * topM);
                        float dSlot = SdRoundBox(px, py, 56f, 40f, 20f, 3.0f, 2.5f);
                        col = BlendOver(col, new Color(0.10f, 0.14f, 0.22f, 0.45f), (1f - Smoothstep(-aa, aa, dSlot)) * topM);
                    }

                    pixels[y * W + x] = col;
                }
            }
            return FinalizeSprite(pixels, W, H, isRemovable ? "SpatialIcon_RemovableDrive" : "SpatialIcon_Drive");
        }

        private static Sprite BuildTestChartSprite()
        {
            const int W = 160, H = 136;
            var pixels = new Color[W * H];
            float aa = 1.15f;

            for (int y = 0; y < H; y++)
            {
                for (int x = 0; x < W; x++)
                {
                    float px = x + 0.5f, py = y + 0.5f;
                    Color col = Color.clear;

                    float sdSh = SdRoundBox(px, py + 4f, W * 0.5f, 64f, 64f, 44f, 16f);
                    col = BlendOver(col, new Color(0.06f, 0.18f, 0.14f, 1f), (1f - Smoothstep(-2f, 10f, sdSh)) * 0.12f);

                    float sdBox = SdRoundBox(px, py, W * 0.5f, 68f, 66f, 46f, 16f);
                    float boxM = 1f - Smoothstep(-aa, aa, sdBox);
                    if (boxM > 0.001f)
                    {
                        float t = Mathf.Clamp01((py - 22f) / 92f);
                        col = BlendOver(col, Color.Lerp(Hex(0xBDEBD8), Hex(0xE6F9F1), t), boxM);
                        float rim = 1f - Smoothstep(0f, 2.0f, Mathf.Abs(sdBox + 1.0f));
                        col = BlendOver(col, new Color(0.06f, 0.52f, 0.34f, 0.25f), rim * boxM);

                        float cx = W * 0.5f, cy = 68f;
                        float r = Mathf.Sqrt((px - cx) * (px - cx) + (py - cy) * (py - cy));
                        float dR1 = Mathf.Abs(r - 24f) - 2.6f;
                        float dR2 = Mathf.Abs(r - 11f) - 2.4f;
                        float dH = SdSegment(px, py, cx - 32f, cy, cx + 32f, cy) - 1.8f;
                        float dV = SdSegment(px, py, cx, cy - 32f, cx, cy + 32f) - 1.8f;
                        float dDot = r - 4.2f;
                        float dg = Mathf.Min(dDot, Mathf.Min(Mathf.Min(dR1, dR2), Mathf.Min(dH, dV)));
                        col = BlendOver(col, Hex(0x0D9464), (1f - Smoothstep(-aa, aa, dg)) * boxM);
                    }

                    pixels[y * W + x] = col;
                }
            }
            return FinalizeSprite(pixels, W, H, "SpatialIcon_TestChart");
        }

        private static Sprite BuildSunSprite()
        {
            const int S = 96;
            var pixels = new Color[S * S];
            float cx = S * 0.5f, cy = S * 0.5f;
            float aa = 1.2f;

            for (int y = 0; y < S; y++)
            {
                for (int x = 0; x < S; x++)
                {
                    float dx = (x + 0.5f) - cx;
                    float dy = (y + 0.5f) - cy;
                    float d = Mathf.Sqrt(dx * dx + dy * dy) - 18.5f;

                    for (int i = 0; i < 8; i++)
                    {
                        float ang = i * (Mathf.PI * 0.25f);
                        float ca = Mathf.Cos(ang), sa = Mathf.Sin(ang);
                        float dRay = SdSegment(dx, dy, ca * 28f, sa * 28f, ca * 38f, sa * 38f) - 3.6f;
                        d = Mathf.Min(d, dRay);
                    }

                    float m = 1f - Smoothstep(-aa, aa, d);
                    pixels[y * S + x] = new Color(1f, 1f, 1f, m);
                }
            }
            return FinalizeSprite(pixels, S, S, "SpatialIcon_Sun");
        }

        private static Sprite BuildMoonSprite()
        {
            const int S = 96;
            var pixels = new Color[S * S];
            float cx = S * 0.5f, cy = S * 0.5f;
            float aa = 1.2f;

            for (int y = 0; y < S; y++)
            {
                for (int x = 0; x < S; x++)
                {
                    float dx = (x + 0.5f) - cx;
                    float dy = (y + 0.5f) - cy;
                    float dOuter = Mathf.Sqrt(dx * dx + dy * dy) - 33f;
                    float dCut = Mathf.Sqrt((dx - 13.5f) * (dx - 13.5f) + (dy - 10.5f) * (dy - 10.5f)) - 27f;
                    float d = Mathf.Max(dOuter, -dCut);
                    float m = 1f - Smoothstep(-aa, aa, d);
                    pixels[y * S + x] = new Color(1f, 1f, 1f, m);
                }
            }
            return FinalizeSprite(pixels, S, S, "SpatialIcon_Moon");
        }
    }
}
