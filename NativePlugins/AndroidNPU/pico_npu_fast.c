#include <jni.h>
#include <arm_neon.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;

static uint8_t* g_inLeftRgb = NULL;
static uint8_t* g_inRightRgb = NULL;
static size_t   g_inRgbCap = 0;

static uint8_t* g_outTmpRgb = NULL;
static size_t   g_outRgbCap = 0;

static uint8_t* g_outLeftRgba = NULL;
static uint8_t* g_outRightRgba = NULL;
static size_t   g_outRgbaCap = 0;

static float*   g_inFloatBuf = NULL;
static size_t   g_inFloatCap = 0;

static float*   g_outFloatBuf = NULL;
static size_t   g_outFloatCap = 0;

static float    g_gainLeft[3]  = {1.0f, 1.0f, 1.0f};
static float    g_gainRight[3] = {1.0f, 1.0f, 1.0f};

static inline float clampf_fast(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline int clampi_fast(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static void EnsureInRgb(size_t bytes) {
    if (bytes <= g_inRgbCap && g_inLeftRgb && g_inRightRgb) return;
    free(g_inLeftRgb);
    free(g_inRightRgb);
    size_t aligned = (bytes + 63) & ~(size_t)63;
    g_inLeftRgb  = (uint8_t*)aligned_alloc(64, aligned);
    g_inRightRgb = (uint8_t*)aligned_alloc(64, aligned);
    g_inRgbCap = bytes;
}

static void EnsureOutRgba(size_t pixels) {
    size_t rgbBytes  = pixels * 3;
    size_t rgbaBytes = pixels * 4;
    if (rgbaBytes <= g_outRgbaCap && g_outLeftRgba && g_outRightRgba && g_outTmpRgb) return;
    free(g_outTmpRgb);
    free(g_outLeftRgba);
    free(g_outRightRgba);
    g_outTmpRgb    = (uint8_t*)aligned_alloc(64, (rgbBytes  + 63) & ~(size_t)63);
    g_outLeftRgba  = (uint8_t*)aligned_alloc(64, (rgbaBytes + 63) & ~(size_t)63);
    g_outRightRgba = (uint8_t*)aligned_alloc(64, (rgbaBytes + 63) & ~(size_t)63);
    g_outRgbCap  = rgbBytes;
    g_outRgbaCap = rgbaBytes;
}

static void EnsureFloatBufs(size_t inFloats, size_t outFloats) {
    if (inFloats > g_inFloatCap || !g_inFloatBuf) {
        free(g_inFloatBuf);
        size_t bytes = ((inFloats * sizeof(float)) + 63) & ~(size_t)63;
        g_inFloatBuf = (float*)aligned_alloc(64, bytes);
        g_inFloatCap = inFloats;
    }
    if (outFloats > g_outFloatCap || !g_outFloatBuf) {
        free(g_outFloatBuf);
        size_t bytes = ((outFloats * sizeof(float)) + 63) & ~(size_t)63;
        g_outFloatBuf = (float*)aligned_alloc(64, bytes);
        g_outFloatCap = outFloats;
    }
}

static inline void UnpackRgbaRowToRgbNeon(const uint8_t* restrict src, uint8_t* restrict dst, int count) {
    int i = 0;
    for (; i + 16 <= count; i += 16) {
        uint8x16x4_t rgba = vld4q_u8(src + i * 4);
        uint8x16x3_t rgb;
        rgb.val[0] = rgba.val[0];
        rgb.val[1] = rgba.val[1];
        rgb.val[2] = rgba.val[2];
        vst3q_u8(dst + i * 3, rgb);
    }
    for (; i < count; ++i) {
        dst[i * 3 + 0] = src[i * 4 + 0];
        dst[i * 3 + 1] = src[i * 4 + 1];
        dst[i * 3 + 2] = src[i * 4 + 2];
    }
}

static inline void PackRgbToRgbaIdentityNeon(const uint8_t* restrict src, uint8_t* restrict dst, int count) {
    uint8x16_t vAlpha = vdupq_n_u8(255);
    int i = 0;
    for (; i + 16 <= count; i += 16) {
        uint8x16x3_t rgb = vld3q_u8(src + i * 3);
        uint8x16x4_t rgba;
        rgba.val[0] = rgb.val[0];
        rgba.val[1] = rgb.val[1];
        rgba.val[2] = rgb.val[2];
        rgba.val[3] = vAlpha;
        vst4q_u8(dst + i * 4, rgba);
    }
    for (; i < count; ++i) {
        dst[i * 4 + 0] = src[i * 3 + 0];
        dst[i * 4 + 1] = src[i * 3 + 1];
        dst[i * 4 + 2] = src[i * 3 + 2];
        dst[i * 4 + 3] = 255;
    }
}

static inline void PackRgbToRgbaLut3(const uint8_t* restrict src, uint8_t* restrict dst,
                                     const uint8_t* restrict lutR, const uint8_t* restrict lutG,
                                     const uint8_t* restrict lutB, int count) {
    for (int i = 0; i < count; ++i) {
        dst[i * 4 + 0] = lutR[src[i * 3 + 0]];
        dst[i * 4 + 1] = lutG[src[i * 3 + 1]];
        dst[i * 4 + 2] = lutB[src[i * 3 + 2]];
        dst[i * 4 + 3] = 255;
    }
}

void PicoFast_EnsureCapacity(int inSize, int outSize) {
    pthread_mutex_lock(&g_lock);
    EnsureInRgb((size_t)inSize * (size_t)inSize * 3);
    EnsureOutRgba((size_t)outSize * (size_t)outSize);
    pthread_mutex_unlock(&g_lock);
}

void PicoFast_PackStereoRgbaToRgb(const uint8_t* stereoRgba, int w, int h, int isStereo) {
    if (!stereoRgba || w <= 0 || h <= 0) return;
    pthread_mutex_lock(&g_lock);
    EnsureInRgb((size_t)w * (size_t)h * 3);

    if (!isStereo) {
        UnpackRgbaRowToRgbNeon(stereoRgba, g_inLeftRgb, w * h);
    } else {
        const size_t strideBytes  = (size_t)w * 2 * 4;
        const size_t halfRowBytes = (size_t)w * 4;
        const size_t rgbRowBytes  = (size_t)w * 3;
        for (int y = 0; y < h; ++y) {
            const uint8_t* rowPtr = stereoRgba + (size_t)y * strideBytes;
            UnpackRgbaRowToRgbNeon(rowPtr,                g_inLeftRgb  + (size_t)y * rgbRowBytes, w);
            UnpackRgbaRowToRgbNeon(rowPtr + halfRowBytes, g_inRightRgb + (size_t)y * rgbRowBytes, w);
        }
    }
    pthread_mutex_unlock(&g_lock);
}

void* PicoFast_GetOutLeftRgbaPtr(void)  { return g_outLeftRgba; }
void* PicoFast_GetOutRightRgbaPtr(void) { return g_outRightRgba; }

void PicoFast_GetColorGain(int eyeIndex, float* outRgb) {
    if (!outRgb) return;
    pthread_mutex_lock(&g_lock);
    const float* g = (eyeIndex == 0) ? g_gainLeft : g_gainRight;
    outRgb[0] = g[0];
    outRgb[1] = g[1];
    outRgb[2] = g[2];
    pthread_mutex_unlock(&g_lock);
}

JNIEXPORT jobject JNICALL
Java_com_pico_foveatedsr_npu_PicoNpuSrBridge_nativeGetInDirectBuffer(
    JNIEnv* env, jclass cls, jint eyeIndex, jint byteCount) {
    (void)cls;
    pthread_mutex_lock(&g_lock);
    EnsureInRgb((size_t)byteCount);
    uint8_t* ptr = (eyeIndex == 0) ? g_inLeftRgb : g_inRightRgb;
    jobject buf = (*env)->NewDirectByteBuffer(env, ptr, (jlong)byteCount);
    pthread_mutex_unlock(&g_lock);
    return buf;
}

JNIEXPORT jobject JNICALL
Java_com_pico_foveatedsr_npu_PicoNpuSrBridge_nativeGetOutRgbDirectBuffer(
    JNIEnv* env, jclass cls, jint outPixels) {
    (void)cls;
    pthread_mutex_lock(&g_lock);
    EnsureOutRgba((size_t)outPixels);
    jobject buf = (*env)->NewDirectByteBuffer(env, g_outTmpRgb, (jlong)outPixels * 3);
    pthread_mutex_unlock(&g_lock);
    return buf;
}

JNIEXPORT void JNICALL
Java_com_pico_foveatedsr_npu_PicoNpuSrBridge_nativePackUint8OutToRgba(
    JNIEnv* env, jclass cls, jint eyeIndex, jint inPixels, jint outPixels, jboolean identityLut, jbyteArray lutArr) {
    (void)cls;
    pthread_mutex_lock(&g_lock);
    EnsureOutRgba((size_t)outPixels);
    uint8_t* dst = (eyeIndex == 0) ? g_outLeftRgba : g_outRightRgba;
    const uint8_t* inRgb = (eyeIndex == 0) ? g_inLeftRgb : g_inRightRgb;

    uint8_t baseLut[256];
    if (identityLut) {
        for (int i = 0; i < 256; ++i) baseLut[i] = (uint8_t)i;
    } else {
        (*env)->GetByteArrayRegion(env, lutArr, 0, 256, (jbyte*)baseLut);
    }

    // Compute spatially-constant Global Patch Mean-Lock gain (applied in FP16 GPU shader ->
    // ZERO 8-bit integer LUT comb-gap color banding, ZERO dimming, AND pure 16-px NEON speed!)
    float gR = 1.0f, gG = 1.0f, gB = 1.0f;
    if (inRgb && inPixels > 0 && outPixels > 0) {
        uint64_t inR = 0, inG = 0, inB = 0;
        int inS = 0;
        for (int p = 0; p < inPixels; p += 8) {
            inR += inRgb[p * 3 + 0];
            inG += inRgb[p * 3 + 1];
            inB += inRgb[p * 3 + 2];
            inS++;
        }
        uint64_t outR = 0, outG = 0, outB = 0;
        int outS = 0;
        for (int p = 0; p < outPixels; p += 32) {
            outR += baseLut[g_outTmpRgb[p * 3 + 0]];
            outG += baseLut[g_outTmpRgb[p * 3 + 1]];
            outB += baseLut[g_outTmpRgb[p * 3 + 2]];
            outS++;
        }
        if (inS > 0 && outS > 0) {
            float mInR  = (float)inR  / (float)inS;
            float mInG  = (float)inG  / (float)inS;
            float mInB  = (float)inB  / (float)inS;
            float mOutR = (float)outR / (float)outS;
            float mOutG = (float)outG / (float)outS;
            float mOutB = (float)outB / (float)outS;
            gR = clampf_fast((mInR + 10.0f) / (mOutR + 10.0f), 0.92f, 1.08f);
            gG = clampf_fast((mInG + 10.0f) / (mOutG + 10.0f), 0.92f, 1.08f);
            gB = clampf_fast((mInB + 10.0f) / (mOutB + 10.0f), 0.92f, 1.08f);
        }
    }

    float* gDst = (eyeIndex == 0) ? g_gainLeft : g_gainRight;
    gDst[0] = gR;
    gDst[1] = gG;
    gDst[2] = gB;

    if (identityLut) {
        PackRgbToRgbaIdentityNeon(g_outTmpRgb, dst, outPixels);
    } else {
        PackRgbToRgbaLut3(g_outTmpRgb, dst, baseLut, baseLut, baseLut, outPixels);
    }
    pthread_mutex_unlock(&g_lock);
}

JNIEXPORT void JNICALL
Java_com_pico_foveatedsr_npu_PicoNpuSrBridge_nativeFillFloatInputFromEye(
    JNIEnv* env, jclass cls, jint eyeIndex, jint nInBytes, jfloatArray dstFloatArr, jfloatArray outMeanRgb) {
    (void)cls;
    pthread_mutex_lock(&g_lock);
    EnsureInRgb((size_t)nInBytes);
    const uint8_t* src = (eyeIndex == 0) ? g_inLeftRgb : g_inRightRgb;

    jfloat* dst = (jfloat*)(*env)->GetPrimitiveArrayCritical(env, dstFloatArr, NULL);
    if (!dst) {
        pthread_mutex_unlock(&g_lock);
        return;
    }

    const float inv255 = 1.0f / 255.0f;
    uint64_t sumR = 0, sumG = 0, sumB = 0;
    int nPixels = nInBytes / 3;
    for (int i = 0; i < nPixels; ++i) {
        uint8_t r = src[i * 3 + 0];
        uint8_t g = src[i * 3 + 1];
        uint8_t b = src[i * 3 + 2];
        dst[i * 3 + 0] = r * inv255;
        dst[i * 3 + 1] = g * inv255;
        dst[i * 3 + 2] = b * inv255;
        sumR += r; sumG += g; sumB += b;
    }
    (*env)->ReleasePrimitiveArrayCritical(env, dstFloatArr, dst, 0);

    float means[3];
    float denom = 255.0f * (float)(nPixels > 0 ? nPixels : 1);
    means[0] = (float)sumR / denom;
    means[1] = (float)sumG / denom;
    means[2] = (float)sumB / denom;
    (*env)->SetFloatArrayRegion(env, outMeanRgb, 0, 3, means);
    pthread_mutex_unlock(&g_lock);
}

JNIEXPORT void JNICALL
Java_com_pico_foveatedsr_npu_PicoNpuSrBridge_nativePackFloatOutToRgba(
    JNIEnv* env, jclass cls, jint eyeIndex, jint outPixels, jfloatArray srcFloatArr,
    jfloat meanInR, jfloat meanInG, jfloat meanInB) {
    (void)cls;
    pthread_mutex_lock(&g_lock);
    EnsureOutRgba((size_t)outPixels);
    uint8_t* dst = (eyeIndex == 0) ? g_outLeftRgba : g_outRightRgba;

    jfloat* src = (jfloat*)(*env)->GetPrimitiveArrayCritical(env, srcFloatArr, NULL);
    if (!src) {
        pthread_mutex_unlock(&g_lock);
        return;
    }

    double sumR = 0.0, sumG = 0.0, sumB = 0.0;
    int sampled = 0;
    for (int p = 0; p < outPixels; p += 8) {
        sumR += clampf_fast(src[p * 3 + 0], 0.0f, 1.0f);
        sumG += clampf_fast(src[p * 3 + 1], 0.0f, 1.0f);
        sumB += clampf_fast(src[p * 3 + 2], 0.0f, 1.0f);
        sampled++;
    }
    double inv = 1.0 / (double)(sampled > 0 ? sampled : 1);
    float gR = clampf_fast((meanInR + 0.04f) / ((float)(sumR * inv) + 0.04f), 0.92f, 1.08f) * 255.0f;
    float gG = clampf_fast((meanInG + 0.04f) / ((float)(sumG * inv) + 0.04f), 0.92f, 1.08f) * 255.0f;
    float gB = clampf_fast((meanInB + 0.04f) / ((float)(sumB * inv) + 0.04f), 0.92f, 1.08f) * 255.0f;

    const float32x4_t vZero = vdupq_n_f32(0.0f);
    const float32x4_t v255  = vdupq_n_f32(255.0f);
    const float32x4_t vHalf = vdupq_n_f32(0.5f);
    const float32x4_t vGR   = vdupq_n_f32(gR);
    const float32x4_t vGG   = vdupq_n_f32(gG);
    const float32x4_t vGB   = vdupq_n_f32(gB);
    const uint8x8_t   vA    = vdup_n_u8(255);

    int p = 0;
    for (; p + 8 <= outPixels; p += 8) {
        float32x4x3_t c0 = vld3q_f32(src + p * 3);
        float32x4x3_t c1 = vld3q_f32(src + (p + 4) * 3);

        uint32x4_t r0 = vcvtq_u32_f32(vminq_f32(v255, vmaxq_f32(vZero, vmlaq_f32(vHalf, c0.val[0], vGR))));
        uint32x4_t g0 = vcvtq_u32_f32(vminq_f32(v255, vmaxq_f32(vZero, vmlaq_f32(vHalf, c0.val[1], vGG))));
        uint32x4_t b0 = vcvtq_u32_f32(vminq_f32(v255, vmaxq_f32(vZero, vmlaq_f32(vHalf, c0.val[2], vGB))));

        uint32x4_t r1 = vcvtq_u32_f32(vminq_f32(v255, vmaxq_f32(vZero, vmlaq_f32(vHalf, c1.val[0], vGR))));
        uint32x4_t g1 = vcvtq_u32_f32(vminq_f32(v255, vmaxq_f32(vZero, vmlaq_f32(vHalf, c1.val[1], vGG))));
        uint32x4_t b1 = vcvtq_u32_f32(vminq_f32(v255, vmaxq_f32(vZero, vmlaq_f32(vHalf, c1.val[2], vGB))));

        uint16x8_t r16 = vcombine_u16(vqmovn_u32(r0), vqmovn_u32(r1));
        uint16x8_t g16 = vcombine_u16(vqmovn_u32(g0), vqmovn_u32(g1));
        uint16x8_t b16 = vcombine_u16(vqmovn_u32(b0), vqmovn_u32(b1));

        uint8x8x4_t out8;
        out8.val[0] = vqmovn_u16(r16);
        out8.val[1] = vqmovn_u16(g16);
        out8.val[2] = vqmovn_u16(b16);
        out8.val[3] = vA;
        vst4_u8(dst + p * 4, out8);
    }
    for (; p < outPixels; ++p) {
        int ir = (int)(src[p * 3 + 0] * gR + 0.5f);
        int ig = (int)(src[p * 3 + 1] * gG + 0.5f);
        int ib = (int)(src[p * 3 + 2] * gB + 0.5f);
        dst[p * 4 + 0] = (uint8_t)clampi_fast(ir, 0, 255);
        dst[p * 4 + 1] = (uint8_t)clampi_fast(ig, 0, 255);
        dst[p * 4 + 2] = (uint8_t)clampi_fast(ib, 0, 255);
        dst[p * 4 + 3] = 255;
    }

    (*env)->ReleasePrimitiveArrayCritical(env, srcFloatArr, src, JNI_ABORT);
    pthread_mutex_unlock(&g_lock);
}

/* Zero-GC DirectByteBuffer float I/O exports (eliminates 14+ MB/frame Java readFloat() allocations!) */
JNIEXPORT jobject JNICALL
Java_com_pico_foveatedsr_npu_PicoNpuSrBridge_nativeGetFloatInDirectBuffer(
    JNIEnv* env, jclass cls, jint nInFloats) {
    (void)cls;
    pthread_mutex_lock(&g_lock);
    EnsureFloatBufs((size_t)nInFloats, 0);
    jobject buf = (*env)->NewDirectByteBuffer(env, g_inFloatBuf, (jlong)nInFloats * (jlong)sizeof(float));
    pthread_mutex_unlock(&g_lock);
    return buf;
}

JNIEXPORT jobject JNICALL
Java_com_pico_foveatedsr_npu_PicoNpuSrBridge_nativeGetFloatOutDirectBuffer(
    JNIEnv* env, jclass cls, jint outPixels) {
    (void)cls;
    pthread_mutex_lock(&g_lock);
    size_t nOutFloats = (size_t)outPixels * 3;
    EnsureFloatBufs(0, nOutFloats);
    jobject buf = (*env)->NewDirectByteBuffer(env, g_outFloatBuf, (jlong)nOutFloats * (jlong)sizeof(float));
    pthread_mutex_unlock(&g_lock);
    return buf;
}

JNIEXPORT void JNICALL
Java_com_pico_foveatedsr_npu_PicoNpuSrBridge_nativeFillFloatDirectFromEye(
    JNIEnv* env, jclass cls, jint eyeIndex, jint nInBytes, jfloatArray outMeanRgb) {
    (void)cls;
    pthread_mutex_lock(&g_lock);
    EnsureInRgb((size_t)nInBytes);
    EnsureFloatBufs((size_t)nInBytes, 0);
    const uint8_t* src = (eyeIndex == 0) ? g_inLeftRgb : g_inRightRgb;
    float* dst = g_inFloatBuf;

    const float inv255 = 1.0f / 255.0f;
    const float32x4_t vInv = vdupq_n_f32(inv255);
    int i = 0;
    for (; i + 16 <= nInBytes; i += 16) {
        uint8x16_t b = vld1q_u8(src + i);
        uint16x8_t lo16 = vmovl_u8(vget_low_u8(b));
        uint16x8_t hi16 = vmovl_u8(vget_high_u8(b));
        vst1q_f32(dst + i +  0, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))), vInv));
        vst1q_f32(dst + i +  4, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), vInv));
        vst1q_f32(dst + i +  8, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))), vInv));
        vst1q_f32(dst + i + 12, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), vInv));
    }
    for (; i < nInBytes; ++i) dst[i] = src[i] * inv255;

    uint64_t sumR = 0, sumG = 0, sumB = 0;
    int nPixels = nInBytes / 3;
    int sampled = 0;
    for (int p = 0; p < nPixels; p += 4) {
        sumR += src[p * 3 + 0];
        sumG += src[p * 3 + 1];
        sumB += src[p * 3 + 2];
        sampled++;
    }
    float means[3];
    float denom = 255.0f * (float)(sampled > 0 ? sampled : 1);
    means[0] = (float)sumR / denom;
    means[1] = (float)sumG / denom;
    means[2] = (float)sumB / denom;
    (*env)->SetFloatArrayRegion(env, outMeanRgb, 0, 3, means);
    pthread_mutex_unlock(&g_lock);
}

JNIEXPORT void JNICALL
Java_com_pico_foveatedsr_npu_PicoNpuSrBridge_nativePackFloatDirectOutToRgba(
    JNIEnv* env, jclass cls, jint eyeIndex, jint outPixels,
    jfloat meanInR, jfloat meanInG, jfloat meanInB) {
    (void)env; (void)cls;
    pthread_mutex_lock(&g_lock);
    EnsureOutRgba((size_t)outPixels);
    uint8_t* dst = (eyeIndex == 0) ? g_outLeftRgba : g_outRightRgba;
    const float* src = g_outFloatBuf;
    if (!src) {
        pthread_mutex_unlock(&g_lock);
        return;
    }

    double sumR = 0.0, sumG = 0.0, sumB = 0.0;
    int sampled = 0;
    for (int p = 0; p < outPixels; p += 16) {
        sumR += clampf_fast(src[p * 3 + 0], 0.0f, 1.0f);
        sumG += clampf_fast(src[p * 3 + 1], 0.0f, 1.0f);
        sumB += clampf_fast(src[p * 3 + 2], 0.0f, 1.0f);
        sampled++;
    }
    double inv = 1.0 / (double)(sampled > 0 ? sampled : 1);
    float gR = clampf_fast((meanInR + 0.04f) / ((float)(sumR * inv) + 0.04f), 0.92f, 1.08f) * 255.0f;
    float gG = clampf_fast((meanInG + 0.04f) / ((float)(sumG * inv) + 0.04f), 0.92f, 1.08f) * 255.0f;
    float gB = clampf_fast((meanInB + 0.04f) / ((float)(sumB * inv) + 0.04f), 0.92f, 1.08f) * 255.0f;

    const float32x4_t vZero = vdupq_n_f32(0.0f);
    const float32x4_t v255  = vdupq_n_f32(255.0f);
    const float32x4_t vHalf = vdupq_n_f32(0.5f);
    const float32x4_t vGR   = vdupq_n_f32(gR);
    const float32x4_t vGG   = vdupq_n_f32(gG);
    const float32x4_t vGB   = vdupq_n_f32(gB);
    const uint8x8_t   vA    = vdup_n_u8(255);

    int p = 0;
    for (; p + 8 <= outPixels; p += 8) {
        float32x4x3_t c0 = vld3q_f32(src + p * 3);
        float32x4x3_t c1 = vld3q_f32(src + (p + 4) * 3);

        uint32x4_t r0 = vcvtq_u32_f32(vminq_f32(v255, vmaxq_f32(vZero, vmlaq_f32(vHalf, c0.val[0], vGR))));
        uint32x4_t g0 = vcvtq_u32_f32(vminq_f32(v255, vmaxq_f32(vZero, vmlaq_f32(vHalf, c0.val[1], vGG))));
        uint32x4_t b0 = vcvtq_u32_f32(vminq_f32(v255, vmaxq_f32(vZero, vmlaq_f32(vHalf, c0.val[2], vGB))));

        uint32x4_t r1 = vcvtq_u32_f32(vminq_f32(v255, vmaxq_f32(vZero, vmlaq_f32(vHalf, c1.val[0], vGR))));
        uint32x4_t g1 = vcvtq_u32_f32(vminq_f32(v255, vmaxq_f32(vZero, vmlaq_f32(vHalf, c1.val[1], vGG))));
        uint32x4_t b1 = vcvtq_u32_f32(vminq_f32(v255, vmaxq_f32(vZero, vmlaq_f32(vHalf, c1.val[2], vGB))));

        uint16x8_t r16 = vcombine_u16(vqmovn_u32(r0), vqmovn_u32(r1));
        uint16x8_t g16 = vcombine_u16(vqmovn_u32(g0), vqmovn_u32(g1));
        uint16x8_t b16 = vcombine_u16(vqmovn_u32(b0), vqmovn_u32(b1));

        uint8x8x4_t out8;
        out8.val[0] = vqmovn_u16(r16);
        out8.val[1] = vqmovn_u16(g16);
        out8.val[2] = vqmovn_u16(b16);
        out8.val[3] = vA;
        vst4_u8(dst + p * 4, out8);
    }
    for (; p < outPixels; ++p) {
        int ir = (int)(src[p * 3 + 0] * gR + 0.5f);
        int ig = (int)(src[p * 3 + 1] * gG + 0.5f);
        int ib = (int)(src[p * 3 + 2] * gB + 0.5f);
        dst[p * 4 + 0] = (uint8_t)clampi_fast(ir, 0, 255);
        dst[p * 4 + 1] = (uint8_t)clampi_fast(ig, 0, 255);
        dst[p * 4 + 2] = (uint8_t)clampi_fast(ib, 0, 255);
        dst[p * 4 + 3] = 255;
    }

    float* gDst = (eyeIndex == 0) ? g_gainLeft : g_gainRight;
    gDst[0] = 1.0f; gDst[1] = 1.0f; gDst[2] = 1.0f;
    pthread_mutex_unlock(&g_lock);
}
