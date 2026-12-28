package com.pico.foveatedsr.npu;

import android.content.Context;
import android.util.Log;

import com.google.ai.edge.litert.Accelerator;
import com.google.ai.edge.litert.BuiltinNpuAcceleratorProvider;
import com.google.ai.edge.litert.CompiledModel;
import com.google.ai.edge.litert.Environment;
import com.google.ai.edge.litert.TensorBuffer;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Turbo Zero-Copy Qualcomm Hexagon HTP v81 NPU Super-Resolution engine
 * built on Google LiteRT 2.5.0 + Qualcomm QNN 2.53.0 + ARM64 NEON libPicoNpuFast.so.
 *
 * Zero-GC Fast Path:
 *   - C# packs a single combined stereo ReadPixels buffer directly into native ARM64 NEON memory.
 *   - Java wraps those exact native pointers as DirectByteBuffers (ZERO JNI byte[] copies!).
 *   - W8A8 INT8 models (440-627 KB, fits in Hexagon VTCM SRAM) execute 100% UINT8 I/O + NEON RGB->RGBA.
 *   - FP16 models use ARM64 NEON F32->RGBA with spatially-constant global patch mean-lock.
 *   - C# uploads Texture2D directly from native IntPtr (ZERO JNI sbyte[] marshaling!).
 */
public final class PicoNpuSrBridge {
    private static final String TAG = "PicoNpuSR";
    private static final boolean NATIVE_FAST_LOADED;

    static {
        boolean ok = false;
        try {
            System.loadLibrary("PicoNpuFast");
            ok = true;
            Log.i(TAG, "Loaded ARM64 NEON native fast bridge: libPicoNpuFast.so");
        } catch (Throwable t) {
            Log.e(TAG, "Failed to load libPicoNpuFast.so: " + t.getMessage());
        }
        NATIVE_FAST_LOADED = ok;
    }

    // Native ARM64 NEON JNI exports (implemented in libPicoNpuFast.so)
    private static native ByteBuffer nativeGetInDirectBuffer(int eyeIndex, int byteCount);
    private static native ByteBuffer nativeGetOutRgbDirectBuffer(int outPixels);
    private static native void nativePackUint8OutToRgba(int eyeIndex, int inPixels, int outPixels, boolean identityLut, byte[] lut);
    private static native ByteBuffer nativeGetFloatInDirectBuffer(int nInFloats);
    private static native ByteBuffer nativeGetFloatOutDirectBuffer(int outPixels);
    private static native void nativeFillFloatDirectFromEye(int eyeIndex, int nInBytes, float[] outMeanRgb);
    private static native void nativePackFloatDirectOutToRgba(int eyeIndex, int outPixels, float mR, float mG, float mB);

    private final Context appContext;
    private final ExecutorService npuExecutor = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "HexagonNpuSrWorker");
        t.setPriority(Thread.MAX_PRIORITY - 1);
        return t;
    });

    // Owned exclusively by npuExecutor thread
    private Environment env;
    private CompiledModel model;
    private List<TensorBuffer> inputBuffers;
    private List<TensorBuffer> outputBuffers;
    private ByteBuffer directInLeft;
    private ByteBuffer directInRight;
    private ByteBuffer directOutRgb;
    private ByteBuffer directFloatIn;
    private ByteBuffer directFloatOut;
    private final float[] tmpMeans = new float[3];

    private String loadedAssetPath = "";
    private int activeInSize = 0;
    private int activeOutSize = 0;
    private boolean activeFloatIo = false;
    private boolean identityDequantLut = true;
    private int inBytes = 0;
    private int outPixels = 0;

    private final Object resultLock = new Object();
    private int completedOutSize = 0;
    private long completedJobId = 0;

    private final AtomicBoolean busy = new AtomicBoolean(false);
    private final AtomicBoolean ready = new AtomicBoolean(false);
    private final AtomicBoolean loading = new AtomicBoolean(false);
    private final AtomicBoolean hasResult = new AtomicBoolean(false);
    private final AtomicBoolean disposed = new AtomicBoolean(false);

    private volatile float lastNpuMs = 0f;
    private volatile float lastInitMs = 0f;
    private volatile boolean fullAccel = false;
    private volatile String lastError = "";

    private final byte[] outDequantLut = new byte[256];

    public PicoNpuSrBridge(Context context) {
        this.appContext = context.getApplicationContext();
        rebuildDequantLut(1.0f / 255.0f, 0, true);
        Log.i(TAG, "PicoNpuSrBridge created. nativeFast=" + NATIVE_FAST_LOADED
                + " nativeLibDir=" + appContext.getApplicationInfo().nativeLibraryDir);
    }

    private void configureDequantForModel(String assetPath) {
        if (assetPath.contains("realesr_x4v3_w8a8")) {
            rebuildDequantLut(0.004972139373421669f, 25, false);
        } else if (assetPath.contains("sesr_m5_w8a8")) {
            rebuildDequantLut(0.004251332487910986f, 12, false);
        } else {
            // Our calibrated W8A8 models & QuickSRNet use exact identity [0..255] UINT8 output!
            rebuildDequantLut(1.0f / 255.0f, 0, true);
        }
    }

    private void rebuildDequantLut(float scale, int zp, boolean isIdentity) {
        identityDequantLut = isIdentity;
        for (int q = 0; q < 256; q++) {
            float y = (q - zp) * scale;
            if (y < 0.0f) y = 0.0f;
            else if (y > 1.0f) y = 1.0f;
            outDequantLut[q] = (byte) Math.round(y * 255.0f);
        }
    }

    private void allocateBuffersForSize(int inSize, int scale, boolean isFloatIo) {
        int outSize = inSize * scale;
        activeInSize = inSize;
        activeOutSize = outSize;
        activeFloatIo = isFloatIo;
        inBytes = inSize * inSize * 3;
        outPixels = outSize * outSize;

        if (isFloatIo) {
            directInLeft = null;
            directInRight = null;
            directOutRgb = null;
            if (NATIVE_FAST_LOADED) {
                directFloatIn = nativeGetFloatInDirectBuffer(inBytes).order(ByteOrder.nativeOrder());
                directFloatOut = nativeGetFloatOutDirectBuffer(outPixels).order(ByteOrder.nativeOrder());
            } else {
                directFloatIn = ByteBuffer.allocateDirect(inBytes * 4).order(ByteOrder.nativeOrder());
                directFloatOut = ByteBuffer.allocateDirect(outPixels * 3 * 4).order(ByteOrder.nativeOrder());
            }
        } else {
            directFloatIn = null;
            directFloatOut = null;
            if (NATIVE_FAST_LOADED) {
                directInLeft = nativeGetInDirectBuffer(0, inBytes).order(ByteOrder.nativeOrder());
                directInRight = nativeGetInDirectBuffer(1, inBytes).order(ByteOrder.nativeOrder());
                directOutRgb = nativeGetOutRgbDirectBuffer(outPixels).order(ByteOrder.nativeOrder());
            } else {
                directInLeft = ByteBuffer.allocateDirect(inBytes).order(ByteOrder.nativeOrder());
                directInRight = ByteBuffer.allocateDirect(inBytes).order(ByteOrder.nativeOrder());
                directOutRgb = ByteBuffer.allocateDirect(outPixels * 3).order(ByteOrder.nativeOrder());
            }
        }

        synchronized (resultLock) {
            completedOutSize = outSize;
        }
    }

    public void loadModelAsync(final String assetPath, final int inSize, final boolean isFloatIo) {
        loadModelAsync(assetPath, inSize, 4, isFloatIo);
    }

    public void loadModelAsync(final String assetPath, final int inSize, final int scale, final boolean isFloatIo) {
        if (disposed.get() || assetPath == null || assetPath.isEmpty()) return;
        loading.set(true);
        ready.set(false);
        hasResult.set(false);
        lastError = "";

        npuExecutor.execute(() -> {
            if (disposed.get()) return;
            if (assetPath.equals(loadedAssetPath) && model != null
                    && activeInSize == inSize && activeOutSize == inSize * scale && activeFloatIo == isFloatIo) {
                ready.set(true);
                loading.set(false);
                return;
            }

            long t0 = System.nanoTime();
            closeModelOnWorker();
            try {
                if (env == null) {
                    BuiltinNpuAcceleratorProvider provider = new BuiltinNpuAcceleratorProvider(appContext);
                    env = Environment.create(appContext, provider);
                    Log.i(TAG, "LiteRT Environment created. Avail=" + env.getAvailableAccelerators()
                            + " libReady=" + provider.isLibraryReady());
                }

                CompiledModel.QualcommOptions qOpts = new CompiledModel.QualcommOptions(
                        null, null, null, null, null,
                        Boolean.TRUE,
                        Boolean.TRUE,
                        CompiledModel.QualcommOptions.HtpPerformanceMode.BURST,
                        null, null, null, null, null,
                        CompiledModel.QualcommOptions.OptimizationLevel.HTP_OPTIMIZE_FOR_INFERENCE,
                        null, null, null, null
                );

                try {
                    CompiledModel.Options opts = new CompiledModel.Options(Accelerator.NPU);
                    opts.disableAutoFallbackToCpu();
                    opts.setQualcommOptions(qOpts);
                    model = CompiledModel.create(appContext.getAssets(), assetPath, opts, env);
                } catch (Throwable pureNpuEx) {
                    Log.w(TAG, "Pure NPU compile rejected " + assetPath + " (" + pureNpuEx.getMessage() + "); retrying NPU+CPU hybrid...");
                    CompiledModel.Options hybridOpts = new CompiledModel.Options(Accelerator.NPU, Accelerator.CPU);
                    hybridOpts.setQualcommOptions(qOpts);
                    model = CompiledModel.create(appContext.getAssets(), assetPath, hybridOpts, env);
                }

                fullAccel = model.isNonCpuFullyAccelerated();
                inputBuffers = model.createInputBuffers();
                outputBuffers = model.createOutputBuffers();

                allocateBuffersForSize(inSize, scale, isFloatIo);
                configureDequantForModel(assetPath);

                // 2 warmup passes on Hexagon HTP v81
                if (isFloatIo) {
                    directFloatIn.clear();
                    inputBuffers.get(0).write(directFloatIn);
                } else {
                    directInLeft.clear();
                    inputBuffers.get(0).write(directInLeft);
                }
                model.run(inputBuffers, outputBuffers);
                model.run(inputBuffers, outputBuffers);

                loadedAssetPath = assetPath;
                lastInitMs = (System.nanoTime() - t0) / 1e6f;
                lastError = "";
                ready.set(true);
                Log.i(TAG, String.format("Loaded NPU model %s (%d->%d, f32io=%s, idLut=%s) in %.1fms (nonCpuFull=%s)",
                        assetPath, activeInSize, activeOutSize, isFloatIo, identityDequantLut, lastInitMs, fullAccel));
            } catch (Throwable t) {
                lastError = t.getClass().getSimpleName() + ": " + t.getMessage();
                Log.e(TAG, "Failed to load NPU model " + assetPath, t);
                closeModelOnWorker();
            } finally {
                loading.set(false);
            }
        });
    }

    /**
     * Zero-copy submission: C# already packed stereo RGB24 into libPicoNpuFast.so native memory!
     */
    public boolean trySubmitNativeJob(final boolean isStereo, final long jobId) {
        if (!ready.get() || disposed.get() || !NATIVE_FAST_LOADED) return false;
        if (!busy.compareAndSet(false, true)) return false;

        final int jobInBytes = inBytes;
        final int jobOutPixels = outPixels;
        final int jobOutSize = activeOutSize;
        final boolean jobFloatIo = activeFloatIo;

        npuExecutor.execute(() -> {
            try {
                if (disposed.get() || model == null || inputBuffers == null || outputBuffers == null) return;
                if (activeInSize * activeInSize * 3 != jobInBytes) return;

                long t0 = System.nanoTime();

                if (jobFloatIo) {
                    runFloatEyeNative(0, jobInBytes, jobOutPixels);
                    if (isStereo) {
                        runFloatEyeNative(1, jobInBytes, jobOutPixels);
                    }
                } else {
                    int jobInPixels = jobInBytes / 3;
                    runUint8EyeNative(0, directInLeft, jobInPixels, jobOutPixels);
                    if (isStereo) {
                        runUint8EyeNative(1, directInRight, jobInPixels, jobOutPixels);
                    }
                }

                long nowNs = System.nanoTime();
                lastNpuMs = (nowNs - t0) / 1e6f;
                if (nowNs - lastPerfLogNs > 3_000_000_000L) {
                    lastPerfLogNs = nowNs;
                    Log.i(TAG, String.format("NPU perf %s: %.2fms stereo=%s (%d->%d)",
                            loadedAssetPath, lastNpuMs, isStereo, activeInSize, activeOutSize));
                }
                synchronized (resultLock) {
                    completedJobId = jobId;
                    completedOutSize = jobOutSize;
                }
                hasResult.set(true);
            } catch (Throwable t) {
                lastError = t.getClass().getSimpleName() + ": " + t.getMessage();
                Log.e(TAG, "NPU inference error", t);
            } finally {
                busy.set(false);
            }
        });
        return true;
    }

    private long lastPerfLogNs = 0;

    private void runUint8EyeNative(int eyeIndex, ByteBuffer inBuf, int nInPixels, int nOutPixels) throws Exception {
        inBuf.clear();
        inputBuffers.get(0).write(inBuf);
        model.run(inputBuffers, outputBuffers);
        directOutRgb.clear();
        outputBuffers.get(0).read(directOutRgb);
        nativePackUint8OutToRgba(eyeIndex, nInPixels, nOutPixels, identityDequantLut, outDequantLut);
    }

    private void runFloatEyeNative(int eyeIndex, int nInBytes, int nOutPixels) throws Exception {
        nativeFillFloatDirectFromEye(eyeIndex, nInBytes, tmpMeans);
        directFloatIn.clear();
        inputBuffers.get(0).write(directFloatIn);
        model.run(inputBuffers, outputBuffers);
        directFloatOut.clear();
        outputBuffers.get(0).read(directFloatOut);
        nativePackFloatDirectOutToRgba(eyeIndex, nOutPixels, tmpMeans[0], tmpMeans[1], tmpMeans[2]);
    }

    public boolean isReady() { return ready.get(); }
    public boolean isLoading() { return loading.get(); }
    public boolean isBusy() { return busy.get(); }
    public boolean hasNewResult() { return hasResult.get(); }
    public boolean isFullAccel() { return fullAccel; }
    public float getLastNpuMs() { return lastNpuMs; }
    public float getLastInitMs() { return lastInitMs; }
    public String getLastError() { return lastError; }
    public int getActiveInSize() { return activeInSize; }
    public int getCompletedOutSize() { synchronized (resultLock) { return completedOutSize; } }
    public long getCompletedJobId() { synchronized (resultLock) { return completedJobId; } }

    public void ackResult() { hasResult.set(false); }

    public void unloadAsync() {
        ready.set(false);
        hasResult.set(false);
        npuExecutor.execute(this::closeModelOnWorker);
    }

    public void shutdown() {
        if (!disposed.compareAndSet(false, true)) return;
        ready.set(false);
        hasResult.set(false);
        npuExecutor.execute(() -> {
            closeModelOnWorker();
            if (env != null) {
                try { env.close(); } catch (Throwable ignored) {}
                env = null;
            }
        });
        npuExecutor.shutdown();
    }

    private void closeModelOnWorker() {
        if (inputBuffers != null) {
            for (TensorBuffer tb : inputBuffers) {
                try { tb.close(); } catch (Throwable ignored) {}
            }
            inputBuffers = null;
        }
        if (outputBuffers != null) {
            for (TensorBuffer tb : outputBuffers) {
                try { tb.close(); } catch (Throwable ignored) {}
            }
            outputBuffers = null;
        }
        if (model != null) {
            try { model.close(); } catch (Throwable ignored) {}
            model = null;
        }
        loadedAssetPath = "";
        fullAccel = false;
    }
}
