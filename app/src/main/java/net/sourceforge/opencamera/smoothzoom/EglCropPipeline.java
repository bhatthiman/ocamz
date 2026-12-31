package net.sourceforge.opencamera.smoothzoom;

import android.graphics.SurfaceTexture;
import android.opengl.EGL14;
import android.opengl.EGLConfig;
import android.opengl.EGLContext;
import android.opengl.EGLDisplay;
import android.opengl.EGLExt;
import android.opengl.EGLSurface;
import android.opengl.GLES11Ext;
import android.opengl.GLES20;
import android.opengl.Matrix;
import android.os.Handler;
import android.os.HandlerThread;
import android.util.Log;
import android.view.Surface;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

/**
 * EGL14 / OpenGL ES pipeline that consumes a high-res (e.g. 3840x2160) Camera2 SurfaceTexture
 * and renders a sub-pixel cropped, anti-aliased 720p image to:
 * <ol>
 *   <li>the live preview {@link Surface} (WYSIWYG), and</li>
 *   <li>the {@link android.media.MediaCodec} encoder input {@link Surface} while recording.</li>
 * </ol>
 *
 * <p>Uses {@code GL_OES_EGL_image_external} (ES 2.0 shader) for maximum Adreno/Mali/PowerVR
 * compatibility while still running on an ES 2/3-capable EGL14 context with
 * {@code EGL_RECORDABLE_ANDROID}.
 */
public final class EglCropPipeline {
    private static final String TAG = "EglCropPipeline";
    private static final int EGL_RECORDABLE_ANDROID = 0x3142;

    /** Listener notified on frame ticks (dispatched on the GL thread — keep lightweight). */
    public interface FrameListener {
        /** Called when HybridZoomCoordinator requests a new discrete Camera2 CONTROL_ZOOM_RATIO. */
        void onOpticalAnchorChanged(float newAnchorRatio);

        /** Called periodically for HUD updates (phase, effective zoom, active physical lens). */
        void onZoomDecision(HybridZoomCoordinator.FrameZoomDecision decision, long frameTimestampNs);

        /** Called when the sweep reaches DONE and autoStopOnComplete is enabled. */
        void onSweepCompleted();

        /** Called if a GL/EGL error prevents continued rendering. */
        void onError(Exception e);
    }

    private static final String VERTEX_SHADER =
            "uniform mat4 uTexMatrix;\n" +
            "uniform float uUvScale;\n" +
            "uniform vec2 uAspectCrop;\n" +
            "attribute vec4 aPosition;\n" +
            "attribute vec4 aTexCoord;\n" +
            "varying vec2 vCropUv;\n" +
            "varying vec2 vTexCoord;\n" +
            "void main() {\n" +
            "    gl_Position = aPosition;\n" +
            "    vec2 centered = (aTexCoord.xy - vec2(0.5)) * (uUvScale * uAspectCrop) + vec2(0.5);\n" +
            "    vCropUv = centered;\n" +
            "    vTexCoord = (uTexMatrix * vec4(centered, 0.0, 1.0)).xy;\n" +
            "}\n";

    /**
     * Adaptive anti-aliased downsampler.
     *
     * <p>When downscaling 4K-&gt;720p at 1.0x (factor = 3.0), standard bilinear sampling shimmers
     * across fine edges during slow zooms. We blend a 3x3 weighted tent kernel in pre-transform
     * UV space (transformed by uTexMatrix) with a sharp center sample as downscaleFactor -&gt; 1.0.
     */
    private static final String FRAGMENT_SHADER =
            "#extension GL_OES_EGL_image_external : require\n" +
            "precision mediump float;\n" +
            "uniform samplerExternalOES sTexture;\n" +
            "uniform mat4 uTexMatrix;\n" +
            "uniform vec2 uSampleStep;\n" +
            "uniform float uFilterBlend;\n" + // 0.0 = sharp center/1:1, 1.0 = 3x3 anti-aliased tent
            "varying vec2 vCropUv;\n" +
            "varying vec2 vTexCoord;\n" +
            "vec3 sampleTransformed(vec2 uv) {\n" +
            "    vec2 t = (uTexMatrix * vec4(uv, 0.0, 1.0)).xy;\n" +
            "    return texture2D(sTexture, t).rgb;\n" +
            "}\n" +
            "void main() {\n" +
            "    vec3 c = texture2D(sTexture, vTexCoord).rgb;\n" +
            "    if (uFilterBlend <= 0.01) {\n" +
            "        gl_FragColor = vec4(c, 1.0);\n" +
            "        return;\n" +
            "    }\n" +
            "    vec2 dx = vec2(uSampleStep.x, 0.0);\n" +
            "    vec2 dy = vec2(0.0, uSampleStep.y);\n" +
            "    vec3 n  = sampleTransformed(vCropUv - dy);\n" +
            "    vec3 s  = sampleTransformed(vCropUv + dy);\n" +
            "    vec3 w  = sampleTransformed(vCropUv - dx);\n" +
            "    vec3 e  = sampleTransformed(vCropUv + dx);\n" +
            "    vec3 nw = sampleTransformed(vCropUv - dx - dy);\n" +
            "    vec3 ne = sampleTransformed(vCropUv + dx - dy);\n" +
            "    vec3 sw = sampleTransformed(vCropUv - dx + dy);\n" +
            "    vec3 se = sampleTransformed(vCropUv + dx + dy);\n" +
            "    // Tent/Gaussian-like 3x3 weights sum = 16.\n" +
            "    vec3 aa = (c * 4.0 + (n + s + w + e) * 2.0 + (nw + ne + sw + se)) * 0.0625;\n" +
            "    // Blend smoothly based on active downscale factor (full AA at 4K->720p 1x, sharp at 3x).\n" +
            "    vec3 outColor = mix(c, aa, uFilterBlend);\n" +
            "    gl_FragColor = vec4(outColor, 1.0);\n" +
            "}\n";

    private static final float[] QUAD_POSITIONS = {
            -1f, -1f,
             1f, -1f,
            -1f,  1f,
             1f,  1f
    };

    private static final float[] QUAD_TEX_COORDS = {
            0f, 0f,
            1f, 0f,
            0f, 1f,
            1f, 1f
    };

    private final int srcWidth;
    private final int srcHeight;
    private final int dstWidth;
    private final int dstHeight;
    private final HybridZoomCoordinator coordinator;
    private final FrameListener listener;
    private final boolean autoStopOnComplete;

    private final FloatBuffer posBuffer;
    private final FloatBuffer texBuffer;
    private final float[] stMatrix = new float[16];

    private HandlerThread glThread;
    private Handler glHandler;

    private EGLDisplay eglDisplay = EGL14.EGL_NO_DISPLAY;
    private EGLContext eglContext = EGL14.EGL_NO_CONTEXT;
    private EGLConfig eglConfig;
    private EGLSurface eglOffscreenSurface = EGL14.EGL_NO_SURFACE;
    private EGLSurface eglPreviewSurface = EGL14.EGL_NO_SURFACE;
    private EGLSurface eglEncoderSurface = EGL14.EGL_NO_SURFACE;

    private int oesTexId = -1;
    private int program = 0;
    private int uTexMatrixLoc = -1;
    private int uUvScaleLoc = -1;
    private int uAspectCropLoc = -1;
    private int uSampleStepLoc = -1;
    private int uFilterBlendLoc = -1;
    private int aPositionLoc = -1;
    private int aTexCoordLoc = -1;

    private SurfaceTexture cameraSurfaceTexture;
    private Surface cameraInputSurface;

    private int previewWidth = 0;
    private int previewHeight = 0;
    private volatile boolean recordingActive = false;
    private boolean firstEncodedFrameSeen = false;
    private long firstEncodedTsNs = 0L;
    private long lastEncodedPtsNs = -1L;
    private boolean completionNotified = false;
    private int encodedFrameCount = 0;

    public EglCropPipeline(
            int srcWidth,
            int srcHeight,
            int dstWidth,
            int dstHeight,
            HybridZoomCoordinator coordinator,
            boolean autoStopOnComplete,
            FrameListener listener) {
        this.srcWidth = srcWidth;
        this.srcHeight = srcHeight;
        this.dstWidth = dstWidth;
        this.dstHeight = dstHeight;
        this.coordinator = coordinator;
        this.autoStopOnComplete = autoStopOnComplete;
        this.listener = listener;

        posBuffer = ByteBuffer.allocateDirect(QUAD_POSITIONS.length * 4)
                .order(ByteOrder.nativeOrder()).asFloatBuffer();
        posBuffer.put(QUAD_POSITIONS).position(0);

        texBuffer = ByteBuffer.allocateDirect(QUAD_TEX_COORDS.length * 4)
                .order(ByteOrder.nativeOrder()).asFloatBuffer();
        texBuffer.put(QUAD_TEX_COORDS).position(0);

        Matrix.setIdentityM(stMatrix, 0);
    }

    /** Initializes EGL/GLES and returns the Camera2 input Surface backed by SurfaceTexture. */
    public Surface start() throws Exception {
        glThread = new HandlerThread("SmoothZoomGL", Thread.MAX_PRIORITY - 1);
        glThread.start();
        glHandler = new Handler(glThread.getLooper());

        final CountDownLatch latch = new CountDownLatch(1);
        final AtomicReference<Exception> initErr = new AtomicReference<>();
        glHandler.post(() -> {
            try {
                initEgl();
                initGlResources();
                cameraSurfaceTexture = new SurfaceTexture(oesTexId);
                cameraSurfaceTexture.setDefaultBufferSize(srcWidth, srcHeight);
                cameraSurfaceTexture.setOnFrameAvailableListener(this::onCameraFrameAvailable, glHandler);
                cameraInputSurface = new Surface(cameraSurfaceTexture);
            } catch (Exception e) {
                initErr.set(e);
            } finally {
                latch.countDown();
            }
        });

        if (!latch.await(5, TimeUnit.SECONDS)) {
            throw new IllegalStateException("Timed out initializing EglCropPipeline");
        }
        if (initErr.get() != null) {
            release();
            throw initErr.get();
        }
        return cameraInputSurface;
    }

    /** Attaches or replaces the live preview surface (safe to call while camera is running). */
    public void setPreviewSurface(final Surface surface, final int width, final int height) {
        Handler h = glHandler;
        if (h == null) return;
        h.post(() -> {
            destroyPreviewSurface();
            previewWidth = width;
            previewHeight = height;
            if (surface != null && surface.isValid() && eglDisplay != EGL14.EGL_NO_DISPLAY) {
                int[] attribs = { EGL14.EGL_NONE };
                eglPreviewSurface = EGL14.eglCreateWindowSurface(eglDisplay, eglConfig, surface, attribs, 0);
                if (eglPreviewSurface == null || eglPreviewSurface == EGL14.EGL_NO_SURFACE) {
                    Log.w(TAG, "Failed to create preview EGL surface");
                    eglPreviewSurface = EGL14.EGL_NO_SURFACE;
                }
            }
        });
    }

    /** Attaches the MediaCodec input Surface and begins stamping presentation timestamps. */
    public void startRecording(final Surface encoderSurface) throws InterruptedException {
        final CountDownLatch latch = new CountDownLatch(1);
        glHandler.post(() -> {
            try {
                destroyEncoderSurface();
                if (encoderSurface != null && encoderSurface.isValid()) {
                    int[] attribs = { EGL14.EGL_NONE };
                    eglEncoderSurface = EGL14.eglCreateWindowSurface(
                            eglDisplay, eglConfig, encoderSurface, attribs, 0);
                    firstEncodedFrameSeen = false;
                    firstEncodedTsNs = 0L;
                    lastEncodedPtsNs = -1L;
                    completionNotified = false;
                    encodedFrameCount = 0;
                    recordingActive = (eglEncoderSurface != EGL14.EGL_NO_SURFACE);
                }
            } finally {
                latch.countDown();
            }
        });
        latch.await(2, TimeUnit.SECONDS);
    }

    /** Detaches the encoder EGL surface while keeping preview alive. */
    public int stopRecording() throws InterruptedException {
        recordingActive = false;
        final int[] countOut = new int[1];
        Handler h = glHandler;
        if (h == null) return 0;
        final CountDownLatch latch = new CountDownLatch(1);
        h.post(() -> {
            countOut[0] = encodedFrameCount;
            destroyEncoderSurface();
            makeCurrent(eglOffscreenSurface);
            latch.countDown();
        });
        latch.await(2, TimeUnit.SECONDS);
        return countOut[0];
    }

    public long getFirstEncodedTimestampNs() {
        return firstEncodedTsNs;
    }

    public void release() {
        recordingActive = false;
        Handler h = glHandler;
        if (h != null) {
            final CountDownLatch latch = new CountDownLatch(1);
            h.post(() -> {
                try {
                    if (cameraSurfaceTexture != null) {
                        cameraSurfaceTexture.setOnFrameAvailableListener(null);
                    }
                    if (cameraInputSurface != null) {
                        cameraInputSurface.release();
                        cameraInputSurface = null;
                    }
                    if (cameraSurfaceTexture != null) {
                        cameraSurfaceTexture.release();
                        cameraSurfaceTexture = null;
                    }
                    destroyPreviewSurface();
                    destroyEncoderSurface();
                    if (program != 0) {
                        GLES20.glDeleteProgram(program);
                        program = 0;
                    }
                    if (oesTexId != -1) {
                        GLES20.glDeleteTextures(1, new int[] { oesTexId }, 0);
                        oesTexId = -1;
                    }
                    if (eglDisplay != EGL14.EGL_NO_DISPLAY) {
                        EGL14.eglMakeCurrent(
                                eglDisplay,
                                EGL14.EGL_NO_SURFACE,
                                EGL14.EGL_NO_SURFACE,
                                EGL14.EGL_NO_CONTEXT);
                        if (eglOffscreenSurface != EGL14.EGL_NO_SURFACE) {
                            EGL14.eglDestroySurface(eglDisplay, eglOffscreenSurface);
                            eglOffscreenSurface = EGL14.EGL_NO_SURFACE;
                        }
                        if (eglContext != EGL14.EGL_NO_CONTEXT) {
                            EGL14.eglDestroyContext(eglDisplay, eglContext);
                            eglContext = EGL14.EGL_NO_CONTEXT;
                        }
                        EGL14.eglTerminate(eglDisplay);
                        eglDisplay = EGL14.EGL_NO_DISPLAY;
                    }
                } finally {
                    latch.countDown();
                }
            });
            try {
                latch.await(3, TimeUnit.SECONDS);
            } catch (InterruptedException ignored) {
                Thread.currentThread().interrupt();
            }
        }
        if (glThread != null) {
            glThread.quitSafely();
            try {
                glThread.join(1000);
            } catch (InterruptedException ignored) {
                Thread.currentThread().interrupt();
            }
            glThread = null;
            glHandler = null;
        }
    }

    private void onCameraFrameAvailable(SurfaceTexture st) {
        try {
            if (!makeCurrent(eglOffscreenSurface)) return;
            st.updateTexImage();
            st.getTransformMatrix(stMatrix);
            long frameTsNs = st.getTimestamp();

            HybridZoomCoordinator.FrameZoomDecision decision = coordinator.onFrame(frameTsNs);
            if (decision.opticalAnchorChanged && listener != null) {
                listener.onOpticalAnchorChanged(decision.requestedOpticalAnchor);
            }
            if (listener != null) {
                listener.onZoomDecision(decision, frameTsNs);
            }

            // Compute adaptive anti-aliasing filter blend based on active downscale factor.
            // 1.0x on 4K->720p => factor=3.0 => full AA (blend=1.0).
            // 3.0x on 4K->720p => factor=1.0 => sharp native 1:1 (blend=0.0).
            float downscaleFactor = ((float) srcWidth * decision.uvScale) / (float) dstWidth;
            float filterBlend = HybridZoomCoordinator.clamp((downscaleFactor - 1.15f) / 1.15f, 0.0f, 1.0f);
            float sampleStepX = (decision.uvScale * 0.5f) / (float) dstWidth;
            float sampleStepY = (decision.uvScale * 0.5f) / (float) dstHeight;

            if (eglPreviewSurface != EGL14.EGL_NO_SURFACE && previewWidth > 0 && previewHeight > 0) {
                if (makeCurrent(eglPreviewSurface)) {
                    drawFrame(previewWidth, previewHeight, decision.uvScale, sampleStepX, sampleStepY, filterBlend);
                    EGL14.eglSwapBuffers(eglDisplay, eglPreviewSurface);
                }
            }

            if (recordingActive && eglEncoderSurface != EGL14.EGL_NO_SURFACE) {
                if (!firstEncodedFrameSeen) {
                    firstEncodedFrameSeen = true;
                    firstEncodedTsNs = frameTsNs;
                    lastEncodedPtsNs = -1L;
                }
                long ptsNs = frameTsNs - firstEncodedTsNs;
                if (ptsNs > lastEncodedPtsNs) {
                    if (makeCurrent(eglEncoderSurface)) {
                        drawFrame(dstWidth, dstHeight, decision.uvScale, sampleStepX, sampleStepY, filterBlend);
                        EGLExt.eglPresentationTimeANDROID(eglDisplay, eglEncoderSurface, ptsNs);
                        EGL14.eglSwapBuffers(eglDisplay, eglEncoderSurface);
                        lastEncodedPtsNs = ptsNs;
                        encodedFrameCount++;
                    }
                }

                if (autoStopOnComplete
                        && !completionNotified
                        && decision.phase == HybridZoomCoordinator.Phase.DONE) {
                    completionNotified = true;
                    if (listener != null) {
                        listener.onSweepCompleted();
                    }
                }
            }
        } catch (Exception e) {
            Log.e(TAG, "Error rendering frame", e);
            if (listener != null) {
                listener.onError(e);
            }
        }
    }

    private void drawFrame(
            int viewW,
            int viewH,
            float uvScale,
            float sampleStepX,
            float sampleStepY,
            float filterBlend) {
        GLES20.glViewport(0, 0, viewW, viewH);
        GLES20.glUseProgram(program);

        // Compute center-crop aspect ratio correction accounting for whether stMatrix swaps U/V.
        boolean rotated90 = Math.abs(stMatrix[1]) > 0.5f || Math.abs(stMatrix[4]) > 0.5f;
        float effSrcW = rotated90 ? (float) srcHeight : (float) srcWidth;
        float effSrcH = rotated90 ? (float) srcWidth : (float) srcHeight;
        float effSrcAspect = effSrcW / effSrcH;
        float viewAspect = (float) viewW / (float) viewH;
        float aspectCropX = 1.0f;
        float aspectCropY = 1.0f;
        if (effSrcAspect > viewAspect * 1.001f) {
            // Source is wider than destination viewport: crop horizontally.
            aspectCropX = viewAspect / effSrcAspect;
        } else if (viewAspect > effSrcAspect * 1.001f) {
            // Source is taller than destination viewport: crop vertically.
            aspectCropY = effSrcAspect / viewAspect;
        }

        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexId);

        GLES20.glUniformMatrix4fv(uTexMatrixLoc, 1, false, stMatrix, 0);
        GLES20.glUniform1f(uUvScaleLoc, uvScale);
        GLES20.glUniform2f(uAspectCropLoc, aspectCropX, aspectCropY);
        GLES20.glUniform2f(uSampleStepLoc, sampleStepX, sampleStepY);
        GLES20.glUniform1f(uFilterBlendLoc, filterBlend);

        GLES20.glEnableVertexAttribArray(aPositionLoc);
        GLES20.glVertexAttribPointer(aPositionLoc, 2, GLES20.GL_FLOAT, false, 0, posBuffer);

        GLES20.glEnableVertexAttribArray(aTexCoordLoc);
        GLES20.glVertexAttribPointer(aTexCoordLoc, 2, GLES20.GL_FLOAT, false, 0, texBuffer);

        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);

        GLES20.glDisableVertexAttribArray(aPositionLoc);
        GLES20.glDisableVertexAttribArray(aTexCoordLoc);
    }

    private void initEgl() {
        eglDisplay = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY);
        if (eglDisplay == EGL14.EGL_NO_DISPLAY) {
            throw new RuntimeException("Unable to get EGL14 display");
        }
        int[] version = new int[2];
        if (!EGL14.eglInitialize(eglDisplay, version, 0, version, 1)) {
            throw new RuntimeException("Unable to initialize EGL14");
        }

        int[] attribList = {
                EGL14.EGL_RED_SIZE, 8,
                EGL14.EGL_GREEN_SIZE, 8,
                EGL14.EGL_BLUE_SIZE, 8,
                EGL14.EGL_ALPHA_SIZE, 8,
                EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
                EGL_RECORDABLE_ANDROID, 1,
                EGL14.EGL_NONE
        };
        EGLConfig[] configs = new EGLConfig[1];
        int[] numConfigs = new int[1];
        if (!EGL14.eglChooseConfig(eglDisplay, attribList, 0, configs, 0, configs.length, numConfigs, 0)
                || numConfigs[0] <= 0) {
            throw new RuntimeException("Unable to find recordable EGLConfig");
        }
        eglConfig = configs[0];

        int[] contextAttribs = { EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE };
        eglContext = EGL14.eglCreateContext(eglDisplay, eglConfig, EGL14.EGL_NO_CONTEXT, contextAttribs, 0);
        if (eglContext == null || eglContext == EGL14.EGL_NO_CONTEXT) {
            throw new RuntimeException("Failed to create EGLContext");
        }

        int[] pbufferAttribs = { EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE };
        eglOffscreenSurface = EGL14.eglCreatePbufferSurface(eglDisplay, eglConfig, pbufferAttribs, 0);
        if (!makeCurrent(eglOffscreenSurface)) {
            throw new RuntimeException("Failed to make offscreen EGLSurface current");
        }
    }

    private void initGlResources() {
        int[] tex = new int[1];
        GLES20.glGenTextures(1, tex, 0);
        oesTexId = tex[0];
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexId);
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);

        int vs = compileShader(GLES20.GL_VERTEX_SHADER, VERTEX_SHADER);
        int fs = compileShader(GLES20.GL_FRAGMENT_SHADER, FRAGMENT_SHADER);
        program = GLES20.glCreateProgram();
        GLES20.glAttachShader(program, vs);
        GLES20.glAttachShader(program, fs);
        GLES20.glLinkProgram(program);
        int[] linkStatus = new int[1];
        GLES20.glGetProgramiv(program, GLES20.GL_LINK_STATUS, linkStatus, 0);
        if (linkStatus[0] != GLES20.GL_TRUE) {
            String log = GLES20.glGetProgramInfoLog(program);
            GLES20.glDeleteProgram(program);
            program = 0;
            throw new RuntimeException("GL program link failed: " + log);
        }
        GLES20.glDeleteShader(vs);
        GLES20.glDeleteShader(fs);

        uTexMatrixLoc = GLES20.glGetUniformLocation(program, "uTexMatrix");
        uUvScaleLoc = GLES20.glGetUniformLocation(program, "uUvScale");
        uAspectCropLoc = GLES20.glGetUniformLocation(program, "uAspectCrop");
        uSampleStepLoc = GLES20.glGetUniformLocation(program, "uSampleStep");
        uFilterBlendLoc = GLES20.glGetUniformLocation(program, "uFilterBlend");
        aPositionLoc = GLES20.glGetAttribLocation(program, "aPosition");
        aTexCoordLoc = GLES20.glGetAttribLocation(program, "aTexCoord");
    }

    private int compileShader(int type, String source) {
        int shader = GLES20.glCreateShader(type);
        GLES20.glShaderSource(shader, source);
        GLES20.glCompileShader(shader);
        int[] compiled = new int[1];
        GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, compiled, 0);
        if (compiled[0] == 0) {
            String log = GLES20.glGetShaderInfoLog(shader);
            GLES20.glDeleteShader(shader);
            throw new RuntimeException("GL shader compile failed: " + log);
        }
        return shader;
    }

    private boolean makeCurrent(EGLSurface surface) {
        if (eglDisplay == EGL14.EGL_NO_DISPLAY || surface == EGL14.EGL_NO_SURFACE) return false;
        return EGL14.eglMakeCurrent(eglDisplay, surface, surface, eglContext);
    }

    private void destroyPreviewSurface() {
        if (eglDisplay != EGL14.EGL_NO_DISPLAY && eglPreviewSurface != EGL14.EGL_NO_SURFACE) {
            EGL14.eglDestroySurface(eglDisplay, eglPreviewSurface);
            eglPreviewSurface = EGL14.EGL_NO_SURFACE;
        }
    }

    private void destroyEncoderSurface() {
        if (eglDisplay != EGL14.EGL_NO_DISPLAY && eglEncoderSurface != EGL14.EGL_NO_SURFACE) {
            EGL14.eglDestroySurface(eglDisplay, eglEncoderSurface);
            eglEncoderSurface = EGL14.EGL_NO_SURFACE;
        }
    }
}
