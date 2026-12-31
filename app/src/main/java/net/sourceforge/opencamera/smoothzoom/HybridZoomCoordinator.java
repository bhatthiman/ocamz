package net.sourceforge.opencamera.smoothzoom;

import java.util.Arrays;

/**
 * Pure Java frame-synced coordinator for Tier 2 hybrid optical + GPU sensor-crop zooming.
 *
 * <p>Has zero Android framework dependencies so the zoom curve math, optical anchor selection,
 * hysteresis, and timestamp-matched latency compensation can be exhaustively unit-tested on JVM.
 *
 * <p>Key invariant on every rendered frame with sensor timestamp {@code frameTsNs}:
 * <pre>
 *   zGpu(frame) = zTarget(frameTsNs) / zActual(frameTsNs)
 *   effectiveZoom = zActual * zGpu == zTarget(frameTsNs)
 * </pre>
 * where {@code zActual} is read back from {@code CaptureResult.CONTROL_ZOOM_RATIO} matching
 * {@code CaptureResult.SENSOR_TIMESTAMP}. This prevents double-zoom snaps and pipeline-lag jitter.
 */
public final class HybridZoomCoordinator {

    public enum Phase {
        IDLE,
        PREROLL,
        ZOOM_IN,
        HOLD,
        ZOOM_OUT,
        DONE
    }

    /** Snapshot emitted for every GL frame render pass. */
    public static final class FrameZoomDecision {
        public final Phase phase;
        /** Desired effective total zoom ratio along the smooth curve. */
        public final float targetZoom;
        /** Optical anchor that should be requested on the Camera2 repeating request. */
        public final float requestedOpticalAnchor;
        /** True if requestedOpticalAnchor changed since the previous decision. */
        public final boolean opticalAnchorChanged;
        /** Actual optical zoom ratio reported by Camera2 for this frame's timestamp. */
        public final float actualFrameZoom;
        /** Floating-point crop zoom factor to apply in the GLSL shader (always &gt;= 1.0f ideal). */
        public final float gpuCropZoom;
        /** UV window fraction (= 1 / gpuCropZoom) centered at (0.5, 0.5). */
        public final float uvScale;
        /** Active physical camera ID from CaptureResult, or null if unavailable. */
        public final String activePhysicalId;
        /** True if this frame matched an exact CaptureResult timestamp in the ring buffer. */
        public final boolean exactMetadataMatch;
        /** Normalized progress [0, 1] inside the current phase. */
        public final float phaseProgress;

        FrameZoomDecision(
                Phase phase,
                float targetZoom,
                float requestedOpticalAnchor,
                boolean opticalAnchorChanged,
                float actualFrameZoom,
                float gpuCropZoom,
                float uvScale,
                String activePhysicalId,
                boolean exactMetadataMatch,
                float phaseProgress) {
            this.phase = phase;
            this.targetZoom = targetZoom;
            this.requestedOpticalAnchor = requestedOpticalAnchor;
            this.opticalAnchorChanged = opticalAnchorChanged;
            this.actualFrameZoom = actualFrameZoom;
            this.gpuCropZoom = gpuCropZoom;
            this.uvScale = uvScale;
            this.activePhysicalId = activePhysicalId;
            this.exactMetadataMatch = exactMetadataMatch;
            this.phaseProgress = phaseProgress;
        }
    }

    /** One optical anchor discovered from Camera2 physical lenses. */
    public static final class OpticalAnchor implements Comparable<OpticalAnchor> {
        public final float zoomRatio;
        public final String label; // e.g., "UW", "W", "T", "ST"
        public final String physicalId;

        public OpticalAnchor(float zoomRatio, String label, String physicalId) {
            this.zoomRatio = zoomRatio;
            this.label = label;
            this.physicalId = physicalId;
        }

        @Override
        public int compareTo(OpticalAnchor other) {
            return Float.compare(this.zoomRatio, other.zoomRatio);
        }

        @Override
        public String toString() {
            return label + "(" + zoomRatio + "x, id=" + physicalId + ")";
        }
    }

    private static final int METADATA_RING_CAPACITY = 64;
    /**
     * Pre-switch downward to the wider lens when targetZoom drops to anchor * 1.08f during
     * ZOOM_OUT. This gives the Camera2 HAL 2-3 frames of head start while targetZoom is still
     * safely inside the narrower lens's FOV (gpuCrop >= 1.0f -> zero freeze, zero black border).
     */
    private static final float DOWN_PRESWITCH_FACTOR = 1.08f;
    /** Cap per-frame virtual clock step so HAL frame drops during lens swaps never lunge zoom. */
    private static final long MAX_FRAME_DT_NS = 50_000_000L; // 50 ms
    /** During HOLD tail, pre-switch from a telephoto anchor if the wider lens covers zMax cleanly. */
    private static final long HOLD_PRESWITCH_MS = 180L;
    /** Small epsilon when checking anchor equality. */
    private static final float ANCHOR_EPSILON = 0.005f;
    /**
     * When a frame timestamp misses an exact CaptureResult match (rare OEM quirk), clamp per-frame
     * gpuCropZoom multiplicative jump to avoid abrupt visual pops.
     */
    private static final float FALLBACK_MAX_GPU_RATIO_STEP = 1.12f;

    private final AutoZoomProfile profile;
    private final float hardwareMinZoom;
    private final float hardwareMaxZoom;
    private final float[] anchors;
    private final String[] anchorLabels;
    private final float zMin;
    private final float zMax;

    private final long[] metaTimestampsNs = new long[METADATA_RING_CAPACITY];
    private final float[] metaZoomRatios = new float[METADATA_RING_CAPACITY];
    private final String[] metaPhysicalIds = new String[METADATA_RING_CAPACITY];
    private final float[] metaExposureProduct = new float[METADATA_RING_CAPACITY];
    private int metaWriteIndex = 0;
    private int metaCount = 0;
    private float latestActualZoom;
    private String latestPhysicalId;

    private Phase phase = Phase.IDLE;
    private long phaseElapsedNs = 0L;
    private long lastFrameTimestampNs = 0L;
    private boolean hasLastFrameTimestamp = false;
    private float currentOpticalAnchor;
    private float lastGpuCropZoom = 1.0f;
    private boolean hasLastGpuCropZoom = false;

    public HybridZoomCoordinator(
            AutoZoomProfile profile,
            float hardwareMinZoom,
            float hardwareMaxZoom,
            OpticalAnchor[] discoveredAnchors) {
        this.profile = profile;
        this.hardwareMinZoom = Math.max(0.1f, hardwareMinZoom);
        this.hardwareMaxZoom = Math.max(this.hardwareMinZoom, hardwareMaxZoom);

        OpticalAnchor[] sorted;
        if (discoveredAnchors == null || discoveredAnchors.length == 0) {
            sorted = new OpticalAnchor[] { new OpticalAnchor(1.0f, "W", null) };
        } else {
            sorted = discoveredAnchors.clone();
            Arrays.sort(sorted);
        }

        // Clamp anchors into hardware range and de-duplicate close entries.
        float[] tmpZ = new float[sorted.length];
        String[] tmpL = new String[sorted.length];
        int count = 0;
        for (OpticalAnchor a : sorted) {
            float clamped = clamp(a.zoomRatio, this.hardwareMinZoom, this.hardwareMaxZoom);
            if (count == 0 || Math.abs(clamped - tmpZ[count - 1]) > 0.05f) {
                tmpZ[count] = clamped;
                tmpL[count] = a.label != null ? a.label : formatLensLabel(clamped);
                count++;
            }
        }
        this.anchors = Arrays.copyOf(tmpZ, count);
        this.anchorLabels = Arrays.copyOf(tmpL, count);

        float widestAnchor = this.anchors[0];
        float teleAnchor = this.anchors[count - 1];

        if (profile.mode == AutoZoomProfile.Mode.SINGLE_LENS_CROP) {
            // Prefer main wide (closest to 1.0x) unless user overrides min zoom.
            float singleBase = profile.minZoomOverride > 0f
                    ? clamp(profile.minZoomOverride, this.hardwareMinZoom, this.hardwareMaxZoom)
                    : findClosestAnchor(1.0f);
            this.zMin = singleBase;
            float defaultSingleMax = Math.min(this.hardwareMaxZoom, singleBase * 3.0f);
            this.zMax = profile.maxZoomOverride > 0f
                    ? clamp(profile.maxZoomOverride, this.zMin, this.hardwareMaxZoom)
                    : defaultSingleMax;
        } else {
            this.zMin = profile.minZoomOverride > 0f
                    ? clamp(profile.minZoomOverride, this.hardwareMinZoom, this.hardwareMaxZoom)
                    : Math.min(this.hardwareMinZoom, widestAnchor);
            float autoTele = teleAnchor > this.zMin + 0.05f
                    ? teleAnchor
                    : Math.min(this.hardwareMaxZoom, this.zMin * 3.0f);
            this.zMax = profile.maxZoomOverride > 0f
                    ? clamp(profile.maxZoomOverride, this.zMin, this.hardwareMaxZoom)
                    : clamp(autoTele, this.zMin, this.hardwareMaxZoom);
        }

        this.currentOpticalAnchor = selectAnchorForTarget(this.zMin, this.zMin, true);
        this.latestActualZoom = this.currentOpticalAnchor;
    }

    /** Quintic smootherstep: zero 1st and 2nd derivatives at endpoints p=0 and p=1. */
    public static float smootherStep(float p) {
        float c = clamp(p, 0.0f, 1.0f);
        return c * c * c * (c * (c * 6.0f - 15.0f) + 10.0f);
    }

    /** Logarithmic zoom interpolation for perceptually uniform speed across focal lengths. */
    public static float logInterpolate(float zStart, float zEnd, float easedProgress) {
        if (zStart <= 0f || zEnd <= 0f) {
            return Math.max(0.1f, zEnd);
        }
        double ratio = (double) zEnd / (double) zStart;
        return (float) ((double) zStart * Math.pow(ratio, clamp(easedProgress, 0.0f, 1.0f)));
    }

    public static float clamp(float value, float min, float max) {
        if (value < min) return min;
        if (value > max) return max;
        return value;
    }

    public static String formatLensLabel(float ratio) {
        if (ratio < 0.85f) return "UW";
        if (ratio <= 1.35f) return "W";
        if (ratio <= 3.5f) return "T";
        return "ST";
    }

    public synchronized float getMinZoom() {
        return zMin;
    }

    public synchronized float getMaxZoom() {
        return zMax;
    }

    public synchronized float getCurrentOpticalAnchor() {
        return currentOpticalAnchor;
    }

    public synchronized Phase getPhase() {
        return phase;
    }

    public synchronized float[] getOpticalAnchors() {
        return anchors.clone();
    }

    public synchronized String getLensLabelForRatio(float zoomRatio) {
        int best = 0;
        float bestDist = Math.abs(zoomRatio - anchors[0]);
        for (int i = 1; i < anchors.length; i++) {
            float d = Math.abs(zoomRatio - anchors[i]);
            if (d < bestDist) {
                bestDist = d;
                best = i;
            }
        }
        return anchorLabels[best];
    }

    /** Arms the sweep at zMin and enters PREROLL (or ZOOM_IN if prerollMs == 0). */
    public synchronized void start(long nowNs) {
        this.phaseElapsedNs = 0L;
        this.lastFrameTimestampNs = nowNs;
        this.hasLastFrameTimestamp = false;
        this.hasLastGpuCropZoom = false;
        this.lastGpuCropZoom = 1.0f;
        this.currentOpticalAnchor = selectInitialAnchor();
        if (profile.prerollMs > 0L) {
            this.phase = Phase.PREROLL;
        } else {
            this.phase = Phase.ZOOM_IN;
        }
    }

    /** Cancels any active sweep and resets back to IDLE at zMin. */
    public synchronized void cancel() {
        this.phase = Phase.IDLE;
        this.phaseElapsedNs = 0L;
        this.hasLastFrameTimestamp = false;
        this.hasLastGpuCropZoom = false;
        this.lastGpuCropZoom = 1.0f;
        this.currentOpticalAnchor = selectInitialAnchor();
    }

    /** Clears buffered CaptureResult metadata (call when Camera2 session restarts). */
    public synchronized void clearMetadataBuffer() {
        metaWriteIndex = 0;
        metaCount = 0;
        latestActualZoom = currentOpticalAnchor;
        latestPhysicalId = null;
    }

    /**
     * Records a completed Camera2 capture result into the fixed-size ring buffer.
     *
     * @param sensorTimestampNs {@code CaptureResult.SENSOR_TIMESTAMP}
     * @param actualZoomRatio   {@code CaptureResult.CONTROL_ZOOM_RATIO} (or fallback optical ratio)
     * @param activePhysicalId  {@code CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID}
     * @param exposureProductNs {@code exposureTimeNs * isoSensitivity} for diagnostics/optional matching
     */
    public synchronized void recordCaptureResult(
            long sensorTimestampNs,
            float actualZoomRatio,
            String activePhysicalId,
            float exposureProductNs) {
        if (actualZoomRatio <= 0f || Float.isNaN(actualZoomRatio) || Float.isInfinite(actualZoomRatio)) {
            return;
        }
        metaTimestampsNs[metaWriteIndex] = sensorTimestampNs;
        metaZoomRatios[metaWriteIndex] = actualZoomRatio;
        metaPhysicalIds[metaWriteIndex] = activePhysicalId;
        metaExposureProduct[metaWriteIndex] = exposureProductNs;
        metaWriteIndex = (metaWriteIndex + 1) % METADATA_RING_CAPACITY;
        if (metaCount < METADATA_RING_CAPACITY) {
            metaCount++;
        }
        latestActualZoom = actualZoomRatio;
        latestPhysicalId = activePhysicalId;
    }

    /**
     * Advances the state machine for the frame arriving with {@code frameTimestampNs} and computes
     * the exact optical anchor request plus latency-compensated GLSL crop factor.
     */
    public synchronized FrameZoomDecision onFrame(long frameTimestampNs) {
        if (!hasLastFrameTimestamp) {
            lastFrameTimestampNs = frameTimestampNs;
            hasLastFrameTimestamp = true;
        } else if (phase != Phase.IDLE && phase != Phase.DONE) {
            long rawDt = frameTimestampNs - lastFrameTimestampNs;
            lastFrameTimestampNs = frameTimestampNs;
            if (rawDt > 0L) {
                phaseElapsedNs += Math.min(rawDt, MAX_FRAME_DT_NS);
            }
        } else {
            lastFrameTimestampNs = frameTimestampNs;
        }

        long elapsedMs = phaseElapsedNs / 1_000_000L;
        float targetZoom = zMin;
        float progress = 0f;
        boolean zoomingUp = true;

        switch (phase) {
            case IDLE:
                targetZoom = zMin;
                progress = 0f;
                zoomingUp = true;
                break;

            case PREROLL: {
                if (elapsedMs >= profile.prerollMs) {
                    phase = Phase.ZOOM_IN;
                    phaseElapsedNs = 0L;
                    progress = 0f;
                } else {
                    progress = profile.prerollMs > 0L
                            ? clamp((float) elapsedMs / (float) profile.prerollMs, 0f, 1f)
                            : 1f;
                }
                targetZoom = zMin;
                zoomingUp = true;
                break;
            }

            case ZOOM_IN: {
                if (elapsedMs >= profile.zoomInMs) {
                    targetZoom = zMax;
                    progress = 1f;
                    phaseElapsedNs = 0L;
                    phase = profile.holdMs > 0L ? Phase.HOLD : Phase.ZOOM_OUT;
                } else {
                    progress = clamp((float) elapsedMs / (float) profile.zoomInMs, 0f, 1f);
                    targetZoom = logInterpolate(zMin, zMax, smootherStep(progress));
                }
                zoomingUp = true;
                break;
            }

            case HOLD: {
                targetZoom = zMax;
                long remainingHoldMs = profile.holdMs - elapsedMs;
                // Pre-switch downward near the end of HOLD so reversal starts smoothly without
                // freezing/dropping frames at the optical anchor turnaround boundary.
                boolean preSwitchDown = remainingHoldMs <= HOLD_PRESWITCH_MS;
                zoomingUp = !preSwitchDown;
                if (elapsedMs >= profile.holdMs) {
                    phase = Phase.ZOOM_OUT;
                    phaseElapsedNs = 0L;
                    progress = 0f;
                } else {
                    progress = profile.holdMs > 0L
                            ? clamp((float) elapsedMs / (float) profile.holdMs, 0f, 1f)
                            : 1f;
                }
                break;
            }

            case ZOOM_OUT: {
                if (elapsedMs >= profile.zoomOutMs) {
                    targetZoom = zMin;
                    progress = 1f;
                    phase = Phase.DONE;
                    phaseElapsedNs = 0L;
                } else {
                    progress = clamp((float) elapsedMs / (float) profile.zoomOutMs, 0f, 1f);
                    targetZoom = logInterpolate(zMin, zMax, smootherStep(1.0f - progress));
                }
                zoomingUp = false;
                break;
            }

            case DONE:
                targetZoom = zMin;
                progress = 1f;
                zoomingUp = false;
                break;
        }

        // Determine desired discrete optical anchor.
        float desiredAnchor;
        if (profile.mode == AutoZoomProfile.Mode.SINGLE_LENS_CROP) {
            desiredAnchor = zMin;
        } else {
            desiredAnchor = selectAnchorForTarget(targetZoom, currentOpticalAnchor, zoomingUp);
        }
        boolean anchorChanged = Math.abs(desiredAnchor - currentOpticalAnchor) > ANCHOR_EPSILON;
        currentOpticalAnchor = desiredAnchor;

        // Timestamp-match CaptureResult metadata for this exact SurfaceTexture frame.
        int matchIdx = findExactMetadataIndex(frameTimestampNs);
        boolean exactMatch = matchIdx >= 0;
        float actualZoom = exactMatch ? metaZoomRatios[matchIdx] : latestActualZoom;
        String physId = exactMatch ? metaPhysicalIds[matchIdx] : latestPhysicalId;
        if (actualZoom <= 0f) {
            actualZoom = currentOpticalAnchor;
        }

        // Latency compensation: effectiveZoom = actualZoom * gpuCropZoom == targetZoom.
        float rawGpuCrop = targetZoom / actualZoom;
        // Clamp below 1.0f (never upscale beyond frame bounds / introduce black borders).
        float gpuCrop = Math.max(1.0f, rawGpuCrop);

        if (!exactMatch && hasLastGpuCropZoom) {
            // Smooth out rare unmatched frame timestamp spikes.
            float minStep = Math.max(1.0f, lastGpuCropZoom / FALLBACK_MAX_GPU_RATIO_STEP);
            float maxStep = lastGpuCropZoom * FALLBACK_MAX_GPU_RATIO_STEP;
            gpuCrop = clamp(gpuCrop, minStep, maxStep);
        }

        lastGpuCropZoom = gpuCrop;
        hasLastGpuCropZoom = true;

        float uvScale = 1.0f / gpuCrop;
        return new FrameZoomDecision(
                phase,
                targetZoom,
                currentOpticalAnchor,
                anchorChanged,
                actualZoom,
                gpuCrop,
                uvScale,
                physId,
                exactMatch,
                progress);
    }

    /** Returns the recorded exposure product for an exact timestamp, or -1 if missing. */
    public synchronized float getExposureProductForTimestamp(long sensorTimestampNs) {
        int idx = findExactMetadataIndex(sensorTimestampNs);
        return idx >= 0 ? metaExposureProduct[idx] : -1f;
    }

    private float selectInitialAnchor() {
        if (profile.mode == AutoZoomProfile.Mode.SINGLE_LENS_CROP) {
            return zMin;
        }
        return selectAnchorForTarget(zMin, anchors[0], true);
    }

    private float findClosestAnchor(float desired) {
        float best = anchors[0];
        float bestDist = Math.abs(desired - best);
        for (int i = 1; i < anchors.length; i++) {
            float d = Math.abs(desired - anchors[i]);
            if (d < bestDist) {
                bestDist = d;
                best = anchors[i];
            }
        }
        return best;
    }

    /**
     * Picks the highest optical anchor &lt;= targetZoom (with hysteresis when zooming back out
     * so physical lens switches never oscillate).
     */
    private float selectAnchorForTarget(float targetZoom, float previousAnchor, boolean zoomingUp) {
        if (anchors.length == 1) {
            return anchors[0];
        }
        if (zoomingUp) {
            float selected = anchors[0];
            for (float a : anchors) {
                if (targetZoom + ANCHOR_EPSILON >= a) {
                    selected = a;
                } else {
                    break;
                }
            }
            return selected;
        }
        // Zooming down: pre-switch to the wider anchor slightly before targetZoom hits the
        // current anchor (gives HAL 2-3 frames of head start so gpuCrop stays >= 1.0f with no
        // freeze at lens handoff or reversal). Keep 4K->720p crop <= ~3.15x for clarity.
        int curIdx = 0;
        for (int i = 0; i < anchors.length; i++) {
            if (Math.abs(anchors[i] - previousAnchor) <= ANCHOR_EPSILON) {
                curIdx = i;
                break;
            }
            if (anchors[i] <= previousAnchor) {
                curIdx = i;
            }
        }
        if (curIdx > 0) {
            float curAnchor = anchors[curIdx];
            float widerAnchor = anchors[curIdx - 1];
            boolean canPreSwitch = (targetZoom <= curAnchor * DOWN_PRESWITCH_FACTOR)
                    && (targetZoom / widerAnchor <= 3.15f);
            boolean mustSwitch = targetZoom < curAnchor - ANCHOR_EPSILON;
            if (canPreSwitch || mustSwitch) {
                return widerAnchor;
            }
        }
        return anchors[curIdx];
    }

    private int findExactMetadataIndex(long sensorTimestampNs) {
        for (int i = 0; i < metaCount; i++) {
            int idx = (metaWriteIndex - 1 - i + METADATA_RING_CAPACITY) % METADATA_RING_CAPACITY;
            if (metaTimestampsNs[idx] == sensorTimestampNs) {
                return idx;
            }
        }
        return -1;
    }
}
