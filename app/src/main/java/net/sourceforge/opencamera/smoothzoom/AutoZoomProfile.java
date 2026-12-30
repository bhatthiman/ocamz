package net.sourceforge.opencamera.smoothzoom;

/**
 * Immutable configuration for Tier 2 smooth auto-zoom video recording.
 *
 * <p>Default profile: start at widest optical lens, smoothly zoom to the telephoto optical anchor
 * in 5.0 s, hold for 0.5 s, and reverse back to widest in 5.0 s at 1280x720 (720p) 30 fps.
 */
public final class AutoZoomProfile {

    public enum Mode {
        /** Disabled: use Open Camera's standard recording path. */
        OFF,
        /**
         * Hybrid 4K-&gt;720p: discrete optical anchors on logical multi-camera + continuous GLSL
         * sub-pixel sensor crop with timestamp-matched latency compensation.
         */
        HYBRID_4K_CROP,
        /**
         * Single-lens pure crop: locks optical zoom to one lens (typically 1.0x wide or widest)
         * and performs pure 4K-&gt;720p GLSL crop to avoid physical lens-switch pops entirely.
         */
        SINGLE_LENS_CROP,
        /** Tier 1 fallback: standard MediaRecorder with Camera2 CONTROL_ZOOM_RATIO ramp. */
        STANDARD_CAMERA2_FALLBACK
    }

    public static final int DEFAULT_OUTPUT_WIDTH = 1280;
    public static final int DEFAULT_OUTPUT_HEIGHT = 720;
    public static final int DEFAULT_FPS = 30;
    public static final int DEFAULT_VIDEO_BITRATE = 14_000_000; // 14 Mbps H.264/HEVC for crisp zoom motion
    public static final int DEFAULT_AUDIO_SAMPLE_RATE = 48_000;
    public static final int DEFAULT_AUDIO_BITRATE = 160_000;
    public static final long DEFAULT_PREROLL_MS = 200L;
    public static final long DEFAULT_ZOOM_IN_MS = 5_000L;
    public static final long DEFAULT_HOLD_MS = 500L;
    public static final long DEFAULT_ZOOM_OUT_MS = 5_000L;

    public final Mode mode;
    public final float minZoomOverride; // <= 0 means auto-detect widest lens
    public final float maxZoomOverride; // <= 0 means auto-detect telephoto lens
    public final long prerollMs;
    public final long zoomInMs;
    public final long holdMs;
    public final long zoomOutMs;
    public final int outputWidth;
    public final int outputHeight;
    public final int fps;
    public final int videoBitrate;
    public final boolean useHevc;
    public final boolean recordAudio;
    public final int audioSampleRate;
    public final int audioBitrate;
    public final boolean audioStereo;
    public final boolean autoStopOnComplete;
    public final boolean disableEis;
    public final boolean lockAeDuringSweep;

    private AutoZoomProfile(Builder b) {
        this.mode = b.mode;
        this.minZoomOverride = b.minZoomOverride;
        this.maxZoomOverride = b.maxZoomOverride;
        this.prerollMs = Math.max(0L, b.prerollMs);
        this.zoomInMs = Math.max(100L, b.zoomInMs);
        this.holdMs = Math.max(0L, b.holdMs);
        this.zoomOutMs = Math.max(100L, b.zoomOutMs);
        this.outputWidth = b.outputWidth;
        this.outputHeight = b.outputHeight;
        this.fps = Math.max(15, b.fps);
        this.videoBitrate = Math.max(2_000_000, b.videoBitrate);
        this.useHevc = b.useHevc;
        this.recordAudio = b.recordAudio;
        this.audioSampleRate = b.audioSampleRate;
        this.audioBitrate = b.audioBitrate;
        this.audioStereo = b.audioStereo;
        this.autoStopOnComplete = b.autoStopOnComplete;
        this.disableEis = b.disableEis;
        this.lockAeDuringSweep = b.lockAeDuringSweep;
    }

    public static AutoZoomProfile defaultProfile() {
        return new Builder().build();
    }

    public Builder toBuilder() {
        return new Builder(this);
    }

    public long totalSweepDurationMs() {
        return zoomInMs + holdMs + zoomOutMs;
    }

    public static final class Builder {
        private Mode mode = Mode.HYBRID_4K_CROP;
        private float minZoomOverride = -1f;
        private float maxZoomOverride = -1f;
        private long prerollMs = DEFAULT_PREROLL_MS;
        private long zoomInMs = DEFAULT_ZOOM_IN_MS;
        private long holdMs = DEFAULT_HOLD_MS;
        private long zoomOutMs = DEFAULT_ZOOM_OUT_MS;
        private int outputWidth = DEFAULT_OUTPUT_WIDTH;
        private int outputHeight = DEFAULT_OUTPUT_HEIGHT;
        private int fps = DEFAULT_FPS;
        private int videoBitrate = DEFAULT_VIDEO_BITRATE;
        private boolean useHevc = false;
        private boolean recordAudio = true;
        private int audioSampleRate = DEFAULT_AUDIO_SAMPLE_RATE;
        private int audioBitrate = DEFAULT_AUDIO_BITRATE;
        private boolean audioStereo = true;
        private boolean autoStopOnComplete = true;
        private boolean disableEis = true;
        private boolean lockAeDuringSweep = false;

        public Builder() {}

        public Builder(AutoZoomProfile src) {
            this.mode = src.mode;
            this.minZoomOverride = src.minZoomOverride;
            this.maxZoomOverride = src.maxZoomOverride;
            this.prerollMs = src.prerollMs;
            this.zoomInMs = src.zoomInMs;
            this.holdMs = src.holdMs;
            this.zoomOutMs = src.zoomOutMs;
            this.outputWidth = src.outputWidth;
            this.outputHeight = src.outputHeight;
            this.fps = src.fps;
            this.videoBitrate = src.videoBitrate;
            this.useHevc = src.useHevc;
            this.recordAudio = src.recordAudio;
            this.audioSampleRate = src.audioSampleRate;
            this.audioBitrate = src.audioBitrate;
            this.audioStereo = src.audioStereo;
            this.autoStopOnComplete = src.autoStopOnComplete;
            this.disableEis = src.disableEis;
            this.lockAeDuringSweep = src.lockAeDuringSweep;
        }

        public Builder setMode(Mode mode) {
            this.mode = mode != null ? mode : Mode.OFF;
            return this;
        }

        public Builder setMinZoomOverride(float minZoomOverride) {
            this.minZoomOverride = minZoomOverride;
            return this;
        }

        public Builder setMaxZoomOverride(float maxZoomOverride) {
            this.maxZoomOverride = maxZoomOverride;
            return this;
        }

        public Builder setPrerollMs(long prerollMs) {
            this.prerollMs = prerollMs;
            return this;
        }

        public Builder setZoomInMs(long zoomInMs) {
            this.zoomInMs = zoomInMs;
            return this;
        }

        public Builder setHoldMs(long holdMs) {
            this.holdMs = holdMs;
            return this;
        }

        public Builder setZoomOutMs(long zoomOutMs) {
            this.zoomOutMs = zoomOutMs;
            return this;
        }

        public Builder setOutputSize(int width, int height) {
            this.outputWidth = width;
            this.outputHeight = height;
            return this;
        }

        public Builder setFps(int fps) {
            this.fps = fps;
            return this;
        }

        public Builder setVideoBitrate(int videoBitrate) {
            this.videoBitrate = videoBitrate;
            return this;
        }

        public Builder setUseHevc(boolean useHevc) {
            this.useHevc = useHevc;
            return this;
        }

        public Builder setRecordAudio(boolean recordAudio) {
            this.recordAudio = recordAudio;
            return this;
        }

        public Builder setAudioSampleRate(int audioSampleRate) {
            this.audioSampleRate = audioSampleRate;
            return this;
        }

        public Builder setAudioBitrate(int audioBitrate) {
            this.audioBitrate = audioBitrate;
            return this;
        }

        public Builder setAudioStereo(boolean audioStereo) {
            this.audioStereo = audioStereo;
            return this;
        }

        public Builder setAutoStopOnComplete(boolean autoStopOnComplete) {
            this.autoStopOnComplete = autoStopOnComplete;
            return this;
        }

        public Builder setDisableEis(boolean disableEis) {
            this.disableEis = disableEis;
            return this;
        }

        public Builder setLockAeDuringSweep(boolean lockAeDuringSweep) {
            this.lockAeDuringSweep = lockAeDuringSweep;
            return this;
        }

        public AutoZoomProfile build() {
            return new AutoZoomProfile(this);
        }
    }
}
