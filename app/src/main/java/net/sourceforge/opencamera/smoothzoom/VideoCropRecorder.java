package net.sourceforge.opencamera.smoothzoom;

import android.annotation.SuppressLint;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaFormat;
import android.media.MediaMuxer;
import android.media.MediaRecorder;
import android.os.Build;
import android.os.ParcelFileDescriptor;
import android.util.Log;
import android.view.Surface;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Hardware-accelerated video + AAC audio recorder feeding a single synchronized {@link MediaMuxer}
 * backed by a Scoped-Storage/SAF {@link ParcelFileDescriptor}.
 *
 * <p>Video frames are pushed directly into {@link #getVideoInputSurface()} by
 * {@link EglCropPipeline} using {@code EGLExt.eglPresentationTimeANDROID}. Audio samples are
 * captured on a separate thread and normalized to the same relative 0-based timeline.
 */
public final class VideoCropRecorder {
    private static final String TAG = "VideoCropRecorder";
    private static final int DRAIN_TIMEOUT_US = 10_000;

    private final AutoZoomProfile profile;
    private final ParcelFileDescriptor outputPfd;
    private final int orientationHintDegrees;

    private MediaCodec videoEncoder;
    private MediaCodec audioEncoder;
    private AudioRecord audioRecord;
    private Surface videoInputSurface;
    private MediaMuxer muxer;

    private final Object muxerLock = new Object();
    private int videoTrackIndex = -1;
    private int audioTrackIndex = -1;
    private boolean muxerStarted = false;
    private boolean expectsAudio = false;
    private int videoSamplesWritten = 0;
    private int audioSamplesWritten = 0;

    private Thread videoDrainThread;
    private Thread audioCaptureThread;
    private Thread audioDrainThread;
    private final AtomicBoolean recording = new AtomicBoolean(false);
    private volatile boolean stopRequested = false;

    public VideoCropRecorder(
            AutoZoomProfile profile,
            ParcelFileDescriptor outputPfd,
            int orientationHintDegrees) {
        this.profile = profile;
        this.outputPfd = outputPfd;
        this.orientationHintDegrees = orientationHintDegrees;
    }

    /**
     * Configures encoders and muxer and returns the video encoder input {@link Surface}.
     * Caller must check {@code Build.VERSION.SDK_INT >= Build.VERSION_CODES.O} for FileDescriptor
     * muxing (Open Camera's Tier 1 fallback handles older Android versions).
     */
    @SuppressLint("MissingPermission")
    public Surface prepareAndStart() throws IOException {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) {
            throw new UnsupportedOperationException("ParcelFileDescriptor MediaMuxer requires API 26+");
        }

        // 1. Video encoder (default 1280x720, H.264 or HEVC, COLOR_FormatSurface)
        String videoMime = profile.useHevc ? MediaFormat.MIMETYPE_VIDEO_HEVC : MediaFormat.MIMETYPE_VIDEO_AVC;
        MediaFormat videoFormat = MediaFormat.createVideoFormat(
                videoMime, profile.outputWidth, profile.outputHeight);
        videoFormat.setInteger(
                MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface);
        videoFormat.setInteger(MediaFormat.KEY_BIT_RATE, profile.videoBitrate);
        videoFormat.setInteger(MediaFormat.KEY_FRAME_RATE, profile.fps);
        videoFormat.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1);

        videoEncoder = MediaCodec.createEncoderByType(videoMime);
        videoEncoder.configure(videoFormat, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
        videoInputSurface = videoEncoder.createInputSurface();
        videoEncoder.start();

        // 2. Optional AAC audio encoder + AudioRecord (with stereo -> mono fallback)
        expectsAudio = profile.recordAudio;
        int actualAudioStereoChannels = profile.audioStereo ? 2 : 1;
        if (expectsAudio) {
            int channelConfig = profile.audioStereo
                    ? AudioFormat.CHANNEL_IN_STEREO
                    : AudioFormat.CHANNEL_IN_MONO;
            int minBuf = AudioRecord.getMinBufferSize(
                    profile.audioSampleRate, channelConfig, AudioFormat.ENCODING_PCM_16BIT);
            if (minBuf <= 0 && profile.audioStereo) {
                Log.w(TAG, "Stereo AudioRecord unsupported; falling back to mono");
                channelConfig = AudioFormat.CHANNEL_IN_MONO;
                actualAudioStereoChannels = 1;
                minBuf = AudioRecord.getMinBufferSize(
                        profile.audioSampleRate, channelConfig, AudioFormat.ENCODING_PCM_16BIT);
            }
            if (minBuf <= 0) {
                throw new IOException("AudioRecord.getMinBufferSize failed: " + minBuf);
            }
            int bufferSize = Math.max(minBuf * 2, 4096);

            audioRecord = new AudioRecord(
                    MediaRecorder.AudioSource.CAMCORDER,
                    profile.audioSampleRate,
                    channelConfig,
                    AudioFormat.ENCODING_PCM_16BIT,
                    bufferSize);
            if (audioRecord.getState() != AudioRecord.STATE_INITIALIZED && actualAudioStereoChannels == 2) {
                Log.w(TAG, "Stereo AudioRecord failed to init; retrying mono");
                try { audioRecord.release(); } catch (Exception ignored) {}
                channelConfig = AudioFormat.CHANNEL_IN_MONO;
                actualAudioStereoChannels = 1;
                minBuf = AudioRecord.getMinBufferSize(
                        profile.audioSampleRate, channelConfig, AudioFormat.ENCODING_PCM_16BIT);
                bufferSize = Math.max(minBuf * 2, 4096);
                audioRecord = new AudioRecord(
                        MediaRecorder.AudioSource.CAMCORDER,
                        profile.audioSampleRate,
                        channelConfig,
                        AudioFormat.ENCODING_PCM_16BIT,
                        bufferSize);
            }
            if (audioRecord.getState() != AudioRecord.STATE_INITIALIZED) {
                throw new IOException("AudioRecord failed to initialize");
            }

            MediaFormat audioFormat = MediaFormat.createAudioFormat(
                    MediaFormat.MIMETYPE_AUDIO_AAC, profile.audioSampleRate, actualAudioStereoChannels);
            audioFormat.setInteger(
                    MediaFormat.KEY_AAC_PROFILE, MediaCodecInfo.CodecProfileLevel.AACObjectLC);
            audioFormat.setInteger(MediaFormat.KEY_BIT_RATE, profile.audioBitrate);
            audioFormat.setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, bufferSize);

            audioEncoder = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_AUDIO_AAC);
            audioEncoder.configure(audioFormat, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
            audioEncoder.start();
        }

        // 3. Shared MediaMuxer writing to Scoped Storage / SAF ParcelFileDescriptor
        muxer = new MediaMuxer(outputPfd.getFileDescriptor(), MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
        muxer.setOrientationHint(orientationHintDegrees);

        stopRequested = false;
        recording.set(true);

        videoDrainThread = new Thread(this::drainVideoLoop, "SmoothZoomVideoDrain");
        videoDrainThread.start();

        if (expectsAudio) {
            final int bytesPerFrame = actualAudioStereoChannels * 2; // 16-bit PCM
            audioDrainThread = new Thread(this::drainAudioLoop, "SmoothZoomAudioDrain");
            audioDrainThread.start();
            audioCaptureThread = new Thread(
                    () -> captureAudioLoop(bytesPerFrame), "SmoothZoomAudioCapture");
            audioCaptureThread.start();
        }

        return videoInputSurface;
    }

    public Surface getVideoInputSurface() {
        return videoInputSurface;
    }

    /**
     * Signals EOS on both encoders, waits for drain threads to finalize, and closes the muxer.
     *
     * @return true if at least one valid video frame was muxed (false means caller should delete
     *         the empty/invalid output file URI).
     */
    public boolean stopAndRelease() {
        if (!recording.getAndSet(false) && videoEncoder == null && audioEncoder == null) {
            closeResources();
            return false;
        }
        stopRequested = true;

        try {
            if (videoEncoder != null) {
                videoEncoder.signalEndOfInputStream();
            }
        } catch (Exception e) {
            Log.w(TAG, "signalEndOfInputStream failed", e);
        }

        joinQuietly(audioCaptureThread, 2000);
        joinQuietly(audioDrainThread, 2500);
        joinQuietly(videoDrainThread, 3000);

        boolean validOutput;
        synchronized (muxerLock) {
            validOutput = muxerStarted && videoSamplesWritten > 0;
            if (muxer != null) {
                try {
                    if (muxerStarted) {
                        muxer.stop();
                    }
                } catch (Exception e) {
                    Log.w(TAG, "muxer.stop() failed (likely too few frames)", e);
                    validOutput = false;
                } finally {
                    try {
                        muxer.release();
                    } catch (Exception ignored) {
                    }
                    muxer = null;
                }
            }
            muxerStarted = false;
        }

        closeResources();
        Log.i(TAG, "Recording finished valid=" + validOutput
                + " videoSamples=" + videoSamplesWritten
                + " audioSamples=" + audioSamplesWritten);
        return validOutput;
    }

    private void drainVideoLoop() {
        MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
        boolean sawEos = false;
        while (!sawEos) {
            int status;
            try {
                status = videoEncoder.dequeueOutputBuffer(info, DRAIN_TIMEOUT_US);
            } catch (Exception e) {
                Log.w(TAG, "Video dequeue error", e);
                break;
            }
            if (status == MediaCodec.INFO_TRY_AGAIN_LATER) {
                if (stopRequested) {
                    // Keep waiting briefly until encoder emits EOS.
                    continue;
                }
            } else if (status == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                onTrackFormatChanged(true, videoEncoder.getOutputFormat());
            } else if (status >= 0) {
                ByteBuffer outBuf = videoEncoder.getOutputBuffer(status);
                if ((info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0) {
                    info.size = 0;
                }
                if (info.size > 0 && outBuf != null) {
                    writeSampleIfReady(true, outBuf, info);
                }
                videoEncoder.releaseOutputBuffer(status, false);
                if ((info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                    sawEos = true;
                }
            }
        }
    }

    private void captureAudioLoop(int bytesPerFrame) {
        try {
            audioRecord.startRecording();
        } catch (Exception e) {
            Log.e(TAG, "AudioRecord start failed", e);
            signalAudioEos(0L);
            return;
        }

        final int chunkSize = 2048;
        byte[] pcm = new byte[chunkSize];
        long totalFramesRead = 0L;

        while (!stopRequested) {
            int read = audioRecord.read(pcm, 0, pcm.length);
            if (read <= 0) continue;

            int inIdx;
            try {
                inIdx = audioEncoder.dequeueInputBuffer(DRAIN_TIMEOUT_US);
            } catch (Exception e) {
                Log.w(TAG, "Audio input dequeue error", e);
                break;
            }
            if (inIdx >= 0) {
                ByteBuffer inBuf = audioEncoder.getInputBuffer(inIdx);
                if (inBuf != null) {
                    inBuf.clear();
                    int toCopy = Math.min(read, inBuf.remaining());
                    inBuf.put(pcm, 0, toCopy);
                    long ptsUs = (totalFramesRead * 1_000_000L) / profile.audioSampleRate;
                    totalFramesRead += toCopy / bytesPerFrame;
                    audioEncoder.queueInputBuffer(inIdx, 0, toCopy, ptsUs, 0);
                }
            }
        }

        long finalPtsUs = (totalFramesRead * 1_000_000L) / profile.audioSampleRate;
        signalAudioEos(finalPtsUs);
        try {
            audioRecord.stop();
        } catch (Exception ignored) {
        }
    }

    private void signalAudioEos(long ptsUs) {
        if (audioEncoder == null) return;
        try {
            int inIdx = audioEncoder.dequeueInputBuffer(50_000);
            if (inIdx >= 0) {
                audioEncoder.queueInputBuffer(
                        inIdx, 0, 0, ptsUs, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
            }
        } catch (Exception e) {
            Log.w(TAG, "Failed to queue audio EOS", e);
        }
    }

    private void drainAudioLoop() {
        MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
        boolean sawEos = false;
        while (!sawEos) {
            int status;
            try {
                status = audioEncoder.dequeueOutputBuffer(info, DRAIN_TIMEOUT_US);
            } catch (Exception e) {
                Log.w(TAG, "Audio dequeue error", e);
                break;
            }
            if (status == MediaCodec.INFO_TRY_AGAIN_LATER) {
                continue;
            } else if (status == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                onTrackFormatChanged(false, audioEncoder.getOutputFormat());
            } else if (status >= 0) {
                ByteBuffer outBuf = audioEncoder.getOutputBuffer(status);
                if ((info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0) {
                    info.size = 0;
                }
                if (info.size > 0 && outBuf != null) {
                    writeSampleIfReady(false, outBuf, info);
                }
                audioEncoder.releaseOutputBuffer(status, false);
                if ((info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                    sawEos = true;
                }
            }
        }
    }

    private void onTrackFormatChanged(boolean isVideo, MediaFormat format) {
        synchronized (muxerLock) {
            if (muxer == null || muxerStarted) return;
            if (isVideo) {
                videoTrackIndex = muxer.addTrack(format);
            } else {
                audioTrackIndex = muxer.addTrack(format);
            }
            boolean ready = videoTrackIndex >= 0 && (!expectsAudio || audioTrackIndex >= 0);
            if (ready) {
                muxer.start();
                muxerStarted = true;
                muxerLock.notifyAll();
            }
        }
    }

    private void writeSampleIfReady(boolean isVideo, ByteBuffer buffer, MediaCodec.BufferInfo info) {
        synchronized (muxerLock) {
            // Wait briefly until both tracks register format (prevents dropping initial IDR frame).
            long deadline = System.currentTimeMillis() + 500L;
            while (!muxerStarted && !stopRequested && System.currentTimeMillis() < deadline) {
                try {
                    muxerLock.wait(50L);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    return;
                }
            }
            if (!muxerStarted || muxer == null) return;
            int track = isVideo ? videoTrackIndex : audioTrackIndex;
            if (track < 0) return;
            buffer.position(info.offset);
            buffer.limit(info.offset + info.size);
            try {
                muxer.writeSampleData(track, buffer, info);
                if (isVideo) {
                    videoSamplesWritten++;
                } else {
                    audioSamplesWritten++;
                }
            } catch (Exception e) {
                Log.w(TAG, "writeSampleData failed (isVideo=" + isVideo + ")", e);
            }
        }
    }

    private void closeResources() {
        if (videoInputSurface != null) {
            try {
                videoInputSurface.release();
            } catch (Exception ignored) {
            }
            videoInputSurface = null;
        }
        if (videoEncoder != null) {
            try {
                videoEncoder.stop();
            } catch (Exception ignored) {
            }
            try {
                videoEncoder.release();
            } catch (Exception ignored) {
            }
            videoEncoder = null;
        }
        if (audioRecord != null) {
            try {
                audioRecord.release();
            } catch (Exception ignored) {
            }
            audioRecord = null;
        }
        if (audioEncoder != null) {
            try {
                audioEncoder.stop();
            } catch (Exception ignored) {
            }
            try {
                audioEncoder.release();
            } catch (Exception ignored) {
            }
            audioEncoder = null;
        }
        if (outputPfd != null) {
            try {
                outputPfd.close();
            } catch (Exception ignored) {
            }
        }
    }

    private static void joinQuietly(Thread t, long timeoutMs) {
        if (t == null) return;
        try {
            t.join(timeoutMs);
        } catch (InterruptedException ignored) {
            Thread.currentThread().interrupt();
        }
    }
}
