package net.sourceforge.opencamera.smoothzoom;

import android.graphics.SurfaceTexture;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CameraMetadata;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.os.Build;
import android.util.Range;
import android.util.Size;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Set;

/**
 * Probes Camera2 characteristics to determine Tier 2 support, optical lens zoom anchors,
 * best 4K/high-res sensor readout stream size, fixed FPS range, and timestamp clock epoch.
 */
public final class SmoothZoomCapabilities {

    public final String cameraId;
    public final boolean supportsCamera2ZoomRatio;
    public final boolean isLogicalMultiCamera;
    public final boolean supportsSettingsOverrideZoom;
    public final boolean supports4kStream;
    public final boolean supportsOis;
    public final boolean timestampSourceRealtime; // true = CLOCK_BOOTTIME (elapsedRealtimeNanos)
    public final float minZoomRatio;
    public final float maxZoomRatio;
    public final Size sourceStreamSize;
    public final Range<Integer> fixedFpsRange;
    public final HybridZoomCoordinator.OpticalAnchor[] opticalAnchors;

    private SmoothZoomCapabilities(
            String cameraId,
            boolean supportsCamera2ZoomRatio,
            boolean isLogicalMultiCamera,
            boolean supportsSettingsOverrideZoom,
            boolean supports4kStream,
            boolean supportsOis,
            boolean timestampSourceRealtime,
            float minZoomRatio,
            float maxZoomRatio,
            Size sourceStreamSize,
            Range<Integer> fixedFpsRange,
            HybridZoomCoordinator.OpticalAnchor[] opticalAnchors) {
        this.cameraId = cameraId;
        this.supportsCamera2ZoomRatio = supportsCamera2ZoomRatio;
        this.isLogicalMultiCamera = isLogicalMultiCamera;
        this.supportsSettingsOverrideZoom = supportsSettingsOverrideZoom;
        this.supports4kStream = supports4kStream;
        this.supportsOis = supportsOis;
        this.timestampSourceRealtime = timestampSourceRealtime;
        this.minZoomRatio = minZoomRatio;
        this.maxZoomRatio = maxZoomRatio;
        this.sourceStreamSize = sourceStreamSize;
        this.fixedFpsRange = fixedFpsRange;
        this.opticalAnchors = opticalAnchors;
    }

    /** True if the device can run the Tier 2 GL crop pipeline at 1080p+ source resolution. */
    public boolean canUseTier2(int outputWidth, int outputHeight) {
        return sourceStreamSize != null
                && sourceStreamSize.getWidth() >= outputWidth
                && sourceStreamSize.getHeight() >= outputHeight;
    }

    public String toDiagnosticString() {
        StringBuilder sb = new StringBuilder();
        sb.append("SmoothZoomCapabilities{cameraId=").append(cameraId)
                .append(", zoomRatioApi=").append(supportsCamera2ZoomRatio)
                .append(", logicalMultiCam=").append(isLogicalMultiCamera)
                .append(", settingsOverrideZoom=").append(supportsSettingsOverrideZoom)
                .append(", 4k=").append(supports4kStream)
                .append(", ois=").append(supportsOis)
                .append(", tsRealtime=").append(timestampSourceRealtime)
                .append(", range=[").append(minZoomRatio).append(", ").append(maxZoomRatio).append("]")
                .append(", stream=").append(sourceStreamSize != null ? sourceStreamSize : "null")
                .append(", fps=").append(fixedFpsRange != null ? fixedFpsRange : "null")
                .append(", anchors=[");
        for (int i = 0; i < opticalAnchors.length; i++) {
            if (i > 0) sb.append(", ");
            sb.append(opticalAnchors[i]);
        }
        sb.append("]}");
        return sb.toString();
    }

    /** Probes the given Camera2 ID for Tier 2 smooth-zoom capabilities. */
    public static SmoothZoomCapabilities probe(
            CameraManager manager,
            String cameraId,
            int targetOutputWidth,
            int targetOutputHeight,
            int targetFps) throws Exception {
        CameraCharacteristics cc = manager.getCameraCharacteristics(cameraId);

        boolean hasZoomRatio = false;
        float minZoom = 1.0f;
        float maxZoom = 1.0f;
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            try {
                Range<Float> zoomRange = cc.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE);
                if (zoomRange != null) {
                    hasZoomRatio = true;
                    minZoom = zoomRange.getLower();
                    maxZoom = zoomRange.getUpper();
                }
            } catch (AssertionError | Exception ignored) {
                // Known OEM bug on some Samsung Galaxy A / Nokia devices.
            }
        }
        if (!hasZoomRatio) {
            Float maxDigital = cc.get(CameraCharacteristics.SCALER_AVAILABLE_MAX_DIGITAL_ZOOM);
            if (maxDigital != null && maxDigital > 1.0f) {
                maxZoom = maxDigital;
            }
        }

        boolean isLogical = false;
        int[] caps = cc.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES);
        if (caps != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            for (int c : caps) {
                if (c == CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA) {
                    isLogical = true;
                    break;
                }
            }
        }

        boolean supportsOverrideZoom = false;
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            int[] overrides = cc.get(CameraCharacteristics.CONTROL_AVAILABLE_SETTINGS_OVERRIDES);
            if (overrides != null) {
                for (int o : overrides) {
                    if (o == CameraMetadata.CONTROL_SETTINGS_OVERRIDE_ZOOM) {
                        supportsOverrideZoom = true;
                        break;
                    }
                }
            }
        }

        boolean supportsOis = false;
        int[] oisModes = cc.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION);
        if (oisModes != null) {
            for (int m : oisModes) {
                if (m == CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON) {
                    supportsOis = true;
                    break;
                }
            }
        }

        Integer tsSource = cc.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE);
        boolean tsRealtime = tsSource != null
                && tsSource == CameraMetadata.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME;

        // Pick best 16:9 SurfaceTexture size <= 3840x2160 (prefer 4K for maximum 720p crop clarity).
        StreamConfigurationMap map = cc.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
        Size bestStream = pickBest16By9Stream(map, targetOutputWidth, targetOutputHeight);
        boolean has4k = bestStream != null
                && bestStream.getWidth() >= 3840
                && bestStream.getHeight() >= 2160;

        Range<Integer> fixedFps = pickFixedFpsRange(
                cc.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES),
                targetFps);

        HybridZoomCoordinator.OpticalAnchor[] anchors =
                discoverOpticalAnchors(manager, cc, isLogical, minZoom, maxZoom);

        return new SmoothZoomCapabilities(
                cameraId,
                hasZoomRatio,
                isLogical,
                supportsOverrideZoom,
                has4k,
                supportsOis,
                tsRealtime,
                minZoom,
                maxZoom,
                bestStream,
                fixedFps,
                anchors);
    }

    private static Size pickBest16By9Stream(StreamConfigurationMap map, int outW, int outH) {
        if (map == null) return null;
        Size[] sizes = map.getOutputSizes(SurfaceTexture.class);
        if (sizes == null || sizes.length == 0) return null;

        final float targetAspect = (float) outW / (float) outH; // 16:9
        final int maxW = 3840;
        final int maxH = 2160;

        Size exactMatch = null;
        long exactArea = -1L;
        Size fallbackMatch = null;
        long fallbackArea = -1L;

        for (Size s : sizes) {
            int w = s.getWidth();
            int h = s.getHeight();
            if (w < outW || h < outH) continue;
            if (w > maxW || h > maxH) continue;
            long area = (long) w * (long) h;
            float aspect = (float) w / (float) h;
            if (Math.abs(aspect - targetAspect) < 0.015f) {
                if (area > exactArea) {
                    exactArea = area;
                    exactMatch = s;
                }
            } else if (area > fallbackArea) {
                fallbackArea = area;
                fallbackMatch = s;
            }
        }
        return exactMatch != null ? exactMatch : fallbackMatch;
    }

    private static Range<Integer> pickFixedFpsRange(Range<Integer>[] ranges, int targetFps) {
        if (ranges == null || ranges.length == 0) return null;
        Range<Integer> exact = null;
        Range<Integer> closestFixed = null;
        int closestDiff = Integer.MAX_VALUE;
        for (Range<Integer> r : ranges) {
            if (r.getLower().equals(r.getUpper())) {
                if (r.getLower() == targetFps) {
                    exact = r;
                    break;
                }
                int diff = Math.abs(r.getLower() - targetFps);
                if (diff < closestDiff) {
                    closestDiff = diff;
                    closestFixed = r;
                }
            }
        }
        if (exact != null) return exact;
        if (closestFixed != null) return closestFixed;
        // Fallback: pick any range whose upper bound matches targetFps with narrowest span.
        Range<Integer> bestVar = null;
        int bestSpan = Integer.MAX_VALUE;
        for (Range<Integer> r : ranges) {
            if (r.getUpper() == targetFps) {
                int span = r.getUpper() - r.getLower();
                if (span < bestSpan) {
                    bestSpan = span;
                    bestVar = r;
                }
            }
        }
        return bestVar;
    }

    private static HybridZoomCoordinator.OpticalAnchor[] discoverOpticalAnchors(
            CameraManager manager,
            CameraCharacteristics logicalCc,
            boolean isLogical,
            float minZoom,
            float maxZoom) {
        List<HybridZoomCoordinator.OpticalAnchor> result = new ArrayList<>();
        if (isLogical && Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            float mainNormFocal = normalizedFocalLength(logicalCc);
            Set<String> physIds = logicalCc.getPhysicalCameraIds();
            if (mainNormFocal > 0f && physIds != null && !physIds.isEmpty()) {
                for (String pid : physIds) {
                    try {
                        CameraCharacteristics pcc = manager.getCameraCharacteristics(pid);
                        float pNorm = normalizedFocalLength(pcc);
                        if (pNorm <= 0f) continue;
                        float ratio = HybridZoomCoordinator.clamp(pNorm / mainNormFocal, minZoom, maxZoom);
                        // Round near-1.0x main lens cleanly.
                        if (Math.abs(ratio - 1.0f) < 0.08f) {
                            ratio = 1.0f;
                        } else {
                            ratio = Math.round(ratio * 20.0f) / 20.0f; // snap to 0.05x
                        }
                        result.add(new HybridZoomCoordinator.OpticalAnchor(
                                ratio, HybridZoomCoordinator.formatLensLabel(ratio), pid));
                    } catch (Exception ignored) {
                        // Some OEMs list internal physical IDs that throw when queried.
                    }
                }
            }
        }

        if (result.isEmpty()) {
            if (minZoom < 0.9f) {
                float roundedMin = Math.round(minZoom * 20.0f) / 20.0f;
                result.add(new HybridZoomCoordinator.OpticalAnchor(roundedMin, "UW", null));
            }
            result.add(new HybridZoomCoordinator.OpticalAnchor(1.0f, "W", null));
        }

        Collections.sort(result);
        // Ensure widest advertised ratio is included if significantly smaller than first physical anchor.
        if (minZoom < result.get(0).zoomRatio - 0.08f) {
            result.add(0, new HybridZoomCoordinator.OpticalAnchor(minZoom, "UW", null));
        }
        return result.toArray(new HybridZoomCoordinator.OpticalAnchor[0]);
    }

    /** Computes focal length divided by physical sensor diagonal (comparable across sensors). */
    private static float normalizedFocalLength(CameraCharacteristics cc) {
        float[] focals = cc.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS);
        android.util.SizeF phys = cc.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE);
        if (focals == null || focals.length == 0 || phys == null) return -1f;
        float w = phys.getWidth();
        float h = phys.getHeight();
        float diag = (float) Math.sqrt(w * w + h * h);
        if (diag <= 0f || focals[0] <= 0f) return -1f;
        return focals[0] / diag;
    }
}
