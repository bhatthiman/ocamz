package net.sourceforge.opencamera.smoothzoom;

import org.junit.Test;

import java.util.ArrayDeque;
import java.util.Deque;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.assertEquals;

/**
 * JUnit 4 verification suite for {@link HybridZoomCoordinator}.
 */
public final class HybridZoomCoordinatorTest {

    @Test
    public void testSmootherStep() {
        assertEquals(0f, HybridZoomCoordinator.smootherStep(-0.2f), 1e-6f);
        assertEquals(0f, HybridZoomCoordinator.smootherStep(0f), 1e-6f);
        assertEquals(0.5f, HybridZoomCoordinator.smootherStep(0.5f), 1e-6f);
        assertEquals(1f, HybridZoomCoordinator.smootherStep(1f), 1e-6f);
        assertEquals(1f, HybridZoomCoordinator.smootherStep(1.5f), 1e-6f);

        float prev = 0f;
        for (int i = 1; i <= 100; i++) {
            float cur = HybridZoomCoordinator.smootherStep(i / 100f);
            assertTrue("monotonic at i=" + i, cur >= prev);
            prev = cur;
        }
        assertTrue("zero start slope", HybridZoomCoordinator.smootherStep(0.01f) < 1e-5f);
        assertTrue("zero end slope", 1f - HybridZoomCoordinator.smootherStep(0.99f) < 1e-5f);
    }

    @Test
    public void testLogInterpolate() {
        float mid = HybridZoomCoordinator.logInterpolate(0.5f, 5.0f, 0.5f);
        assertEquals((float) Math.sqrt(2.5), mid, 1e-4f);

        float z0 = HybridZoomCoordinator.logInterpolate(0.6f, 4.8f, 0.0f);
        float z1 = HybridZoomCoordinator.logInterpolate(0.6f, 4.8f, 0.25f);
        float z2 = HybridZoomCoordinator.logInterpolate(0.6f, 4.8f, 0.5f);
        assertEquals(z1 / z0, z2 / z1, 1e-4f);
    }

    @Test
    public void testDefaultSweepWith3FrameHalLag() {
        AutoZoomProfile profile = AutoZoomProfile.defaultProfile();
        HybridZoomCoordinator.OpticalAnchor[] anchors = {
                new HybridZoomCoordinator.OpticalAnchor(0.6f, "UW", "2"),
                new HybridZoomCoordinator.OpticalAnchor(1.0f, "W", "0"),
                new HybridZoomCoordinator.OpticalAnchor(3.0f, "T", "3")
        };
        HybridZoomCoordinator coord = new HybridZoomCoordinator(profile, 0.6f, 10.0f, anchors);
        assertEquals(0.6f, coord.getMinZoom(), 1e-4f);
        assertEquals(3.0f, coord.getMaxZoom(), 1e-4f);

        long tNs = 1_000_000_000L;
        final long frameStepNs = 33_333_333L;
        coord.start(tNs);

        Deque<Float> halPipe = new ArrayDeque<>();
        float pendingOptical = 0.6f;
        for (int i = 0; i < 3; i++) {
            halPipe.addLast(pendingOptical);
        }

        boolean sawPreroll = false, sawIn = false, sawHold = false, sawOut = false, sawDone = false;
        float maxEffectiveZoom = 0f;
        int anchorSwitches = 0;
        int exactMatches = 0;
        int totalFrames = 0;

        for (int frame = 0; frame < 340; frame++) {
            tNs += frameStepNs;
            float deliveredOptical = halPipe.removeFirst();
            String physId = deliveredOptical < 0.8f ? "2" : (deliveredOptical < 2.0f ? "0" : "3");
            coord.recordCaptureResult(tNs, deliveredOptical, physId, 10_000_000f);

            HybridZoomCoordinator.FrameZoomDecision d = coord.onFrame(tNs);
            totalFrames++;
            if (d.exactMetadataMatch) exactMatches++;
            if (d.opticalAnchorChanged) {
                anchorSwitches++;
                pendingOptical = d.requestedOpticalAnchor;
            }
            halPipe.addLast(pendingOptical);

            assertTrue(d.uvScale > 0f && d.uvScale <= 1.0001f);
            assertTrue(d.gpuCropZoom >= 1.0f);
            if (d.phase == HybridZoomCoordinator.Phase.ZOOM_IN) {
                sawIn = true;
                assertEquals(d.targetZoom, d.actualFrameZoom * d.gpuCropZoom, 1e-3f);
            } else if (d.phase == HybridZoomCoordinator.Phase.PREROLL) {
                sawPreroll = true;
            } else if (d.phase == HybridZoomCoordinator.Phase.HOLD) {
                sawHold = true;
                assertEquals(3.0f, d.targetZoom, 1e-3f);
            } else if (d.phase == HybridZoomCoordinator.Phase.ZOOM_OUT) {
                sawOut = true;
            } else if (d.phase == HybridZoomCoordinator.Phase.DONE) {
                sawDone = true;
                assertEquals(0.6f, d.targetZoom, 1e-3f);
                break;
            }
            if (d.targetZoom > maxEffectiveZoom) {
                maxEffectiveZoom = d.targetZoom;
            }
        }

        assertTrue(sawPreroll && sawIn && sawHold && sawOut && sawDone);
        assertEquals(3.0f, maxEffectiveZoom, 1e-3f);
        assertEquals(totalFrames, exactMatches);
        assertEquals(4, anchorSwitches);
    }

    @Test
    public void testSingleLensPureCrop() {
        AutoZoomProfile profile = new AutoZoomProfile.Builder()
                .setMode(AutoZoomProfile.Mode.SINGLE_LENS_CROP)
                .setPrerollMs(0L)
                .setZoomInMs(1000L)
                .setHoldMs(200L)
                .setZoomOutMs(1000L)
                .build();
        HybridZoomCoordinator.OpticalAnchor[] anchors = {
                new HybridZoomCoordinator.OpticalAnchor(0.5f, "UW", "2"),
                new HybridZoomCoordinator.OpticalAnchor(1.0f, "W", "0"),
                new HybridZoomCoordinator.OpticalAnchor(5.0f, "T", "3")
        };
        HybridZoomCoordinator coord = new HybridZoomCoordinator(profile, 0.5f, 10.0f, anchors);
        assertEquals(1.0f, coord.getMinZoom(), 1e-4f);
        assertEquals(3.0f, coord.getMaxZoom(), 1e-4f);

        long tNs = 0L;
        coord.start(tNs);
        for (int i = 0; i < 80; i++) {
            tNs += 33_333_333L;
            coord.recordCaptureResult(tNs, 1.0f, "0", 1f);
            HybridZoomCoordinator.FrameZoomDecision d = coord.onFrame(tNs);
            assertEquals(1.0f, d.requestedOpticalAnchor, 1e-4f);
            assertFalse(d.opticalAnchorChanged);
        }
    }

    @Test
    public void testRingBufferWraparoundAndFallback() {
        AutoZoomProfile profile = AutoZoomProfile.defaultProfile();
        HybridZoomCoordinator coord = new HybridZoomCoordinator(profile, 1.0f, 5.0f, null);
        for (int i = 1; i <= 120; i++) {
            coord.recordCaptureResult(i * 1000L, 1.0f + (i % 3) * 0.5f, "0", i * 10f);
        }
        assertEquals(-1f, coord.getExposureProductForTimestamp(1000L), 1e-4f);
        assertEquals(1200f, coord.getExposureProductForTimestamp(120_000L), 1e-3f);
        HybridZoomCoordinator.FrameZoomDecision d = coord.onFrame(999_999L);
        assertFalse(d.exactMetadataMatch);
        assertTrue(d.uvScale > 0f && d.uvScale <= 1.0f);
    }

    @Test
    public void testHysteresisNoPingPong() {
        AutoZoomProfile profile = new AutoZoomProfile.Builder()
                .setZoomInMs(1000L)
                .setHoldMs(0L)
                .setZoomOutMs(1000L)
                .setPrerollMs(0L)
                .build();
        HybridZoomCoordinator.OpticalAnchor[] anchors = {
                new HybridZoomCoordinator.OpticalAnchor(1.0f, "W", "0"),
                new HybridZoomCoordinator.OpticalAnchor(3.0f, "T", "3")
        };
        HybridZoomCoordinator coord = new HybridZoomCoordinator(profile, 1.0f, 5.0f, anchors);
        long t = 0L;
        coord.start(t);
        int switches = 0;
        for (int i = 0; i < 80; i++) {
            t += 33_333_333L;
            coord.recordCaptureResult(t, coord.getCurrentOpticalAnchor(), "0", 1f);
            HybridZoomCoordinator.FrameZoomDecision d = coord.onFrame(t);
            if (d.opticalAnchorChanged) switches++;
        }
        assertTrue("expected <= 2 switches, got " + switches, switches <= 2);
    }

    @Test
    public void testReversalPreSwitchAndZeroFreeze() {
        AutoZoomProfile profile = AutoZoomProfile.defaultProfile(); // 200ms pre, 5s in, 500ms hold, 5s out
        HybridZoomCoordinator.OpticalAnchor[] anchors = {
                new HybridZoomCoordinator.OpticalAnchor(0.6f, "UW", "2"),
                new HybridZoomCoordinator.OpticalAnchor(1.0f, "W", "0"),
                new HybridZoomCoordinator.OpticalAnchor(3.0f, "T", "3")
        };
        HybridZoomCoordinator coord = new HybridZoomCoordinator(profile, 0.6f, 10.0f, anchors);

        long tNs = 1_000_000_000L;
        final long frameStepNs = 33_333_333L;
        coord.start(tNs);

        Deque<Float> halPipe = new ArrayDeque<>();
        float pendingOptical = 0.6f;
        for (int i = 0; i < 3; i++) halPipe.addLast(pendingOptical);

        for (int f = 0; f < 340; f++) {
            tNs += frameStepNs;
            float delivered = halPipe.removeFirst();
            coord.recordCaptureResult(tNs, delivered, "x", 1f);
            HybridZoomCoordinator.FrameZoomDecision d = coord.onFrame(tNs);
            if (d.opticalAnchorChanged) pendingOptical = d.requestedOpticalAnchor;
            halPipe.addLast(pendingOptical);

            if (d.phase == HybridZoomCoordinator.Phase.ZOOM_OUT) {
                // Thanks to HOLD tail + 1.08x downward pre-switch, effective zoom tracks target smoothly!
                assertEquals("reversal zoom tracking at frame " + f,
                        d.targetZoom, d.actualFrameZoom * d.gpuCropZoom, 1e-3f);
            }
            if (d.phase == HybridZoomCoordinator.Phase.DONE) break;
        }
    }

    @Test
    public void testDroppedFrameDtClamp() {
        AutoZoomProfile profile = new AutoZoomProfile.Builder()
                .setPrerollMs(0L)
                .setZoomInMs(1000L)
                .setHoldMs(0L)
                .setZoomOutMs(1000L)
                .build();
        HybridZoomCoordinator coord = new HybridZoomCoordinator(profile, 1.0f, 3.0f, null);
        long t = 0L;
        coord.start(t);
        coord.recordCaptureResult(t, 1.0f, "0", 1f);
        HybridZoomCoordinator.FrameZoomDecision d0 = coord.onFrame(t);

        // Simulate a 200ms HAL frame drop stall; elapsed time must clamp to <= 50ms (progress <= 0.05).
        t += 200_000_000L;
        coord.recordCaptureResult(t, 1.0f, "0", 1f);
        HybridZoomCoordinator.FrameZoomDecision d1 = coord.onFrame(t);
        assertTrue("dt clamped progress <= 0.051, got " + d1.phaseProgress, d1.phaseProgress <= 0.051f);
        assertTrue("advanced cleanly past start", d1.targetZoom >= d0.targetZoom);
    }
}
