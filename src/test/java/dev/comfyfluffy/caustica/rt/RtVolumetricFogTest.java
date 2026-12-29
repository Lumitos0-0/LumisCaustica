package dev.comfyfluffy.caustica.rt;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

final class RtVolumetricFogTest {
    @Test
    void remixHonoursWaterAndAirDensityIndependently() {
        assertEquals(0.08f, RtVolumetricFog.mediumDensity(true, true, 0.004f, 0.08f, 1f, 1f, 1f));
        assertEquals(0f, RtVolumetricFog.mediumDensity(true, true, 0.004f, 0f, 0f, 0f, 1f));
        assertEquals(0f, RtVolumetricFog.mediumDensity(true, false, 0f, 0.08f, 0f, 0f, 1f));
        assertEquals(0.004f, RtVolumetricFog.mediumDensity(true, false, 0.004f, 0.08f, 0f, 0f, 0f));
        assertEquals(0.004f, RtVolumetricFog.mediumDensity(false, false, 0.004f, 0.08f, 1f, 1f, 1f));
    }

    @Test
    void gridBudgetIsIndependentOfDisplayResolution() {
        for (int quality = 0; quality < 3; quality++) {
            var hd = RtVolumetricFog.Grid.fit(1920, 1080, quality);
            var uhd = RtVolumetricFog.Grid.fit(3840, 2160, quality);
            assertEquals(hd, uhd);
            long cells = (long) hd.columns() * hd.rows() * hd.slices();
            long fineColumns = 4L * hd.columns() * hd.rows();
            int spacing = quality == 2 ? 3 : 4;
            long probeCells = (long) Math.ceilDiv(hd.columns(), spacing) * Math.ceilDiv(hd.rows(), spacing)
                    * Math.ceilDiv(hd.slices(), spacing);
            long lastDepthEnd = 16L * cells + 16L * fineColumns * (hd.slices() / 2)
                    + (32L * 2 + 16L) * probeCells + 24L * hd.columns() * hd.rows()
                    + 4L * Math.ceilDiv(hd.columns(), spacing) * Math.ceilDiv(hd.rows(), spacing) + 8L * 1920 * 1080;
            assertEquals(lastDepthEnd, hd.bytes(1920, 1080));
        }
    }

    @Test
    void oddProbeExtentsRoundUpAndTinyTargetsKeepBothBanks() {
        // 3x5 angular cells, 40 slices, 6x10 integration rays and 1x2x10 probes.
        var odd = new RtVolumetricFog.Grid(3, 5, 40);
        assertEquals(16L * 600 + 16L * 60 * 20 + 80L * 20 + 24L * 15 + 4L * 2 + 8L * 77, odd.bytes(7, 11));
        var tiny = RtVolumetricFog.Grid.fit(1, 1, 0);
        assertEquals(16L * 40 + 16L * 4 * 20 + 80L * 10 + 24L + 4L + 8L, tiny.bytes(1, 1));
    }

    @Test
    void remixAllocatesIndependentReservoirAndRadianceDepths() {
        var g = RtVolumetricFog.Grid.fit(1920, 1080, 3);
        assertEquals(new RtVolumetricFog.Grid(240, 135, 64), g);
        long columns = 240L * 135;
        long probesPerLayer = 60L * 34;
        assertEquals(48L * columns * 64 + 80L * probesPerLayer * 64
                + 32L * probesPerLayer * 128 + 24L * columns + 4L * probesPerLayer + 8L * 1920 * 1080, g.bytes(1920, 1080));
        assertEquals(g, RtVolumetricFog.Grid.fit(3840, 2160, 3));
        assertEquals(new RtVolumetricFog.Grid(1, 1, 64), RtVolumetricFog.Grid.fit(1, 1, 3));
    }

    @Test
    void lightListChangesKeepRadianceButDropAllEmitterIds() {
        assertEquals(2, RtVolumetricFog.historyMode(true, true, true));
        assertEquals(1, RtVolumetricFog.historyMode(true, true, false));
        assertEquals(0, RtVolumetricFog.historyMode(false, true, true));
        assertEquals(0, RtVolumetricFog.historyMode(true, false, false));
        assertEquals(0, RtVolumetricFog.historyMode(true, false, true));
        assertEquals(254, RtVolumetricFog.historyLimit(254, 0, 0));
        assertEquals(16, RtVolumetricFog.historyLimit(254, 0, 48));
        assertEquals(8, RtVolumetricFog.historyLimit(254, 1, 48));
        assertEquals(1, RtVolumetricFog.historyLimit(1, 0, 48));
    }

    @Test
    void gridRetainsAspectAndSupportsTinyTargets() {
        var small = RtVolumetricFog.Grid.fit(1, 1, 0);
        assertEquals(1, small.columns());
        assertEquals(1, small.rows());
        var wide = RtVolumetricFog.Grid.fit(5120, 1440, 1);
        assertTrue(Math.abs(5120.0 / 1440.0 - (double) wide.columns() / wide.rows()) < 0.05);
        assertTrue(wide.columns() <= 160 && wide.rows() <= 90);
    }
}
