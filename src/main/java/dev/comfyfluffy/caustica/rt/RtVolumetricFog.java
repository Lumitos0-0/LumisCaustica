package dev.comfyfluffy.caustica.rt;

import com.mojang.blaze3d.vulkan.VulkanCommandEncoder;
import dev.comfyfluffy.caustica.CausticaConfig.Rt.Fog;
import dev.comfyfluffy.caustica.rt.accel.RtBuffer;
import dev.comfyfluffy.caustica.rt.gen.WorldPushData.Float4;
import dev.comfyfluffy.caustica.rt.gen.WorldPushData.Int4;
import dev.comfyfluffy.caustica.rt.pipeline.RtPipeline;
import java.nio.ByteBuffer;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VK10;
import org.lwjgl.vulkan.VkCommandBuffer;

final class RtVolumetricFog {
    record Grid(int columns, int rows, int slices) {
        static Grid fit(int width, int height, int quality) {
            if (quality == 3) {
                double tile = Math.max(8.0, Math.max(width / 240.0, height / 135.0));
                return new Grid(Math.max(1, (int) Math.ceil(width / tile)),
                        Math.max(1, (int) Math.ceil(height / tile)), 64);
            }
            int maxColumns = 112 + quality * 48;
            int maxRows = maxColumns * 9 / 16;
            double tile = Math.max(9 - 2 * quality,
                    Math.max((double) width / maxColumns, (double) height / maxRows));
            return new Grid(Math.clamp((int) Math.ceil(width / tile), 1, maxColumns),
                    Math.clamp((int) Math.ceil(height / tile), 1, maxRows), 40 + quality * 16);
        }

        static int probeSpacing(int slices) {
            return slices >= 72 ? 3 : 4;
        }

        static int probeSlices(int slices) {
            return slices == 64 ? 64 : Math.ceilDiv(slices, probeSpacing(slices));
        }

        long bytes(int width, int height) {
            long columns2d = (long) columns * rows;
            int spacing = probeSpacing(slices);
            long probeColumns = (long) Math.ceilDiv(columns, spacing) * Math.ceilDiv(rows, spacing);
            long probes = probeColumns * probeSlices(slices);
            // Dispatch bound, coarse depth, four fine depths, and one depth per probe column.
            long guides = 4L * (6L * columns2d + probeColumns);
            long visibility = 16L * columns2d * slices;
            long prefixes = 16L * (4 * columns2d) * (slices / 2);
            long reservoirs = slices == 64 ? 32L * Math.ceilDiv(columns, 4) * Math.ceilDiv(rows, 4) * 128 : 0L;
            return visibility + prefixes + reservoirs + 80L * probes + guides + 8L * width * height;
        }
    }

    record Frame(long address, Float4 options, Int4 grid, Float4 temporal, Float4 sun, Float4 moon, Float4 lighting, Float4 filter) {}
    private static final Float4 ZERO = new Float4(0f, 0f, 0f, 0f);
    private static final Frame OFF = new Frame(0L, ZERO, new Int4(0,0,0,0), ZERO, ZERO, ZERO, ZERO, ZERO);

    private record History(Object level, int width, int height, Grid grid, boolean submerged,
                           float range, float waterDensity, float focus, boolean sun, boolean moon) {}

    private record ProbeHistory(long emitters, Float4 sun, Float4 moon, float blockGain, float bounceGain,
                                float phase, float density, float luminanceCap) {}
    private int settlingFrames;
    private int lightRefreshFrames;

    // Radiance contains no light indices. Reservoir IDs are valid only in
    // the generation that issued them. The numeric code is shared with Slang.
    static int historyMode(boolean compatible, boolean sameSettings, boolean sameEmitters) {
        if (!compatible || !sameSettings) return 0;
        return sameEmitters ? 2 : 1;
    }

    static int historyLimit(int requested, int settling, int refresh) {
        if (settling > 0) return Math.min(8, requested);
        return refresh > 0 ? Math.min(16, requested) : requested;
    }

    private static final class Tint {
        private String hex;
        private float r, g, b;

        Float4 withGain(String value, float gain) {
            if (!value.equals(hex)) {
                int rgb = Integer.parseInt(value, 16);
                r = channel(rgb >> 16);
                g = channel(rgb >> 8);
                b = channel(rgb);
                hex = value;
            }
            return new Float4(r, g, b, gain);
        }

        private static float channel(int rgb) {
            float s = (rgb & 255) / 255f;
            return s <= 0.04045f ? s / 12.92f : (float) Math.pow((s + 0.055f) / 1.055f, 2.4);
        }
    }

    private final Tint sunTint = new Tint(), moonTint = new Tint();
    private RtBuffer scratch;
    private History history;
    private ProbeHistory probeHistory;
    private long submittedSerial = Long.MIN_VALUE, lastTime;
    private Float4 previousSky, previousWater;

    static float mediumDensity(boolean remix, boolean submerged, float air, float water,
                               float rain, float thunder, float cave) {
        if (submerged) return water;
        if (!remix || air <= 0f) return air;
        // The air slider scales all environmental coefficients relative to clear air.
        float clear = 0.012f;
        float rainy = (float) (-Math.log(0.996) / 10.0);
        float storm = (float) (-Math.log(0.97) / 10.0);
        float cavern = (float) (-Math.log(0.85) / 20.0);
        float environment = clear + rain * (rainy - clear);
        environment += thunder * (storm - environment);
        environment += cave * (cavern - environment);
        return air * (environment / clear);
    }

    Frame prepare(RtContext ctx, int width, int height, Object overworld, int flags, int altitudeOffset,
                  long serial, float cameraMoveSquared, Float4 celestial, Float4 water, long emitterGeneration, float rain, float thunder, float cave) {
        boolean submerged = (flags & 1) != 0;
        boolean remix = Fog.QUALITY.value() == 3;
        float density = mediumDensity(remix, submerged, Fog.DENSITY.value(), Fog.WATER_DENSITY.value(),
                rain, thunder, cave);
        if (overworld == null || !Fog.ENABLED.value() || density <= 0f) {
            invalidate();
            return OFF;
        }

        Grid grid = Grid.fit(width, height, Fog.QUALITY.value());
        long bytes = grid.bytes(width, height);
        if (scratch == null || scratch.size < bytes) {
            if (scratch != null) {
                ctx.waitIdle();
                destroy();
            }
            scratch = ctx.createBuffer(bytes, VK10.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, "volumetric media");
        }

        float range = submerged ? Fog.WATER_RANGE.value() : Fog.RANGE.value();
        float focus = submerged && (flags & 16) != 0 ? Fog.WAVE_FOCUS.value() : 0f;
        Float4 sun = sunTint.withGain(Fog.SUN_TINT.get(), Fog.SUN_STRENGTH.value());
        Float4 moon = moonTint.withGain(Fog.MOON_TINT.get(), Fog.MOON_STRENGTH.value());
        History next = new History(overworld, width, height, grid, submerged, range,
                submerged ? density : 0f, focus, sun.w() > 0, moon.w() > 0);
        long now = System.nanoTime();
        float elapsed = (now - lastTime) * 1.0e-9f;
        float reuse = 0f;
        boolean compatible = submittedSerial == serial - 1 && next.equals(history) && elapsed > 0f && elapsed <= 0.25f
                && cameraMoveSquared <= 16f
                && Math.cos(previousSky.x() - celestial.x()) > 0.99995
                && Math.cos(previousSky.y() - celestial.y()) > 0.99995
                && (!submerged || (water.w() >= previousWater.w()
                        && Math.abs(water.x() - previousWater.x()) < 0.08f
                        && Math.abs(water.y() - previousWater.y()) < 0.08f
                        && Math.abs(water.z() - previousWater.z()) < 0.08f));
        if (compatible) {
            float weight = Fog.HISTORY.value();
            if (submerged && focus > 0f) weight = Math.min(weight, 0.8f);
            reuse = (float) Math.pow(weight, Math.max(0.35f, elapsed * 60f));
        }
        float blockGain = Fog.BLOCK_LIGHT.value(), bounceGain = Fog.INDIRECT_LIGHT.value();
        float phase = submerged ? Fog.WATER_PHASE.value() : Fog.ANISOTROPY.value();
        if (remix && !submerged) phase += cave * (-0.2f - phase);
        ProbeHistory probes = new ProbeHistory(emitterGeneration, sun, moon, blockGain, bounceGain, phase, density, Fog.FIREFLY.value());
        boolean settling = remix && !submerged && probeHistory != null && (Math.abs(probeHistory.phase()-phase) > 0.0001f
                || Math.abs(probeHistory.density()-density) > 0.000001f || !next.equals(history));
        settlingFrames = settling ? 8 : Math.max(0, settlingFrames - 1);
        boolean sameSettings = probeHistory != null && probes.sun().equals(probeHistory.sun())
                && probes.moon().equals(probeHistory.moon()) && probes.blockGain() == probeHistory.blockGain()
                && probes.bounceGain() == probeHistory.bounceGain() && probes.luminanceCap() == probeHistory.luminanceCap()
                && (remix || (probes.phase() == probeHistory.phase() && probes.density() == probeHistory.density()));
        int mode = historyMode(compatible, sameSettings,
                probeHistory != null && probes.emitters() == probeHistory.emitters());
        // Fade light edits while the new list settles. After 48 frames at
        // 1/16 update weight, less than 5% of the previous signal remains.
        if (mode == 0 || blockGain <= 0f) lightRefreshFrames = 0;
        else if (mode == 1) lightRefreshFrames = 48;
        else lightRefreshFrames = Math.max(0, lightRefreshFrames - 1);
        probeHistory = probes;
        history = next;
        previousSky = celestial;
        previousWater = water;
        lastTime = now;
        return new Frame(scratch.deviceAddress,
                new Float4(density, range, phase,
                        submerged || remix ? 0f : Fog.HEIGHT_FALLOFF.value()),
                new Int4(grid.columns, grid.rows, grid.slices, (int) (serial & 1)),
                new Float4(reuse, focus, altitudeOffset, elapsed < 0.05f ? 1f : 0f), sun, moon,
                new Float4(blockGain, bounceGain, Fog.EDGE_REFINEMENT.value(), mode),
                new Float4(Fog.BLOCK_SIGMA.value(), Fog.GI_SIGMA.value(),
                        historyLimit(Fog.PROBE_FRAMES.value(), settlingFrames, lightRefreshFrames),
                        Fog.FIREFLY.value()));
    }

    void submitted(long serial) {
        if (history != null) submittedSerial = serial;
    }

    void invalidate() {
        settlingFrames = 0;
        lightRefreshFrames = 0;
        history = null;
        probeHistory = null;
        submittedSerial = Long.MIN_VALUE;
    }

    void record(RtContext ctx, RtPipeline pipeline, VkCommandBuffer cmd, MemoryStack stack,
                ByteBuffer push, Frame frame, int width, int height) {
        Int4 grid = frame.grid();
        pass(ctx, pipeline, cmd, stack, push, 2, grid.x(), grid.y(), "frame.volumeBounds");
        pass(ctx, pipeline, cmd, stack, push, 3, grid.x(), grid.y() * grid.z(), "frame.volumeLighting");
        if (history.submerged() || frame.lighting().x() > 0f || frame.lighting().y() > 0f) {
            int spacing = Grid.probeSpacing(grid.z());
            int px = Math.ceilDiv(grid.x(), spacing), py = Math.ceilDiv(grid.y(), spacing), pz = Grid.probeSlices(grid.z());
            if (grid.z() == 64 && frame.lighting().x() > 0f) {
                pass(ctx, pipeline, cmd, stack, push, 8, px, py * 128, "frame.volumeReservoirs");
            }
            pass(ctx, pipeline, cmd, stack, push, 6, px, py * pz, "frame.volumeProbes");
            pass(ctx, pipeline, cmd, stack, push, 7, px, py * pz, "frame.volumeFilter");
        }
        pass(ctx, pipeline, cmd, stack, push, 4, 2 * grid.x(), 2 * grid.y(), "frame.volumeIntegration");
        pass(ctx, pipeline, cmd, stack, push, 5, width, height, "frame.volumeResolve");
    }

    private static void pass(RtContext ctx, RtPipeline pipeline, VkCommandBuffer cmd, MemoryStack stack,
                             ByteBuffer push, int index, int width, int height, String name) {
        try (RtDebugLabels.Scope label = RtDebugLabels.scope(ctx, cmd, name);
             RtFrameStats.Scope stage = RtFrameStats.FRAME.stage(name)) {
            pipeline.trace(cmd, width, height, push, index);
        }
        VulkanCommandEncoder.memoryBarrier(cmd, stack);
    }

    void destroy() {
        invalidate();
        if (scratch != null) {
            scratch.destroy();
            scratch = null;
        }
    }
}
