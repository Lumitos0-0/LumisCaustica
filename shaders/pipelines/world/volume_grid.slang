module volume_grid;

import world_common;
import remix_froxel;
import bindings;

// Both visibility banks store RGB transmittance for the sun and the moon. Prefixes
// store absolute scene radiance and particulate optical depth at each slice exit.
public uint columnCount(WorldPush f) { return uint(f.fogGrid.x * f.fogGrid.y); }
public uint cellCount(WorldPush f) { return columnCount(f) * uint(f.fogGrid.z); }
public uint64_t bankAddress(WorldPush f, uint bank) {
    return f.fogBufferAddr + uint64_t(bank * cellCount(f)) * 8u;
}
public uint64_t prefixAddress(WorldPush f) { return f.fogBufferAddr + uint64_t(cellCount(f)) * 16u; }
// Four angular samples share each pair of axial steps. Each prefix is float4.
public uint2 fineGrid(WorldPush f) { return 2u * uint2(f.fogGrid.xy); }
public uint3 probeGrid(WorldPush f) {
    uint spacing = f.fogGrid.z >= 72 ? 3u : 4u;
    uint3 dims = (uint3(f.fogGrid.xyz)+spacing-1u)/spacing;
    if (f.fogGrid.z == 64) dims.z = 64u;
    return dims;
}
public uint probeCount(WorldPush f) {
    uint3 d = probeGrid(f);
    return d.x * d.y * d.z;
}
// The two raw history banks retain independent scene-linear radiance channels.
public struct ProbeSample {
    public float4 direct; // RGB and effective sample count (zero = unreachable)
    public float4 bounce; // RGB and axial depth of the primary surface in metres
};
public uint64_t probeAddress(WorldPush f, uint bank) {
    return prefixAddress(f) + uint64_t(cellCount(f)) * 32u
        + uint64_t(bank * probeCount(f)) * 32u;
}
public uint64_t filteredAddress(WorldPush f) { return probeAddress(f, 2u); }
public bool remixGrid(WorldPush f) { return f.fogGrid.z == 64; }
public uint3 reservoirGrid(WorldPush f) { return uint3((uint2(f.fogGrid.xy)+3u)/4u,128u); }
public uint64_t reservoirAddress(WorldPush f, uint bank) {
    uint3 dims = reservoirGrid(f);
    return filteredAddress(f) + uint64_t(probeCount(f))*16u
        + uint64_t(bank*dims.x*dims.y*dims.z)*16u;
}
public uint64_t boundsAddress(WorldPush f) { return reservoirAddress(f,remixGrid(f) ? 2u : 0u); }
// Fixed camera rays for visibility, integration and probe columns. The primary
// image remains jittered for DLSS and is used separately for pixel coverage.
public uint64_t coarseDepthAddress(WorldPush f) { return boundsAddress(f) + uint64_t(columnCount(f))*4u; }
public uint64_t fineDepthAddress(WorldPush f) { return coarseDepthAddress(f) + uint64_t(columnCount(f))*4u; }
public uint64_t probeDepthAddress(WorldPush f) { return fineDepthAddress(f) + uint64_t(columnCount(f))*16u; }
public uint64_t fogDepthAddress(WorldPush f) {
    uint2 dims = probeGrid(f).xy;
    return probeDepthAddress(f) + uint64_t(dims.x*dims.y)*4u;
}

// One optional glass layer per render pixel. RGB565 stores the accumulated
// straight-through filter. The high half stores axial depth at the first pane.
public uint64_t paneAddress(WorldPush f, uint2 size) {
    return fogDepthAddress(f) + uint64_t(size.x*size.y)*4u;
}
public uint packPane(float depth, float3 tint) {
    uint3 q = uint3(round(saturate(tint)*float3(31,63,31)));
    return (f32tof16(max(depth,0.0001))<<16u) | q.x | (q.y<<5u) | (q.z<<11u);
}
public float3 unpackPane(uint pane) {
    return float3(pane&31u,(pane>>5u)&63u,(pane>>11u)&31u) / float3(31,63,31);
}

// Only stochastic sub-cell samples may use a nearest primary depth.
public float sampledDepth(WorldPush f, float2 uv) {
    uint2 size;
    outImage.GetDimensions(size.x,size.y);
    int2 pixel = clamp(int2(floor(uv*float2(size)-f.jitter)), int2(0), int2(size)-1);
    return ConstPtr<float>(fogDepthAddress(f))[uint(pixel.y)*size.x+uint(pixel.x)];
}

// Quadratic froxel depth and its inverse follow dxvk-remix froxel.slangh.
public float gridNear(WorldPush f) {
    return 1.0 / mul(f.invViewProj,float4(0,0,1,1)).w;
}
public float sliceDepth(WorldPush f, float u, float range) {
    if (remixGrid(f)) return depthSliceToViewZ(1u,2.0,range,gridNear(f),u,false);
    return range*u*(0.25+0.75*u);
}
public float sliceIndex(WorldPush f, float depth, float range, int slices) {
    if (remixGrid(f)) {
        return viewZToDepthSlice(uint(slices),2.0,range,gridNear(f),depth,false);
    }
    float x = saturate(depth / range);
    return float(slices) * (2.0 * x / (0.25 + sqrt(0.0625 + 3.0 * x)));
}

// Solve inverseProjection * clip at homogeneous world w=1, with clip.w fixed
// to the requested view depth. Works with off-axis projections and camera bob.
public float3 volumePosition(WorldPush f, float2 uv, float depth) {
    float4 base = mul(f.invViewProj, float4((uv * 2.0 - 1.0) * depth, 0.0, depth));
    float4 dz = mul(f.invViewProj, float4(0.0, 0.0, 1.0, 0.0));
    return f.camOffset + base.xyz + dz.xyz * ((1.0 - base.w) / dz.w);
}

public uint packVisibility(float3 v) {
    uint3 q = uint3(round(sqrt(saturate(v * 0.25)) * 1023.0));
    return 0x80000000u | q.x | (q.y << 10u) | (q.z << 20u);
}
public float3 unpackVisibility(uint word) {
    float3 q = float3(uint3(word, word >> 10u, word >> 20u) & 1023u) / 1023.0;
    return 4.0 * q * q;
}

public uint visibleSlices(WorldPush f, uint column) {
    float depth = ConstPtr<float>(boundsAddress(f))[column];
    return min(uint(f.fogGrid.z), uint(ceil(sliceIndex(f,depth, f.fogOptions.y, f.fogGrid.z))) + 1u);
}

// Integral of exp(-sigma*s) over an interval, divided by interval length.
// Its series avoids cancellation in nearly transparent channels.
public float pathAverage(float tau) {
    return tau < 0.01 ? 1.0 - tau * (0.5 - tau / 6.0) : (1.0 - exp(-tau)) / tau;
}
public float3 pathAverage3(float3 tau) {
    return float3(pathAverage(tau.x), pathAverage(tau.y), pathAverage(tau.z));
}
