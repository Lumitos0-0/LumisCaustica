import world_common;
import volume_grid;
import bindings;
import medium;
import world_core;
import trace;

float4 tent(float2 f) {
    return float4((1.0-f.x)*(1.0-f.y), f.x*(1.0-f.y), (1.0-f.x)*f.y, f.x*f.y);
}

float4 layerValue(ConstPtr<float4> prefixes, uint base, uint4 c, float4 w) {
    return w.x * prefixes[base+c.x] + w.y * prefixes[base+c.y]
         + w.z * prefixes[base+c.z] + w.w * prefixes[base+c.w];
}

float4 resolveSegment(WorldPush f, uint4 columns, float4 weights, float depth,
                      float nearDepth, float3 absorptionPerDepth) {
    uint n = uint(f.fogGrid.z) / 2u;
    if (depth <= nearDepth) return float4(0.0, 0.0, 0.0, 1.0);
    float range = f.fogOptions.y;
    uint i = min(uint(floor(sliceIndex(f,depth, range, int(n)))), n-1u);
    float a = max(nearDepth, sliceDepth(f,float(i) / float(n), range));
    float b = sliceDepth(f,float(i+1u) / float(n), range);
    float part = saturate((depth - a) / max(b-a, 0.00001));
    uint stride = 4u * columnCount(f);
    ConstPtr<float4> prefixes = ConstPtr<float4>(prefixAddress(f));
    float4 lo = float4(0.0);
    if (i > 0u) lo = layerValue(prefixes, (i-1u)*stride, columns, weights);
    float4 hi = layerValue(prefixes, i*stride, columns, weights);
    float3 tau = max(0.0, hi.a - lo.a) + absorptionPerDepth * max(0.0, b-a);
    float3 blend = part * pathAverage3(part * tau) / pathAverage3(tau);
    return float4(lerp(lo.rgb, hi.rgb, blend), exp(-lerp(lo.a, hi.a, part)));
}

float4 resolveThroughPane(WorldPush f, uint4 columns, float4 baseWeights, float4 ends, float depth,
                          float nearDepth, float3 absorption, uint pane) {
    float margin = max(0.05,0.04*depth);
    float4 support = 1.0-smoothstep(margin,3.0*margin,abs(ends-depth));
    float4 weights = baseWeights*support;
    float sum = dot(weights,float4(1.0));
    weights = lerp(baseWeights,weights/max(sum,0.0001),smoothstep(0.01,0.20,sum));
    float4 full = resolveSegment(f,columns,weights,depth,nearDepth,absorption);
    if (pane != 0u) {
        float first = f16tof32(pane>>16u);
        if (first < depth) {
            float3 front = resolveSegment(f,columns,weights,first,nearDepth,absorption).rgb;
            full.rgb = lerp(front,full.rgb,unpackPane(pane));
        }
    }
    return full;
}

[shader("raygeneration")]
void main() {
    WorldPush f = ConstPtr<WorldPush>(pc.worldPushAddr)[0];
    uint2 pixel = DispatchRaysIndex().xy;
    float2 uv = (float2(pixel) + 0.5) / float2(DispatchRaysDimensions().xy);
    uint2 grid = fineGrid(f), size;
    outImage.GetDimensions(size.x, size.y);
    float2 p = clamp(uv * float2(grid) - 0.5, float2(0.0), float2(grid - 1u));
    uint2 a = uint2(floor(p)), b = min(a+1u, grid-1u);
    uint4 columns = uint4(a.y*grid.x+a.x, a.y*grid.x+b.x, b.y*grid.x+a.x, b.y*grid.x+b.x);
    float4 weights = tent(frac(p));
    float2 q = clamp(uv * float2(size) - f.jitter - 0.5, float2(0.0), float2(size-1u));
    uint2 s = uint2(floor(q)), t = min(s+1u, size-1u);
    ConstPtr<float> depths = ConstPtr<float>(fogDepthAddress(f));
    float4 z = float4(depths[s.y*size.x+s.x], depths[s.y*size.x+t.x],
                      depths[t.y*size.x+s.x], depths[t.y*size.x+t.x]);
    ConstPtr<uint> panes = ConstPtr<uint>(paneAddress(f,size));
    uint4 glass = uint4(panes[s.y*size.x+s.x], panes[s.y*size.x+t.x],
                        panes[t.y*size.x+s.x], panes[t.y*size.x+t.x]);
    float4 coverage = tent(frac(q));
    float3 origin, dir;
    worldCameraRay(f, uv * 2.0 - 1.0, origin, dir);
    float nearDepth = mul(f.curViewProj, float4(origin - f.camOffset, 1.0)).w;
    float3 absorption = float3(0.0);
    if ((f.flags & 1u) != 0u) {
        absorption = fogWaterExtinction(f) / max(0.0001, mul(f.curViewProj, float4(dir, 0.0)).w);
    }
    float nearest = min(min(z.x,z.y), min(z.z,z.w));
    float farthest = max(max(z.x,z.y), max(z.z,z.w));
    // Prefer columns that reach the pixel's receiver. If every column
    // terminates early, their prefixes still contain visible foreground fog.
    float4 ends;
    [unroll] for (uint i=0u;i<4u;++i) {
        uint2 cell = uint2(columns[i]%grid.x,columns[i]/grid.x);
        ends[i] = firstDepth(f,(float2(cell)+0.5)/float2(grid));
    }
    float4 fog = float4(0.0);
    bool sameTint = all((glass & 65535u) == (glass.x & 65535u)) && (all(glass == 0u) || all(glass != 0u));
    if (sameTint && farthest-nearest <= max(0.04, 0.01*nearest)) {
        uint closest = (frac(q.x) >= 0.5 ? 1u : 0u) + (frac(q.y) >= 0.5 ? 2u : 0u);
        fog = resolveThroughPane(f, columns, weights, ends, dot(z,coverage), nearDepth, absorption,glass[closest]);
    } else if (f.fogLighting.z > 0.0) {
        // Disocclusion at display resolution: a cutout-aware primary ray resolves
        // which surface covers this pixel. Bounds guarantee prefixes through farthest.
        float axialScale = max(0.0001, mul(f.curViewProj, float4(dir,0.0)).w);
        float limit = max(RAY_TMIN, (farthest-nearDepth)/axialScale);
        float3 tint;
        float firstPane;
        Payload hit = traceVolumePath(CULL_PRIMARY,PAYLOAD_VOLUME_BOUNDARY,origin,dir,0.0,limit,tint,firstPane);
        uint pane = firstPane < 0.0 ? 0u : packPane(nearDepth+firstPane*axialScale,tint);
        float depth = hit.hitT < 0.0 ? farthest : min(farthest, nearDepth+hit.hitT*axialScale);
        fog = resolveThroughPane(f, columns, weights, ends, depth, nearDepth, absorption,pane);
    } else {
        // At a silhouette, mix the separately terminated rays by coverage.
        for (int j=0; j<4; ++j) {
            if (coverage[j] > 0.0) fog += coverage[j] * resolveThroughPane(f, columns, weights, ends, z[j], nearDepth, absorption,glass[j]);
        }
    }
    float4 scene = fogTarget[int2(pixel)];
    fogTarget[int2(pixel)] = float4(min(float3(HALF_MAX), scene.rgb * fog.a + fog.rgb * f.preExposure), scene.a);
}
