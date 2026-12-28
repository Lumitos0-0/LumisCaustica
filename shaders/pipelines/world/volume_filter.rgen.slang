import bindings;
import volume_grid;
import world_common;

import world_core;
import trace;

// Six short segments delimit the reachable neighbourhood, independent of
// the number of Gaussian taps. Stop at solid walls and medium boundaries.
int reachable(WorldPush f, float3 pos, int3 cell, int3 stepDir, int3 dims, int radius) {
    int extent = radius;
    int3 endCell = cell + stepDir*extent;
    if (any(endCell < int3(0)) || any(endCell >= dims)) {
        --extent;
        endCell = cell + stepDir*extent;
        if (extent == 0 || any(endCell < int3(0)) || any(endCell >= dims)) return 0;
    }
    float3 uvw = (float3(endCell)+0.5)/float3(dims);
    float3 delta = volumePosition(f,uvw.xy,sliceDepth(f,uvw.z,f.fogOptions.y)) - pos;
    float dist = length(delta);
    if (dist <= RAY_TMIN) return extent;
    Payload hit = makeRadiancePayload(PAYLOAD_DISTANCE_QUERY,0u);
    TraceRay(topLevelAS,RAY_FLAG_NONE,CULL_SECONDARY,SBT_RADIANCE,SBT_STRIDE_BUCKET,
             MISS_GUIDE,makeRay(pos,RAY_TMIN,delta/dist,dist),hit);
    if (hit.hitT < 0.0) return extent;
    if (extent == 1) return 0;
    float3 mid = (float3(cell+stepDir)+0.5)/float3(dims);
    float3 next = volumePosition(f,mid.xy,sliceDepth(f,mid.z,f.fogOptions.y));
    return length(next-pos) < hit.hitT ? 1 : 0;
}

// Filter accumulated radiance in the participating medium, before integration.
// Each output has a single writer. Only the raw banks feed temporal history.
[shader("raygeneration")]
void main() {
    WorldPush f = ConstPtr<WorldPush>(pc.worldPushAddr)[0];
    uint3 dims = probeGrid(f);
    uint2 launch = DispatchRaysIndex().xy;
    int3 cell = int3(launch.x,launch.y%dims.y,launch.y/dims.y);
    uint idx = (uint(cell.z)*dims.y+uint(cell.y))*dims.x+uint(cell.x);
    ConstPtr<ProbeSample> src = ConstPtr<ProbeSample>(probeAddress(f,uint(f.fogGrid.w)));
    DevicePtr<float4> dst = DevicePtr<float4>(filteredAddress(f));
    ProbeSample center = src[idx];
    if (center.direct.w <= 0.0) {
        dst[idx] = float4(0.0);
        return;
    }
    float2 sigma = f.fogFilter.xy;
    if (f.fogLighting.x <= 0.0) sigma.x = 0.0;
    bool water = (f.flags & 1u) != 0u;
    if (!water && f.fogLighting.y <= 0.0) sigma.y = 0.0;
    float3 direct = center.direct.rgb, bounce = center.bounce.rgb;
    float2 total = float2(1.0);
    if (any(sigma > 0.0)) {
        float2 k[3];
        k[0] = float2(1.0);
        k[1] = exp(-0.5/max(sigma*sigma,float2(0.0001)));
        k[2] = k[1]*k[1]*k[1]*k[1];
        int radius = max(sigma.x,sigma.y) > 0.65 ? 2 : 1;
        float3 uvw = (float3(cell)+0.5)/float3(dims);
        float depth = sliceDepth(f,uvw.z,f.fogOptions.y);
        float3 pos = volumePosition(f,uvw.xy,depth);
        int3 lo = int3(-radius), hi = int3(radius);
        if (remixGrid(f) || f.fogGrid.z >= 72) {
            for (int axis=0; axis<3; ++axis) {
                int3 stepDir = int3(0);
                stepDir[axis] = 1;
                lo[axis] = -reachable(f,pos,cell,-stepDir,int3(dims),radius);
                hi[axis] = reachable(f,pos,cell,stepDir,int3(dims),radius);
            }
        }
        float tolerance = max(0.15,0.06*center.bounce.w);
        float nearSurface = 1.0-smoothstep(0.0,4.0*tolerance,center.bounce.w-depth);
        for (int z=lo.z; z<=hi.z; ++z) {
            for (int y=lo.y; y<=hi.y; ++y) {
                for (int x=lo.x; x<=hi.x; ++x) {
                    int3 off = int3(x,y,z);
                    int3 at = cell+off;
                    if (all(off == int3(0)) || any(at < int3(0)) || any(at >= int3(dims))) continue;
                    ProbeSample tap = src[(uint(at.z)*dims.y+uint(at.y))*dims.x+uint(at.x)];
                    if (tap.direct.w <= 0.0) continue;
                    float discontinuity = abs(tap.bounce.w-center.bounce.w);
                    float guide = 1.0-nearSurface*smoothstep(tolerance,2.0*tolerance,discontinuity);
                    float2 weight = guide*k[abs(x)]*k[abs(y)]*k[abs(z)];
                    direct += weight.x*tap.direct.rgb;
                    bounce += weight.y*tap.bounce.rgb;
                    total += weight;
                }
            }
        }
    }
    float gain = water ? 1.0 : f.fogLighting.y;
    dst[idx] = float4(f.fogLighting.x*direct/total.x + gain*bounce/total.y,1.0);
}
