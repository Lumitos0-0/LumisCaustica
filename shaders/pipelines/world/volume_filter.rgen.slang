import bindings;
import volume_grid;
import world_common;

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
    if (f.fogLighting.y <= 0.0) sigma.y = 0.0;
    float3 direct = center.direct.rgb, bounce = center.bounce.rgb;
    float2 total = float2(1.0);
    if (any(sigma > 0.0)) {
        float2 k[3];
        k[0] = float2(1.0);
        k[1] = exp(-0.5/max(sigma*sigma,float2(0.0001)));
        k[2] = k[1]*k[1]*k[1]*k[1];
        int radius = max(sigma.x,sigma.y) > 0.65 ? 2 : 1;
        for (int z=-radius; z<=radius; ++z) {
            for (int y=-radius; y<=radius; ++y) {
                for (int x=-radius; x<=radius; ++x) {
                    int3 off = int3(x,y,z);
                    int3 at = cell+off;
                    if (all(off == int3(0)) || any(at < int3(0)) || any(at >= int3(dims))) continue;
                    ProbeSample tap = src[(uint(at.z)*dims.y+uint(at.y))*dims.x+uint(at.x)];
                    if (tap.direct.w <= 0.0) continue;
                    float guide = 1.0-smoothstep(0.35,1.75,abs(tap.bounce.w-center.bounce.w));
                    float2 weight = guide*k[abs(x)]*k[abs(y)]*k[abs(z)];
                    direct += weight.x*tap.direct.rgb;
                    bounce += weight.y*tap.bounce.rgb;
                    total += weight;
                }
            }
        }
    }
    dst[idx] = float4(f.fogLighting.x*direct/total.x + f.fogLighting.y*bounce/total.y,1.0);
}
