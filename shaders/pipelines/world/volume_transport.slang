module volume_transport;

import world_common;
import world_core;
import bindings;
import trace;
import sky;
import water;
import medium;
import volume_grid;

public uint mixBits(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    return x ^ (x >> 16u);
}

public float randomShift(uint x) { return float(mixBits(x) >> 8u) * (1.0 / 16777216.0); }

public float3 directionOnDisc(float3 axis, float angle, float2 u) {
    float3 side = normalize(cross(abs(axis.y) < 0.95 ? float3(0,1,0) : float3(1,0,0), axis));
    float azimuth = 6.2831853 * u.y;
    return normalize(axis + tan(angle) * sqrt(u.x)
            * (cos(azimuth) * side + sin(azimuth) * cross(axis, side)));
}

public float3 sampleLight(WorldPush f, float3 pos, float3 light, float footprint, float angularRadius) {
    if ((f.flags & 1u) == 0u) return visibility(pos, light, 10000.0).transmittance;
    if (light.y <= 0.0) return float3(0.0);
    // Follow the submerged leg to the actual fluid surface. The second leg is in air.
    float3 throughWater = -refract(-light, float3(0.0, 1.0, 0.0), 1.0 / WATER_IOR);
    Payload hit = makeRadiancePayload(PAYLOAD_WATER_INTERFACE_QUERY, 0u);
    TraceRay(topLevelAS, RAY_FLAG_NONE, CULL_SECONDARY, SBT_RADIANCE, SBT_STRIDE_BUCKET,
            MISS_GUIDE, makeRay(pos, RAY_TMIN, throughWater, 512.0), hit);
    if (hit.hitT < 0.0 || hit.flags != MATERIAL_WATER) return float3(0.0);
    float3 n = unpackNormal(hit);
    float cosI = saturate(dot(light, n));
    if (cosI <= 0.0) return float3(0.0);
    float3 exitPos = pos + hit.hitT * throughWater;
    float3 skyVisibility = visibility(exitPos + n * SURF_BIAS, light, 10000.0).transmittance;
    if (!any(skyVisibility > 0.0)) return float3(0.0);
    float focus = 1.0;
    if ((f.flags & 16u) != 0u && f.fogTemporal.y > 0.0 && n.y > 0.5) {
        float h = hit.hitT * throughWater.y;
        float waveFootprint = max(footprint, hit.hitT * tan(angularRadius));
        focus = lerp(1.0, waveFocus(exitPos.xz + f.waterAnchor.xy, f.waterParams.w,
                                   light, h, waveFootprint), f.fogTemporal.y);
    }
    float f0 = ((WATER_IOR - 1.0) / (WATER_IOR + 1.0));
    float transmission = (1.0 - f0 * f0) * (1.0 - pow(1.0 - cosI, 5.0));
    float3 sigma = fogWaterExtinction(f) + (remixGrid(f) ? 0.0 : f.fogOptions.x);
    return min(float3(4.0), skyVisibility * exp(-sigma * hit.hitT) * (transmission * focus));
}

