import world_common;
import world_core;
import volume_grid;
import volume_transport;
import bindings;
import lighting;
import trace;
import math;
import sky;
import medium;

// Four power-weighted rectangle proposals share one visibility ray. A particle
// receives light from all directions; only a surface receiver has a cosine term.
float3 rectangleLight(WorldPush f, float3 pos, float3 axis, bool surface, inout uint seed) {
    if (f.lightCount == 0u || pc.lightBufAddr == 0 || f.risCandidates == 0u) return float3(0.0);
    LightGridCell cell;
    int3 coord;
    bool hasCell = findLightGridCell(pos, cell, coord) && pc.lightLocalAliasAddr != 0;
    float weightSum = 0.0;
    float3 chosen = float3(0.0), chosenDir = float3(0,1,0);
    float chosenDistance = 0.0;
    for (uint i = 0u; i < 4u; ++i) {
        uint id;
        selectLightGridLight(cell, hasCell && i < 3u, seed, id);
        Light light = ConstPtr<Light>(pc.lightBufAddr)[id];
        float u = 2.0 * rndf(seed) - 1.0;
        float v = 2.0 * rndf(seed) - 1.0;
        float3 delta = light.pos + f.lightRebase.xyz + u * lightHalfU(light) + v * lightHalfV(light) - pos;
        float dist2 = dot(delta,delta);
        if (dist2 <= 4.0 * SURF_BIAS * SURF_BIAS) continue;
        float dist = sqrt(dist2);
        float3 wi = delta / dist;
        float angular = surface ? saturate(dot(axis, wi)) * INV_PI : hg(dot(axis,wi), f.fogOptions.z);
        float3 le = lightRadiance(light);
        float3 value = le * (lightArea(light) * saturate(dot(lightGeometricNormal(light), -wi)) * angular / dist2);
        float energy = luminance(value);
        if (energy <= 0.0) continue;
        float weight = energy / max(1e-20, proposalPdf(light, le, cell, coord, hasCell ? 0.75 : 0.0));
        weightSum += weight;
        if (rndf(seed) * weightSum < weight) {
            chosen = value / energy;
            chosenDir = wi;
            chosenDistance = dist;
        }
    }
    if (chosenDistance <= 0.0) return float3(0.0);
    VisibilityResult vis = visibility(pos, chosenDir, chosenDistance - SURF_BIAS);
    float3 tr = vis.transmittance * exp(-f.fogOptions.x * chosenDistance);
    if ((f.flags & 1u) != 0u) {
        float waterDistance = vis.waterHitT > 0.0 ? min(vis.waterHitT, chosenDistance) : chosenDistance;
        tr *= exp(-waterExtinction(f.waterParams.xyz) * waterDistance);
    }
    return chosen * tr * (weightSum * 0.25);
}

float3 phaseDirection(float3 axis, float g, inout uint seed) {
    float u = rndf(seed);
    float mu = 2.0 * u - 1.0;
    if (g > 0.001) {
        float k = (1.0 - g*g) / (1.0 - g + 2.0*g*u);
        mu = clamp((1.0 + g*g - k*k) / (2.0*g), -1.0, 1.0);
    }
    float phi = 6.2831853 * rndf(seed);
    float3 t = normalize(cross(abs(axis.y) < 0.95 ? float3(0,1,0) : float3(1,0,0), axis));
    return mu * axis + sqrt(max(0.0, 1.0-mu*mu)) * (cos(phi)*t + sin(phi)*cross(axis,t));
}

float3 bounceSky(WorldPush f, SkyState sky, float3 pos, float3 n, float3 axis,
                 float angle, float lux, float4 artist) {
    if (lux * artist.w <= 0.0 || axis.y < horizonZenithCos(sky.viewerRadiusKm) - sin(angle)) return float3(0.0);
    float3 wi = (f.flags & 1u) != 0u ? -refract(-axis, float3(0,1,0), 1.0/WATER_IOR) : axis;
    float cosine = saturate(dot(n, wi));
    if (cosine <= 0.0) return float3(0.0);
    float3 spectrum = bt709ToAcesCg(artist.rgb * transmittanceToSpace(transmittanceLut, sky.viewerRadiusKm, axis, angle));
    return spectrum * (lux * artist.w * cosine * INV_PI) * sampleLight(f, pos, axis, 0.5, angle);
}

float3 diffuseBounce(WorldPush f, float3 pos, float3 viewRay, inout uint seed) {
    // Sample in proportion to HG; the phase cancels against the direction PDF.
    float3 wi = phaseDirection(viewRay, f.fogOptions.z, seed);
    traceGuide(CULL_SECONDARY, pos, RAY_TMIN, wi, f.fogOptions.y, 0.1, 0.0);
    if (payload.hitT < 0.0 || payloadMaterial() != MATERIAL_OPAQUE) return float3(0.0);
    float dist = payload.hitT;
    float3 n = payloadNormal();
    if (dot(n, -wi) <= 0.0) return float3(0.0);
    float3 albedo = saturate(payloadAlbedo()) * (1.0 - saturate(payloadMetalness()));
    float3 hit = pos + dist * wi + n * SURF_BIAS;
    SkyState sky = skyState(f);
    float3 light = bounceSky(f, sky, hit, n, sky.sunDir, sky.sunAngularRadius, sky.sunIlluminance, f.fogSun)
                 + bounceSky(f, sky, hit, n, sky.moonDir, sky.moonAngularRadius, sky.moonIlluminance, f.fogMoon);
    if (f.fogLighting.x > 0.0) light += f.fogLighting.x * rectangleLight(f, hit, n, true, seed);
    float3 sigma = float3(f.fogOptions.x);
    if ((f.flags & 1u) != 0u) sigma += waterExtinction(f.waterParams.xyz);
    return albedo * light * exp(-dist * sigma);
}

// Reject probes behind the first primary surface along their own sampling ray.
bool reachable(WorldPush f, float2 uv, float axial) {
    uint2 size;
    outImage.GetDimensions(size.x,size.y);
    int2 pixel = clamp(int2(floor(uv*float2(size)-f.jitter)), int2(0), int2(size)-1);
    float first = ConstPtr<float>(fogDepthAddress(f))[uint(pixel.y)*size.x+uint(pixel.x)];
    return axial <= first;
}

[shader("raygeneration")]
void main() {
    worldPush = ConstPtr<WorldPush>(pc.worldPushAddr)[0];
    WorldPush f = worldPush;
    uint3 dims = probeGrid(f);
    uint2 launch = DispatchRaysIndex().xy;
    uint3 cell = uint3(launch.x, launch.y % dims.y, launch.y / dims.y);
    uint idx = (cell.z * dims.y + cell.y) * dims.x + cell.x;
    uint seed = mixBits(idx + f.frameIndex * 747796405u) | 1u;
    float3 uvw = (float3(cell) + 0.5) / float3(dims);
    float z = sliceDepth(uvw.z, f.fogOptions.y);
    float3 center = volumePosition(f, uvw.xy, z);
    float3 jitter = float3(rndf(seed), rndf(seed), rndf(seed)) - 0.5;
    float3 sampleCoord = uvw + 0.65 * jitter / float3(dims);
    float sampleDepth = sliceDepth(sampleCoord.z, f.fogOptions.y);
    DevicePtr<float4> dst = DevicePtr<float4>(probeAddress(f,uint(f.fogGrid.w)));
    if (!reachable(f,uvw.xy,z)) {
        dst[idx] = float4(0.0);
        return;
    }
    if (!reachable(f,sampleCoord.xy,sampleDepth)) {
        sampleCoord = uvw;
        sampleDepth = z;
    }
    float3 pos = volumePosition(f, sampleCoord.xy, sampleDepth);
    float3 origin, dir;
    worldCameraRay(f, sampleCoord.xy * 2.0 - 1.0, origin, dir);
    float3 value = float3(0.0);
    if (f.fogLighting.x > 0.0) value += f.fogLighting.x * rectangleLight(f, pos, dir, false, seed);
    if (f.fogLighting.y > 0.0) value += f.fogLighting.y * diffuseBounce(f, pos, dir, seed);
    float4 clip = mul(f.prevViewProj, float4(center - f.camOffset + f.camDelta, 1.0));
    if (f.fogTemporal.x > 0.0 && f.fogLighting.w > 0.0 && clip.w > 0.0 && clip.w < f.fogOptions.y) {
        float3 prev = float3(0.5 + 0.5*clip.xy/clip.w, sliceIndex(clip.w,f.fogOptions.y,f.fogGrid.z)/float(f.fogGrid.z));
        if (all(prev >= 0.0) && all(prev <= 1.0)) {
            float3 p = clamp(prev*float3(dims)-0.5,float3(0.0),float3(dims-1u));
            uint3 base = uint3(floor(p));
            float3 fraction = frac(p);
            float4 old = float4(0.0);
            ConstPtr<float4> history = ConstPtr<float4>(probeAddress(f,1u-uint(f.fogGrid.w)));
            [unroll] for (uint i=0u; i<8u; ++i) {
                uint3 off = uint3(i&1u,(i>>1u)&1u,i>>2u);
                uint3 at = min(base+off,dims-1u);
                float3 k = lerp(1.0-fraction,fraction,float3(off));
                old += k.x*k.y*k.z * history[(at.z*dims.y+at.y)*dims.x+at.x];
            }
            if (old.w > 0.5) value = lerp(value, old.rgb/old.w, old.w*f.fogTemporal.x / (1.0 + 0.3*length(p-float3(cell))));
        }
    }
    dst[idx] = float4(value, 1.0);
}
