import world_common;
import world_core;
import volume_grid;
import volume_transport;
import volume_resampling;
import bindings;
import lighting;
import trace;
import math;
import sky;
import medium;

// The preset controls the number of power-weighted proposals per visibility ray. A particle
// receives light from all directions; only a surface receiver has a cosine term.
float3 rectangleLight(WorldPush f, float3 pos, float3 axis, bool surface, inout uint seed) {
    if (f.lightCount == 0u || pc.lightBufAddr == 0 || f.risCandidates == 0u) return float3(0.0);
    LightGridCell cell;
    int3 coord;
    bool hasCell = findLightGridCell(pos, cell, coord) && pc.lightLocalAliasAddr != 0;
    float weightSum = 0.0;
    float3 chosen = float3(0.0), chosenDir = float3(0,1,0);
    float chosenDistance = 0.0;
    uint count = (remixGrid(f) || f.fogGrid.z >= 72) ? 32u : (f.fogGrid.z >= 56 ? 12u : 4u);
    for (uint i = 0u; i < count; ++i) {
        uint id;
        selectLightGridLight(cell, hasCell && (i & 3u) != 3u, seed, id);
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
    VisibilityResult vis = volumeVisibility(pos, chosenDir, chosenDistance - SURF_BIAS);
    float3 tr = vis.transmittance * exp(-f.fogOptions.x * chosenDistance);
    if ((f.flags & 1u) != 0u) {
        float waterDistance = vis.waterHitT > 0.0 ? min(vis.waterHitT, chosenDistance) : chosenDistance;
        tr *= exp(-fogWaterExtinction(f) * waterDistance);
    }
    return chosen * tr * (weightSum / float(count));
}

float3 phaseDirection(float3 axis, float g, float2 xi) {
    float u = xi.x;
    float mu = 2.0 * u - 1.0;
    if (abs(g) > 0.001) {
        float k = (1.0 - g*g) / (1.0 - g + 2.0*g*u);
        mu = clamp((1.0 + g*g - k*k) / (2.0*g), -1.0, 1.0);
    }
    float phi = 6.2831853 * xi.y;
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

float3 diffuseBounce(WorldPush f, float3 pos, float3 viewRay, float2 xi, inout uint seed) {
    // Sample in proportion to HG; the phase cancels against the direction PDF.
    float3 wi = phaseDirection(viewRay, f.fogOptions.z, xi);
    float3 paneTint;
    float pane;
    Payload surfaceHit = traceVolumePath(CULL_SECONDARY,PAYLOAD_VOLUME_GUIDE,pos,wi,
                                         RAY_TMIN,f.fogOptions.y,paneTint,pane);
    if (surfaceHit.hitT < 0.0 || (surfaceHit.flags & PAYLOAD_MATERIAL_MASK) != MATERIAL_OPAQUE)
        return float3(0.0);
    float dist = surfaceHit.hitT;
    float3 n = unpackNormal(surfaceHit);
    if (dot(n, -wi) <= 0.0) return float3(0.0);
    float3 albedo = saturate(unpackAlbedo(surfaceHit)) * (1.0 - saturate(unpackHalf2(surfaceHit.roughMetal).y));
    float3 hit = pos + dist * wi + n * SURF_BIAS;
    SkyState sky = skyState(f);
    float3 light = bounceSky(f, sky, hit, n, sky.sunDir, sky.sunAngularRadius, sky.sunIlluminance, f.fogSun)
                 + bounceSky(f, sky, hit, n, sky.moonDir, sky.moonAngularRadius, sky.moonIlluminance, f.fogMoon);
    if (f.fogLighting.x > 0.0) light += f.fogLighting.x * rectangleLight(f, hit, n, true, seed);
    float3 sigma = float3(f.fogOptions.x);
    if ((f.flags & 1u) != 0u) sigma = fogWaterExtinction(f) + f.fogOptions.x;
    return paneTint * albedo * light * exp(-dist * sigma);
}

// Sample the visible sky inside Snell's window in water solid angle.
// The sky LUT excludes the discs. The same two-leg visibility test as
// direct lighting keeps a submerged cave dark beneath a solid ceiling.
float3 waterSky(WorldPush f, float3 pos, float3 view, uint idx) {
    float t = float(f.frameIndex & 4095u);
    float2 xi = frac(float2(randomShift(idx+317u),randomShift(idx+359u))
                   + t*float2(0.75487767,0.56984029));
    float minCos = sqrt(1.0-1.0/(WATER_IOR*WATER_IOR));
    float mu = lerp(minCos,1.0,xi.x);
    float phi = xi.y * 6.2831853;
    float2 xz = sqrt(max(0.0,1.0-mu*mu))*float2(cos(phi),sin(phi));
    float3 wi = float3(xz.x,mu,xz.y);
    float3 air = -refract(-wi,float3(0,1,0),WATER_IOR);
    if (air.y <= 0.0) return float3(0.0);
    float3 tr = sampleLight(f,pos,air,4.0,0.0);
    if (!any(tr > 0.0)) return float3(0.0);
    SkyState sky = skyState(f);
    float2 sunUv = skyViewLutUv(sky.viewerRadiusKm,air.y,lightViewCosine(air,sky.sunDir),SKY_VIEW_BODY_SUN);
    float2 moonUv = skyViewLutUv(sky.viewerRadiusKm,air.y,lightViewCosine(air,sky.moonDir),SKY_VIEW_BODY_MOON);
    float3 dome = skyViewLut.SampleLevel(sunUv,0.0).rgb * f.fogSun.rgb * f.fogSun.w
                + skyViewLut.SampleLevel(moonUv,0.0).rgb * f.fogMoon.rgb * f.fogMoon.w;
    return tr * bt709ToAcesCg(max(dome,float3(0.0)))
         * (hg(dot(view,wi),f.fogOptions.z) * 6.2831853*(1.0-minCos));
}

float3 limitRadiance(float3 value, float limit) {
    float energy = luminance(value);
    if (limit > 0.0 && energy > limit) value *= limit / energy;
    return value;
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
    float z = sliceDepth(f,uvw.z, f.fogOptions.y);
    float3 center = volumePosition(f, uvw.xy, z);
    float3 jitter = float3(rndf(seed), rndf(seed), rndf(seed)) - 0.5;
    float3 sampleCoord = uvw + 0.65 * jitter / float3(dims);
    float sampleDepth = sliceDepth(f,sampleCoord.z, f.fogOptions.y);
    DevicePtr<ProbeSample> dst = DevicePtr<ProbeSample>(probeAddress(f,uint(f.fogGrid.w)));
    ProbeSample result;
    result.direct = float4(0.0);
    result.bounce = float4(0.0);
    float first = ConstPtr<float>(probeDepthAddress(f))[cell.y*dims.x+cell.x];
    if (first < z) {
        dst[idx] = result;
        return;
    }
    if (sampledDepth(f,sampleCoord.xy) < sampleDepth) {
        sampleCoord = uvw;
        sampleDepth = z;
    }
    float3 pos = volumePosition(f, sampleCoord.xy, sampleDepth);
    float3 origin, dir;
    worldCameraRay(f, sampleCoord.xy * 2.0 - 1.0, origin, dir);
    float width = sliceDepth(f,(float(cell.z)+1.0)/float(dims.z),f.fogOptions.y)
                - sliceDepth(f,float(cell.z)/float(dims.z),f.fogOptions.y);
    // Reproject the receiver as well as the scattering point. A change of
    // surface at an edge invalidates bright history from the other side.
    float3 receiver = volumePosition(f,uvw.xy,first);
    float receiverZ = mul(f.prevViewProj,float4(receiver-f.camOffset+f.camDelta,1.0)).w;
    float guideScale = max(0.1,max(0.04*first,0.5*width));
    float3 direct = float3(0.0), bounce = float3(0.0);
    if (f.fogLighting.x > 0.0) {
        if (remixGrid(f)) direct = shadeVolumeChoice(f,pos,dir,sampleCoord,seed);
        else direct = rectangleLight(f,pos,dir,false,seed);
        direct = limitRadiance(direct,f.fogFilter.w);
    }
    if (f.fogLighting.y > 0.0) {
        float2 xi = float2(rndf(seed),rndf(seed));
        if (remixGrid(f)) {
            // Scrambled, stratified HG directions reduce the chance that both
            // paths inspect the same bright patch or miss the same window.
            float t = float(f.frameIndex & 4095u);
            xi = frac(float2(randomShift(idx),randomShift(idx+0x632be59bu))
                    + t*float2(0.75487767,0.56984029));
            xi.x *= 0.5;
            bounce = 0.5*limitRadiance(diffuseBounce(f,pos,dir,xi,seed),f.fogFilter.w);
            bounce += 0.5*limitRadiance(diffuseBounce(f,pos,dir,frac(xi+0.5),seed),f.fogFilter.w);
        } else bounce = limitRadiance(diffuseBounce(f,pos,dir,xi,seed),f.fogFilter.w);
    }
    if ((f.flags & 1u) != 0u) {
        // Sky is incident radiance, independent of the diffuse bounce gain.
        bounce = f.fogLighting.y*bounce + limitRadiance(waterSky(f,pos,dir,idx),f.fogFilter.w);
    }
    float age = 1.0;
    float4 clip = mul(f.prevViewProj,float4(center-f.camOffset+f.camDelta,1.0));
    if (f.fogLighting.w > 0.0 && f.fogFilter.z > 1.0 && clip.w > 0.0 && clip.w < f.fogOptions.y) {
        float3 prev = float3(0.5+0.5*clip.xy/clip.w,sliceIndex(f,clip.w,f.fogOptions.y,f.fogGrid.z)/float(f.fogGrid.z));
        float3 p = prev*float3(dims)-0.5;
        if (all(p >= -0.001) && all(p <= float3(dims-1u)+0.001)) {
            p = clamp(p,float3(0.0),float3(dims-1u));
            uint3 base = uint3(floor(p));
            float3 fraction = frac(p);
            float support = 0.0, oldAge = 0.0;
            float3 oldDirect = float3(0.0), oldBounce = float3(0.0);
            ConstPtr<ProbeSample> history = ConstPtr<ProbeSample>(probeAddress(f,1u-uint(f.fogGrid.w)));
            [unroll] for (uint i=0u; i<8u; ++i) {
                uint3 off = uint3(i&1u,(i>>1u)&1u,i>>2u);
                uint3 at = min(base+off,dims-1u);
                float3 k = lerp(1.0-fraction,fraction,float3(off));
                ProbeSample tap = history[(at.z*dims.y+at.y)*dims.x+at.x];
                if (tap.direct.w <= 0.0) continue;
                float weight = k.x*k.y*k.z*(1.0-smoothstep(0.25,1.5,abs(tap.bounce.w-receiverZ)/guideScale));
                oldDirect += weight*tap.direct.rgb;
                oldBounce += weight*tap.bounce.rgb;
                oldAge += weight*tap.direct.w;
                support += weight;
            }
            if (support > 0.5) {
                // Fast motion, disocclusion and dynamic water limit temporal lag.
                float cap = min(f.fogFilter.z,(f.flags & 1u) != 0u ? 24.0 : f.fogFilter.z);
                cap = 1.0 + (cap-1.0)/(1.0+2.0*length(p-float3(cell)));
                age = min(cap,1.0+oldAge);
                float w = 1.0-1.0/age;
                direct = lerp(direct,oldDirect/support,w);
                bounce = lerp(bounce,oldBounce/support,w);
            }
        }
    }
    result.direct = float4(direct,age);
    result.bounce = float4(bounce,first);
    dst[idx] = result;
}
