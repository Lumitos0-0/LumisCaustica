import world_common;
import bindings;
import volume_grid;
import medium;
import world_core;
import sky;
import volume_transport;

float phaseHG(float mu, float g) {
    float d = max(0.0001, 1.0 + g*g - 2.0*g*clamp(mu, -1.0, 1.0));
    return (1.0 - g*g) / (12.5663706 * d * sqrt(d));
}

float3 incident(WorldPush f, SkyState sky, float3 viewRay, float3 axis, float angle,
                float illuminance, float4 artist) {
    float3 spectrum = artist.rgb * artist.w * illuminance
            * transmittanceToSpace(transmittanceLut, sky.viewerRadiusKm, axis, angle);
    if ((f.flags & 1u) != 0u) axis = -refract(-axis, float3(0,1,0), 1.0 / WATER_IOR);
    return bt709ToAcesCg(spectrum) * phaseHG(dot(viewRay, axis), f.fogOptions.z);
}

struct Footprint {
    uint4 column;
    float4 weight;
};

Footprint footprintAt(float2 uv, uint2 grid) {
    float2 p = clamp(uv*float2(grid)-0.5, float2(0.0), float2(grid-1u));
    uint2 a = uint2(floor(p)), b = min(a+1u,grid-1u);
    float2 q = frac(p);
    Footprint fp;
    fp.column = uint4(a.y*grid.x+a.x, a.y*grid.x+b.x, b.y*grid.x+a.x, b.y*grid.x+b.x);
    fp.weight = float4((1-q.x)*(1-q.y), q.x*(1-q.y), (1-q.x)*q.y, q.x*q.y);
    return fp;
}

float4 probeLayer(ConstPtr<float4> probes, Footprint fp, uint base) {
    return fp.weight.x*probes[base+fp.column.x] + fp.weight.y*probes[base+fp.column.y]
         + fp.weight.z*probes[base+fp.column.z] + fp.weight.w*probes[base+fp.column.w];
}

struct DiscField {
    float3 average;
    float3 minimum;
    float3 maximum;
};

DiscField emptyField() {
    DiscField d;
    d.average = float3(0.0);
    d.minimum = float3(4.0);
    d.maximum = float3(0.0);
    return d;
}

void addTap(inout DiscField d, uint packed, float weight) {
    float3 v = unpackVisibility(packed);
    d.average += weight*v;
    d.minimum = min(d.minimum,v);
    d.maximum = max(d.maximum,v);
}

float3 resolveDisc(WorldPush f, DiscField d, float invWeight, float3 axis, float radius,
                   float3 nearPos, float3 farPos, float startDepth, float endDepth,
                   float3 pixelDx, float3 pixelDy, float rotation) {
    float3 mean = d.average*invWeight;
    float3 spread = d.maximum-d.minimum;
    float blend = f.fogLighting.z*smoothstep(0.16,0.62,max(spread.x,max(spread.y,spread.z)));
    if (blend <= 0.0) return mean;

    // Integrate the angular area of the fine cell as well as its depth. The
    // pattern is symmetric and changes orientation by slice, never by frame.
    uint taps = (remixGrid(f) || f.fogGrid.z >= 72) ? 4u : (f.fogGrid.z >= 56 ? 2u : 1u);
    float3 resolved = float3(0.0);
    float angle = 6.2831853*rotation;
    float2 basis = float2(cos(angle),sin(angle));
    for (uint j=0u; j<taps; ++j) {
        float u = (float(j)+0.5)/float(taps);
        float depth = lerp(startDepth,endDepth,u);
        float2 offset = float2(0.0);
        if (taps > 1u) {
            // +/- pairs share a radius; the second pair samples the other axis.
            float2 pair = j >= 2u ? float2(-basis.y,basis.x) : basis;
            offset = ((j & 1u) == 0u ? 0.37 : -0.37)*pair;
        }
        float3 pos = lerp(nearPos,farPos,u) + depth*(offset.x*pixelDx+offset.y*pixelDy);
        float3 wi = taps == 1u ? axis : directionOnDisc(axis,radius,
                       float2(0.5,frac(rotation+0.5*float(j&1u)+0.25*float(j>>1u))));
        float cone = max(0.08,0.5*depth*max(length(pixelDx),length(pixelDy)));
        resolved += sampleLight(f,pos,wi,cone,radius);
    }
    // Retain a temporally accumulated estimate inside high-contrast beams.
    return lerp(mean,resolved/float(taps),blend*(remixGrid(f) ? 0.65 : 1.0));
}

[shader("raygeneration")]
void main() {
    WorldPush f = ConstPtr<WorldPush>(pc.worldPushAddr)[0];
    uint2 fine = DispatchRaysIndex().xy;
    uint2 grid = fineGrid(f);
    float2 uv = (float2(fine) + 0.5) / float2(grid);
    uint col = fine.y * grid.x + fine.x;
    uint2 parent = fine/2u;
    uint count = visibleSlices(f,parent.y*uint(f.fogGrid.x)+parent.x);
    count = min(uint(f.fogGrid.z), (count+1u) & ~1u);
    Footprint fp = footprintAt(uv,uint2(f.fogGrid.xy));
    uint3 pd = probeGrid(f);
    Footprint pp = footprintAt(uv,pd.xy);
    bool useProbes = (f.flags & 1u) != 0u || any(f.fogLighting.xy > 0.0);
    uint lastProbe = pd.z;
    float4 probeLo = float4(0.0), probeHi = float4(0.0);
    ConstPtr<float4> probes = ConstPtr<float4>(filteredAddress(f));
    float columnDepth = ConstPtr<float>(fineDepthAddress(f))[col];
    float3 origin, dir;
    worldCameraRay(f, uv * 2.0 - 1.0, origin, dir);
    float nearDepth = mul(f.curViewProj, float4(origin - f.camOffset, 1.0)).w;
    float metresPerDepth = 1.0 / max(0.0001, mul(f.curViewProj, float4(dir, 0.0)).w);
    SkyState sky = skyState(f);
    float3 sun = incident(f, sky, dir, sky.sunDir, sky.sunAngularRadius, sky.sunIlluminance, f.fogSun);
    float3 moon = incident(f, sky, dir, sky.moonDir, sky.moonAngularRadius, sky.moonIlluminance, f.fogMoon);
    bool submerged = (f.flags & 1u) != 0u;
    float3 absorption = submerged ? fogWaterExtinction(f) : float3(0.0);
    float3 unitPos = volumePosition(f,uv,1.0);
    float3 pixelDx = volumePosition(f,uv+float2(1.0/float(grid.x),0),1.0)-unitPos;
    float3 pixelDy = volumePosition(f,uv+float2(0,1.0/float(grid.y)),1.0)-unitPos;
    ConstPtr<uint2> lighting = ConstPtr<uint2>(bankAddress(f, uint(f.fogGrid.w)));
    DevicePtr<float4> prefixes = DevicePtr<float4>(prefixAddress(f));
    float3 scatter = float3(0.0), eye = float3(1.0);
    float opticalDepth = 0.0, start = 0.0;
    for (uint slice = 0u; slice < count; ++slice) {
        float axial = sliceDepth(f,float(slice + 1u) / float(f.fogGrid.z), f.fogOptions.y);
        float end = max(0.0, (axial - nearDepth) * metresPerDepth);
        float mid = 0.5 * (start + end);
        float altitude = max(0.0, origin.y + mid * dir.y + f.fogTemporal.z);
        float density = f.fogOptions.x * (1.0 - smoothstep(0.85 * f.fogOptions.y, f.fogOptions.y, mid));
        if (!submerged) density *= exp(-altitude * f.fogOptions.w);
        float ds = end - start;
        bool spectralWater = submerged && remixGrid(f);
        // The path tracer already attenuates surfaces by the carrier water.
        // Only the adjustable suspended particles attenuate scene colour here.
        float particleTau = ds * density;
        float3 scatteringTau = float3(particleTau);
        if (spectralWater) scatteringTau += ds*absorption*float3(0.206,0.999,0.903);
        if (remixGrid(f) && !submerged) scatteringTau *= lerp(0.999,0.9,saturate(-f.fogOptions.z/0.2));
        float3 tau = ds * absorption + particleTau;
        // Keep prefixes initialized for the full resolve tent, but never
        // introduce new radiance after this ray entered solid geometry.
        float segmentStart = nearDepth + start/metresPerDepth;
        if (segmentStart < columnDepth && any(scatteringTau > 0.0)) {
            DiscField solar = emptyField(), lunar = emptyField();
            float weight = 0.0;
            [unroll] for (uint j=0u; j<4u; ++j) {
                uint2 tap = lighting[slice*columnCount(f) + fp.column[j]];
                if ((tap.x & 0x80000000u) == 0u) continue;
                addTap(solar,tap.x,fp.weight[j]);
                addTap(lunar,tap.y,fp.weight[j]);
                weight += fp.weight[j];
            }
            float3 source = float3(0.0);
            if (weight > 0.0) {
                float stopDepth = min(columnDepth,axial);
                float3 a = origin+dir*start, b = origin+dir*((stopDepth-nearDepth)*metresPerDepth);
                float startDepth = segmentStart;
                float rotation = frac(float(slice)*0.618033989);
                if (any(sun > 0.0)) source += sun*resolveDisc(f,solar,1.0/weight,sky.sunDir,sky.sunAngularRadius,a,b,startDepth,stopDepth,pixelDx,pixelDy,rotation);
                if (any(moon > 0.0)) source += moon*resolveDisc(f,lunar,1.0/weight,sky.moonDir,sky.moonAngularRadius,a,b,startDepth,stopDepth,pixelDx,pixelDy,rotation);
                source *= saturate(weight/0.5);
            }
            if (useProbes) {
                float p = clamp((float(slice)+0.5)*float(pd.z)/float(f.fogGrid.z)-0.5,0.0,float(pd.z-1u));
                uint lo = uint(floor(p));
                if (lo != lastProbe) {
                    probeLo = (lo == lastProbe+1u) ? probeHi : probeLayer(probes,pp,lo*pd.x*pd.y);
                    probeHi = probeLayer(probes,pp,min(lo+1u,pd.z-1u)*pd.x*pd.y);
                    lastProbe = lo;
                }
                float4 probe = lerp(probeLo,probeHi,frac(p));
                // A thin surviving corner must not expand to full brightness.
                source += probe.rgb / max(probe.w,0.65);
            }
            scatter += eye * (scatteringTau * pathAverage3(tau)) * source;
        }
        eye *= exp(-tau);
        opticalDepth += particleTau;
        if ((slice & 1u) != 0u) prefixes[(slice/2u)*grid.x*grid.y+col] = float4(scatter,opticalDepth);
        start = end;
    }
}
