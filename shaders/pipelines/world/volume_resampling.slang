module volume_resampling;

import bindings;
import world_common;
import world_core;
import volume_grid;
import math;
import trace;
import lighting;
import medium;

// A reservoir carries a light ID and a point on its rectangle. Both survive
// terrain rebases. fogLighting.w invalidates IDs across light-list generations.
public struct VolumeChoice {
    public uint emitter;
    public uint uv;
    public float normalization;
    public uint groups;
};
public VolumeChoice emptyChoice() {
    VolumeChoice r;
    r.emitter = 0u;
    r.uv = 0u;
    r.normalization = 0.0;
    r.groups = 0u;
    return r;
}

public float3 evaluateEmitter(WorldPush f, Light light, uint packed, float3 pos, float3 axis,
                              out float3 wi, out float distance) {
    float2 uv = float2(uint2(packed,packed>>16u)&65535u)*(2.0/65535.0)-1.0;
    float3 delta = light.pos + f.lightRebase.xyz + uv.x*lightHalfU(light)+uv.y*lightHalfV(light)-pos;
    distance = length(delta);
    wi = delta/max(distance,1e-6);
    if (distance < 2.0*SURF_BIAS) return float3(0.0);
    float geometry = lightArea(light)*saturate(dot(lightGeometricNormal(light),-wi))/(distance*distance);
    float3 contribution = lightRadiance(light)*(geometry*hg(dot(wi,axis),f.fogOptions.z));
    if ((f.flags & 1u) == 0u) contribution *= exp(-f.fogOptions.x*distance);
    return contribution;
}

public void combineChoice(WorldPush f, VolumeChoice other, uint cap, float3 pos, float3 axis,
                          inout uint seed, inout VolumeChoice result, inout float total, inout float target) {
    uint groups = min(cap,other.groups);
    result.groups += groups;
    if (groups == 0u || other.normalization <= 0.0 || other.emitter >= f.lightCount) return;
    float3 wi;
    float distance;
    Light light = ConstPtr<Light>(pc.lightBufAddr)[other.emitter];
    float pdfTarget = luminance(evaluateEmitter(f,light,other.uv,pos,axis,wi,distance));
    float w = pdfTarget*other.normalization*float(groups);
    total += w;
    if (w > 0.0 && rndf(seed)*total < w) {
        result.emitter = other.emitter;
        result.uv = other.uv;
        target = pdfTarget;
    }
}
public void normalizeChoice(inout VolumeChoice result, float total, float target) {
    result.normalization = target > 0.0 ? total/(float(result.groups)*target) : 0.0;
}

public float3 shadeVolumeChoice(WorldPush f, float3 pos, float3 axis, float3 uvw, inout uint seed) {
    if (f.lightCount == 0u || pc.lightBufAddr == 0 || f.risCandidates == 0u) return float3(0.0);
    uint3 dims = reservoirGrid(f);
    int3 cell = min(int3(uvw*float3(dims)),int3(dims)-1);
    ConstPtr<VolumeChoice> pool = ConstPtr<VolumeChoice>(reservoirAddress(f,uint(f.fogGrid.w)));
    VolumeChoice choice = emptyChoice();
    float sum = 0.0, target = 0.0;
    // One home reservoir and eight neighbours on a rotated sub-cell ring.
    // Jittered rounding makes the 0.8-froxel search continuous across cell faces.
    float rotation = rndf(seed)*6.2831853;
    for (uint i=0u; i<=8u; ++i) {
        int3 at = cell;
        if (i != 0u) {
            float phi = rotation + float(i)*2.39996323;
            float z = (float(i)-0.5)*0.25-1.0;
            float2 xy = sqrt(1.0-z*z)*float2(cos(phi),sin(phi));
            at = int3(floor(uvw*float3(dims)+0.8*float3(xy,z)));
            if (any(at < int3(0)) || any(at >= int3(dims)) || all(at == cell)) continue;
        }
        VolumeChoice candidate = pool[(uint(at.z)*dims.y+uint(at.y))*dims.x+uint(at.x)];
        combineChoice(f,candidate,2u,pos,axis,seed,choice,sum,target);
    }
    normalizeChoice(choice,sum,target);
    if (choice.normalization <= 0.0) return float3(0.0);
    float3 wi;
    float distance;
    float3 value = evaluateEmitter(f,ConstPtr<Light>(pc.lightBufAddr)[choice.emitter],choice.uv,pos,axis,wi,distance);
    VisibilityResult vis = volumeVisibility(pos,wi,distance-SURF_BIAS);
    if ((f.flags & 1u) != 0u) {
        float waterDistance = vis.waterHitT > 0.0 ? min(vis.waterHitT,distance) : distance;
        value *= exp(-(fogWaterExtinction(f)+f.fogOptions.x)*waterDistance);
    }
    return value*vis.transmittance*choice.normalization;
}
