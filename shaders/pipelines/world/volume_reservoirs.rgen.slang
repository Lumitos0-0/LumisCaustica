import world_common;
import world_core;
import bindings;
import math;
import lighting;
import volume_transport;
import volume_grid;
import volume_resampling;

[shader("raygeneration")]
void main() {
    worldPush = ConstPtr<WorldPush>(pc.worldPushAddr)[0];
    WorldPush f = worldPush;
    uint3 dims = reservoirGrid(f);
    uint2 launch = DispatchRaysIndex().xy;
    uint3 cell = uint3(launch.x,launch.y%dims.y,launch.y/dims.y);
    uint idx = (cell.z*dims.y+cell.y)*dims.x+cell.x;
    DevicePtr<VolumeChoice> dst = DevicePtr<VolumeChoice>(reservoirAddress(f,uint(f.fogGrid.w)));
    VolumeChoice fresh = emptyChoice();
    if (f.lightCount == 0u || pc.lightBufAddr == 0 || f.risCandidates == 0u) {
        dst[idx] = fresh;
        return;
    }
    float3 uvw = (float3(cell)+0.5)/float3(dims);
    float z = sliceDepth(f,uvw.z,f.fogOptions.y);
    uint2 size;
    outImage.GetDimensions(size.x,size.y);
    int2 pixel = clamp(int2(floor(uvw.xy*float2(size)-f.jitter)),int2(0),int2(size)-1);
    if (z > ConstPtr<float>(fogDepthAddress(f))[uint(pixel.y)*size.x+uint(pixel.x)]) {
        dst[idx] = fresh;
        return;
    }
    float3 pos = volumePosition(f,uvw.xy,z);
    float3 origin, axis;
    worldCameraRay(f,uvw.xy*2.0-1.0,origin,axis);
    LightGridCell lightCell;
    int3 coord;
    bool available = findLightGridCell(pos,lightCell,coord) && pc.lightLocalAliasAddr != 0;
    uint seed = mixBits(idx + f.frameIndex*747796405u) | 1u;
    float sum = 0.0, target = 0.0;
    for (uint i=0u; i<32u; ++i) {
        uint id;
        selectLightGridLight(lightCell,available && (i&3u)!=3u,seed,id);
        Light light = ConstPtr<Light>(pc.lightBufAddr)[id];
        uint u = uint(rndf(seed)*65536.0);
        uint v = uint(rndf(seed)*65536.0);
        uint packed = u | (v<<16u);
        float3 wi;
        float distance;
        float p = luminance(evaluateEmitter(f,light,packed,pos,axis,wi,distance));
        float w = p/max(1e-20,proposalPdf(light,lightRadiance(light),lightCell,coord,available ? 0.75 : 0.0));
        sum += w;
        if (w > 0.0 && rndf(seed)*sum < w) {
            fresh.emitter = id;
            fresh.uv = packed;
            target = p;
        }
    }
    fresh.groups = 1u;
    normalizeChoice(fresh,sum/32.0,target);
    float4 clip = mul(f.prevViewProj,float4(pos-f.camOffset+f.camDelta,1.0));
    if (f.fogLighting.w > 0.0 && clip.w > 0.0 && clip.w < f.fogOptions.y) {
        float3 uv = float3(0.5+0.5*clip.xy/clip.w,sliceIndex(f,clip.w,f.fogOptions.y,int(dims.z))/float(dims.z));
        if (all(uv >= 0.0) && all(uv < 1.0)) {
            uint3 at = uint3(uv*float3(dims));
            ConstPtr<VolumeChoice> prev = ConstPtr<VolumeChoice>(reservoirAddress(f,1u-uint(f.fogGrid.w)));
            VolumeChoice old = prev[(at.z*dims.y+at.y)*dims.x+at.x];
            VolumeChoice merged = emptyChoice();
            sum = 0.0;
            target = 0.0;
            combineChoice(f,fresh,1u,pos,axis,seed,merged,sum,target);
            combineChoice(f,old,f.fogFilter.z <= 8.0 ? 1u : 2u,pos,axis,seed,merged,sum,target);
            normalizeChoice(merged,sum,target);
            fresh = merged;
        }
    }
    dst[idx] = fresh;
}
