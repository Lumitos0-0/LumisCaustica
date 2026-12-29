import world_common;
import volume_grid;
import bindings;
import world_core;
import trace;

// A jittered pixel can alternate between a foreground occluder and the
// background. A fixed ray keeps the entire column's validity independent of
// the DLSS phase. One boundary query is shared by every slice in the column.
float columnBoundary(WorldPush f, uint2 cell, uint2 dims) {
    float2 uv = (float2(cell)+0.5)/float2(dims);
    if (all(f.jitter == 0.0) && f.fogGrid.z < 64) return sampledDepth(f,uv);
    float3 origin, dir;
    worldCameraRay(f,uv*2.0-1.0,origin,dir);
    float nearDepth = mul(f.curViewProj,float4(origin-f.camOffset,1.0)).w;
    float scale = max(0.0001,mul(f.curViewProj,float4(dir,0.0)).w);
    float limit = max(RAY_TMIN,(f.fogOptions.y-nearDepth)/scale);
    float3 tint;
    float pane;
    Payload hit = traceVolumePath(CULL_PRIMARY,PAYLOAD_VOLUME_BOUNDARY,origin,dir,0.0,limit,tint,pane);
    return hit.hitT < 0.0 ? f.fogOptions.y : clamp(nearDepth+scale*hit.hitT,0.0,f.fogOptions.y);
}

[shader("raygeneration")]
void main() {
    WorldPush f = ConstPtr<WorldPush>(pc.worldPushAddr)[0];
    uint2 col = DispatchRaysIndex().xy;
    uint2 size;
    outImage.GetDimensions(size.x, size.y);
    float2 tile = float2(size) / float2(f.fogGrid.xy);
    float2 center = float2(col) + 0.5;
    // The full support of the resolve tent includes neighbouring columns and the
    // two jittered depth pixels on either side of a display sample.
    int2 lo = max(int2(0), int2(floor((center - 1.0) * tile - f.jitter - 1.5)));
    int2 hi = min(int2(size) - 1, int2(ceil((center + 1.0) * tile - f.jitter + 0.5)));
    ConstPtr<float> depths = ConstPtr<float>(fogDepthAddress(f));
    uint2 grid = uint2(f.fogGrid.xy);
    uint index = col.y*grid.x+col.x;
    DevicePtr<float> coarse = DevicePtr<float>(coarseDepthAddress(f));
    float limit = columnBoundary(f,col,grid);
    coarse[index] = limit;
    DevicePtr<float> fine = DevicePtr<float>(fineDepthAddress(f));
    uint2 fg = fineGrid(f);
    for (uint i=0u; i<4u; ++i) {
        uint2 child = 2u*col+uint2(i&1u,i>>1u);
        float depth = columnBoundary(f,child,fg);
        fine[child.y*fg.x+child.x] = depth;
        limit = max(limit,depth);
    }
    uint2 pd = probeGrid(f).xy;
    if (index < pd.x*pd.y) {
        DevicePtr<float> probes = DevicePtr<float>(probeDepthAddress(f));
        probes[index] = columnBoundary(f,uint2(index%pd.x,index/pd.x),pd);
    }
    for (int y = lo.y; y <= hi.y && limit < f.fogOptions.y; ++y) {
        for (int x = lo.x; x <= hi.x; ++x) limit = max(limit, depths[uint(y) * size.x + uint(x)]);
    }
    DevicePtr<float> bounds = DevicePtr<float>(boundsAddress(f));
    bounds[index] = limit;
}
