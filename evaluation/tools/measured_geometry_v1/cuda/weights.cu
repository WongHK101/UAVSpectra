// Read the ordered intersection lists of the two frozen rasterizers.
// One thread walks one pixel. Slots stay in tile order, including zero weights.
#include <cuda_runtime.h>

__global__ void replay(int n, int stride, const int4* pixels, const int* ids,
                       const float2* xy, const float4* q, float* mass, bool ms) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    const int4 a = pixels[r];
    const float x = float(a.x) + (ms ? 0.5f : 0.0f);
    const float y = float(a.y) + (ms ? 0.5f : 0.0f);
    float trans = 1.f;
    for (int j = a.z; j < a.w; ++j) {
        const int id = ids[j];
        const float2 center = xy[id];
        const float4 t = q[id];
        const float dx = center.x - x, dy = center.y - y;
        const float sigma = .5f*(t.x*dx*dx + t.z*dy*dy) + t.y*dx*dy;
        if (sigma < 0.f) continue;
        const float alpha = ms ? fminf(.999f, t.w*__expf(-sigma)) :
                                fminf(.99f, t.w*expf(-sigma));
        if (alpha < 1.f/255.f) continue;
        const float next = trans * (1.f - alpha);
        if (ms ? (next <= 1.e-4) : (next < 1.e-4f)) break;
        mass[r*stride + j-a.z] = trans*alpha;
        trans = next;
    }
}

extern "C" int read_mass(int n, int stride, const int4* pixels, const int* ids,
                         const float2* xy, const float4* q, float* mass, int ms) {
    replay<<<(n+31)/32, 32>>>(n, stride, pixels, ids, xy, q, mass, ms);
    return (int)cudaDeviceSynchronize();
}
