// Use original post-projection tile lists. Do not retain dense layer stacks.
#include <cuda_runtime.h>
#include <math_constants.h>

struct Pixel {
    const int *ids;
    const float2 *xy;
    const float4 *q;
    const float *z;
    int first, last;
    float x,y;

    template<bool MS>
    __device__ inline float contribution(int g, float &T) const {
        const float2 p = xy[g];
        const float4 c = q[g];
        float u = p.x-x, v = p.y-y;
        // The two native forward kernels fuse different products at the opacity cutoff.
        float quadratic = __fmaf_rn(u,__fmul_rn(c.x,u),__fmul_rn(v,__fmul_rn(c.z,v)));
        float cross = __fmul_rn(c.y,u);
        float sigma = MS ? __fmaf_rn(cross,v,.5f*quadratic)
                         : -__fmaf_rn(-.5f,quadratic,-__fmul_rn(cross,v));
        if (sigma<0.f) return 0.f;
        float a = MS ? fminf(.999f,c.w*__expf(-sigma)) : fminf(.99f,c.w*expf(-sigma));
        if (a < 1.f/255.f) return 0.f;
        float next = T*(1.f-a);
        if (MS ? (next <= 1e-4) : (next < 1e-4f)) return -1.f;
        float w = T*a;
        T=next;
        return w;
    }
};
