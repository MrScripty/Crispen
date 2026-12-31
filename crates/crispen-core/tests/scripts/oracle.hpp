// Lets a C++ compiler run the scripts beside this file. It is the judge of what they mean.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#define __DEVICE__ static inline
#define __CONSTANT__ static const
#define __CONSTANTREF__ const
#define DEVICE_IS_CUDA 1

typedef unsigned int uint;
template <class T> struct V2 { T x, y; };
template <class T> struct V3 { T x, y, z; };
template <class T> struct V4 { T x, y, z, w; };
typedef V2<float> float2;
typedef V3<float> float3;
typedef V4<float> float4;
typedef V2<int> int2;
typedef V3<int> int3;
typedef V4<int> int4;
static float2 make_float2(float x, float y) { return {x, y}; }
static float3 make_float3(float x, float y, float z) { return {x, y, z}; }
static float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static int2 make_int2(int x, int y) { return {x, y}; }
static int3 make_int3(int x, int y, int z) { return {x, y, z}; }
#define EACH(op)                                                                              \
    static float3 operator op(float3 a, float3 b) { return {a.x op b.x, a.y op b.y, a.z op b.z}; } \
    static float3 operator op(float3 a, float b) { return {a.x op b, a.y op b, a.z op b}; }   \
    static float3 operator op(float a, float3 b) { return {a op b.x, a op b.y, a op b.z}; }   \
    static float2 operator op(float2 a, float2 b) { return {a.x op b.x, a.y op b.y}; }        \
    static float2 operator op(float2 a, float b) { return {a.x op b, a.y op b}; }             \
    static float3 &operator op##=(float3 &a, float3 b) { return a = a op b; }                 \
    static float3 &operator op##=(float3 &a, float b) { return a = a op b; }
EACH(+)
EACH(-)
EACH(*)
EACH(/)

#define _fabs fabsf
#define _powf powf
#define _logf logf
#define _log2f log2f
#define _log10f log10f
#define _expf expf
#define _exp2f exp2f
#define _exp10f(x) powf(10.0f, x)
#define _copysignf copysignf
#define _fmaxf fmaxf
#define _fminf fminf
static float _clampf(float x, float a, float b) { return fminf(fmaxf(x, a), b); }
static float _saturatef(float x) { return _clampf(x, 0.0f, 1.0f); }
#define _sqrtf sqrtf
#define _ceilf ceilf
#define _floorf floorf
#define _truncf truncf
#define _round roundf
#define _fmod fmodf
#define _hypotf hypotf
#define _cosf cosf
#define _sinf sinf
#define _cospif(x) cosf((float)M_PI * (x))
#define _sinpif(x) sinf((float)M_PI * (x))
#define _tanf tanf
#define _acosf acosf
#define _asinf asinf
#define _atan2f atan2f
#define _acoshf acoshf
#define _asinhf asinhf
#define _atanhf atanhf
#define _coshf coshf
#define _sinhf sinhf
#define _tanhf tanhf
#define _fdimf fdimf
#define _fmaf fmaf
#define _rsqrtf(x) (1.0f / sqrtf(x))
#define _fdivide(x, y) ((x) / (y))
#define _frecip(x) (1.0f / (x))
#define _mix(x, y, a) ((x) + ((y) - (x)) * (a))
#define _cbrtf cbrtf
#define _atanf atanf
#define _frexp(x, e) frexpf(x, &(e))
#define _ldexp ldexpf

struct Channel { const std::vector<float> *all; int w, h, c; };
#define __TEXTURE__ Channel
static float _tex2D(Channel t, int x, int y) {
    x = std::min(std::max(x, 0), t.w - 1);
    y = std::min(std::max(y, 0), t.h - 1);
    return (*t.all)[(y * t.w + x) * 4 + t.c];
}

// Scripts take either the pixel or the picture.
struct Take {
    Channel t;
    float at;
    operator float() const { return at; }
    operator Channel() const { return t; }
};
#define TAKE(c) Take{Channel{&all, w, h, c}, at[c]}
#define RUN                                                                                   \
    int main() {                                                                              \
        int size[2];                                                                          \
        if (fread(size, 4, 2, stdin) != 2) return 1;                                          \
        int w = size[0], h = size[1];                                                         \
        std::vector<float> all(w * h * 4);                                                    \
        if (fread(all.data(), 16, w * h, stdin) != size_t(w * h)) return 1;                   \
        for (int y = 0; y < h; y++)                                                           \
            for (int x = 0; x < w; x++) {                                                     \
                const float *at = &all[(y * w + x) * 4];                                      \
                float3 r = transform(w, h, x, y, TAKE(0), TAKE(1), TAKE(2));                  \
                fwrite(&r, 4, 3, stdout);                                                     \
            }                                                                                 \
    }
