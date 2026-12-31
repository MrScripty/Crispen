#ifndef MATRIX_H
#define MATRIX_H
#include "vector.h"

typedef struct { float3 rows0, rows1, rows2; } Mat;
__CONSTANT__ Mat identity = { {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f} };

__DEVICE__ float3 times(Mat m, float3 v)
{
    return make_float3(dot3(m.rows0, v), dot3(m.rows1, v), dot3(m.rows2, v));
}
#endif
