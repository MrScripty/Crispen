#ifndef VECTOR_H
#define VECTOR_H
#if defined(DEVICE_IS_CUDA) && !defined(NOTHING)
__DEVICE__ float dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
#else
#error no such device
#endif
#endif
