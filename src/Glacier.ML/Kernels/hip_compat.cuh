#pragma once

#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_runtime.h>
#include <stdint.h>

#ifndef GLACIER_WAVE_SIZE
  #ifdef __AMDGCN_WAVEFRONT_SIZE
    #define GLACIER_WAVE_SIZE __AMDGCN_WAVEFRONT_SIZE
  #else
    #define GLACIER_WAVE_SIZE warpSize
  #endif
#endif

#define __shfl_down_sync(mask, val, delta) __shfl_down((val), (delta), GLACIER_WAVE_SIZE)
#define __shfl_xor_sync(mask, val, laneMask) __shfl_xor((val), (laneMask), GLACIER_WAVE_SIZE)
#define __shfl_sync(mask, val, srcLane) __shfl((val), (srcLane), GLACIER_WAVE_SIZE)
#else
#include <cuda_runtime.h>
#include <stdint.h>
#ifndef GLACIER_WAVE_SIZE
#define GLACIER_WAVE_SIZE 32
#endif
#endif
