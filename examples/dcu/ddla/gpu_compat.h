#pragma once

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
#include <hip/hip_runtime.h>
#include <hip/hip_runtime_api.h>
#define GPU_ERR_T hipError_t
#define GPU_SUCCESS hipSuccess
#define GPU_STREAM_T hipStream_t
#define gpu_get_error_string hipGetErrorString
#define gpu_get_last_error hipGetLastError
#define gpu_malloc hipMalloc
#define gpu_free hipFree
#define gpu_mem_get_info hipMemGetInfo
#define gpu_memcpy_async hipMemcpyAsync
#define gpu_memcpy hipMemcpy
#define gpu_h2d hipMemcpyHostToDevice
#define gpu_d2h hipMemcpyDeviceToHost
#define gpu_stream_sync hipStreamSynchronize
#define gpu_stream_create hipStreamCreateWithFlags
#define gpu_stream_nonblocking hipStreamNonBlocking
#define gpu_stream_destroy hipStreamDestroy
#define gpu_get_device hipGetDevice
#define gpu_get_device_count hipGetDeviceCount
#define GPU_LAUNCH(kernel, grid, block, shmem, stream, ...) \
    hipLaunchKernelGGL(kernel, dim3(grid), dim3(block), shmem, stream, __VA_ARGS__)
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#define GPU_ERR_T cudaError_t
#define GPU_SUCCESS cudaSuccess
#define GPU_STREAM_T cudaStream_t
#define gpu_get_error_string cudaGetErrorString
#define gpu_get_last_error cudaGetLastError
#define gpu_malloc cudaMalloc
#define gpu_free cudaFree
#define gpu_mem_get_info cudaMemGetInfo
#define gpu_memcpy_async cudaMemcpyAsync
#define gpu_memcpy cudaMemcpy
#define gpu_h2d cudaMemcpyHostToDevice
#define gpu_d2h cudaMemcpyDeviceToHost
#define gpu_stream_sync cudaStreamSynchronize
#define gpu_stream_create cudaStreamCreateWithFlags
#define gpu_stream_nonblocking cudaStreamNonBlocking
#define gpu_stream_destroy cudaStreamDestroy
#define gpu_get_device cudaGetDevice
#define gpu_get_device_count cudaGetDeviceCount
#define GPU_LAUNCH(kernel, grid, block, shmem, stream, ...) \
    kernel<<<dim3(grid), dim3(block), shmem, stream>>>(__VA_ARGS__)
#else
#include <hip/hip_runtime_api.h>
#define GPU_ERR_T hipError_t
#define GPU_SUCCESS hipSuccess
#define GPU_STREAM_T hipStream_t
#define gpu_get_error_string hipGetErrorString
#define gpu_get_last_error hipGetLastError
#define gpu_malloc hipMalloc
#define gpu_free hipFree
#define gpu_mem_get_info hipMemGetInfo
#define gpu_memcpy_async hipMemcpyAsync
#define gpu_memcpy hipMemcpy
#define gpu_h2d hipMemcpyHostToDevice
#define gpu_d2h hipMemcpyDeviceToHost
#define gpu_stream_sync hipStreamSynchronize
#define gpu_stream_create hipStreamCreateWithFlags
#define gpu_stream_nonblocking hipStreamNonBlocking
#define gpu_stream_destroy hipStreamDestroy
#define gpu_get_device hipGetDevice
#define gpu_get_device_count hipGetDeviceCount
#endif
