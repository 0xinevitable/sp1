#include "runtime/mem_pool.cuh"

extern "C" rustCudaError_t
cuda_device_get_default_mem_pool(cudaMemPool_t* memPool, int32_t device) {
    CUDA_OK(cudaDeviceGetDefaultMemPool(memPool, device));
    return CUDA_SUCCESS_CSL;
}

extern "C" rustCudaError_t cuda_device_get_mem_pool(cudaMemPool_t* memPool, int32_t device) {
    CUDA_OK(cudaDeviceGetMemPool(memPool, device));
    return CUDA_SUCCESS_CSL;
}

extern "C" rustCudaError_t
cuda_mem_pool_set_release_threshold(cudaMemPool_t memPool, uint64_t threshold) {
    CUDA_OK(cudaMemPoolSetAttribute(memPool, cudaMemPoolAttrReleaseThreshold, &threshold));
    return CUDA_SUCCESS_CSL;
}

// Install once, before any task or kernel starts, for the lifetime of the
// single-device server. The driver enforces maxSize across concurrent streams.
extern "C" rustCudaError_t cuda_install_bounded_pool(size_t limit) {
#if CUDART_VERSION >= 12080
    int device;
    CUDA_OK(cudaGetDevice(&device));
    cudaMemPoolProps props{};
    props.allocType = cudaMemAllocationTypePinned;
    props.location.type = cudaMemLocationTypeDevice;
    props.location.id = device;
    props.maxSize = limit;
    cudaMemPool_t pool;
    CUDA_OK(cudaMemPoolCreate(&pool, &props));
    auto status = cudaDeviceSetMemPool(device, pool);
    if (status != cudaSuccess) {
        cudaMemPoolDestroy(pool);
        return rustCudaError_t{cudaGetErrorString(status)};
    }
    return CUDA_SUCCESS_CSL;
#else
    return rustCudaError_t{"Bounded CUDA pools require CUDA Toolkit 12.8 or newer"};
#endif
}
