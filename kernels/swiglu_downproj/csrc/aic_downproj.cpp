#include "common_swiglu_pdl.h"

extern "C" __global__ __aicore__ void aic_downproj_kernel(
    __gm__ uint8_t* act_ptr,
    __gm__ uint8_t* w_ptr,
    __gm__ uint8_t* y_ptr,
    __gm__ uint8_t* flags_ptr,
    __gm__ uint8_t* err_ptr,
    __gm__ uint8_t* ts_ptr,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t pdl_mode,
    uint32_t record_ts
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    AscendC::TPipe pipe;
    dispatch_aic_downproj<false>(
        pipe, act_ptr, w_ptr, y_ptr, flags_ptr, err_ptr,
        reinterpret_cast<__gm__ int64_t*>(ts_ptr),
        M, N, K, pdl_mode, record_ts
    );
}

extern "C" void launch_aic_downproj(
    uint32_t blockDim, void* stream,
    void* act_ptr, void* w_ptr, void* y_ptr, void* flags_ptr, void* err_ptr, void* ts_ptr,
    uint32_t M, uint32_t N, uint32_t K, uint32_t pdl_mode, uint32_t record_ts
) {
    aic_downproj_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(act_ptr), reinterpret_cast<uint8_t*>(w_ptr),
        reinterpret_cast<uint8_t*>(y_ptr), reinterpret_cast<uint8_t*>(flags_ptr),
        reinterpret_cast<uint8_t*>(err_ptr), reinterpret_cast<uint8_t*>(ts_ptr),
        M, N, K, pdl_mode, record_ts
    );
}
