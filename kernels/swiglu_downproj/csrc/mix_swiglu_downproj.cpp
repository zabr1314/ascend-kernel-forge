#include "common_swiglu_pdl.h"

extern "C" __global__ __aicore__ void mix_swiglu_downproj_kernel(
    __gm__ uint8_t* gate_up_ptr,
    __gm__ uint8_t* w_ptr,
    __gm__ uint8_t* act_ptr,
    __gm__ uint8_t* y_ptr,
    __gm__ uint8_t* flags_ptr,
    __gm__ uint8_t* aiv_done_ptr,
    __gm__ uint8_t* err_ptr,
    __gm__ uint8_t* ts_ptr,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t record_ts
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::TPipe pipe;
    __gm__ int64_t* ts_gm = reinterpret_cast<__gm__ int64_t*>(ts_ptr);

    if ASCEND_IS_AIV {
        aiv_swiglu_body<true>(
            pipe, gate_up_ptr, act_ptr, flags_ptr, aiv_done_ptr, err_ptr, ts_gm,
            AscendC::GetBlockIdx(), AscendC::GetBlockNum() * 2,
            M, K, 1, record_ts
        );
    }

    if ASCEND_IS_AIC {
        dispatch_aic_downproj<true>(pipe, act_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, 2, record_ts);
    }
}

extern "C" void launch_mix_swiglu_downproj(
    uint32_t blockDim, void* stream,
    void* gate_up_ptr, void* w_ptr, void* act_ptr, void* y_ptr,
    void* flags_ptr, void* aiv_done_ptr, void* err_ptr, void* ts_ptr,
    uint32_t M, uint32_t N, uint32_t K, uint32_t record_ts
) {
    mix_swiglu_downproj_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(gate_up_ptr), reinterpret_cast<uint8_t*>(w_ptr),
        reinterpret_cast<uint8_t*>(act_ptr), reinterpret_cast<uint8_t*>(y_ptr),
        reinterpret_cast<uint8_t*>(flags_ptr), reinterpret_cast<uint8_t*>(aiv_done_ptr),
        reinterpret_cast<uint8_t*>(err_ptr), reinterpret_cast<uint8_t*>(ts_ptr),
        M, N, K, record_ts
    );
}
