#include "common_swiglu_pdl.h"

extern "C" __global__ __aicore__ void aiv_swiglu_kernel(
    __gm__ uint8_t* gate_up_ptr,
    __gm__ uint8_t* act_ptr,
    __gm__ uint8_t* flags_ptr,
    __gm__ uint8_t* aiv_done_ptr,
    __gm__ uint8_t* err_ptr,
    __gm__ uint8_t* ts_ptr,
    uint32_t M,
    uint32_t K,
    uint32_t publish_flags,
    uint32_t record_ts
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    aiv_swiglu_body<false>(
        pipe, gate_up_ptr, act_ptr, flags_ptr, aiv_done_ptr, err_ptr,
        reinterpret_cast<__gm__ int64_t*>(ts_ptr),
        AscendC::GetBlockIdx(), AscendC::GetBlockNum(),
        M, K, publish_flags, record_ts
    );
}

extern "C" void launch_aiv_swiglu(
    uint32_t blockDim, void* stream,
    void* gate_up_ptr, void* act_ptr, void* flags_ptr, void* aiv_done_ptr, void* err_ptr, void* ts_ptr,
    uint32_t M, uint32_t K, uint32_t publish_flags, uint32_t record_ts
) {
    aiv_swiglu_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(gate_up_ptr), reinterpret_cast<uint8_t*>(act_ptr),
        reinterpret_cast<uint8_t*>(flags_ptr), reinterpret_cast<uint8_t*>(aiv_done_ptr),
        reinterpret_cast<uint8_t*>(err_ptr), reinterpret_cast<uint8_t*>(ts_ptr),
        M, K, publish_flags, record_ts
    );
}
