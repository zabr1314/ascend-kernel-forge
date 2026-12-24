#include "kernel_operator.h"

static constexpr uint32_t W8A8_CHUNK = 2048;

template <uint32_t SLOT>
__aicore__ inline void swiglu_quant_row_pingpong(
    AscendC::GlobalTensor<half>& gateUpGm,
    AscendC::GlobalTensor<int8_t>& outGm,
    AscendC::LocalTensor<half>& g16,
    AscendC::LocalTensor<half>& u16,
    AscendC::LocalTensor<int8_t>& o8,
    AscendC::LocalTensor<float>& gf,
    AscendC::LocalTensor<float>& uf,
    AscendC::LocalTensor<float>& tf,
    AscendC::LocalTensor<int16_t>& i16_buf,
    AscendC::LocalTensor<float>& max_t,
    AscendC::LocalTensor<float>& scale_ub,
    uint32_t r,
    uint32_t local_idx,
    uint32_t next2_r,
    bool has_next2,
    uint32_t K
) {
    constexpr auto EV = (SLOT == 0) ? EVENT_ID0 : EVENT_ID1;

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EV);
    AscendC::Cast(gf, g16, AscendC::RoundMode::CAST_NONE, K);
    AscendC::Cast(uf, u16, AscendC::RoundMode::CAST_NONE, K);

    if (has_next2) {
        uint64_t g_off2 = static_cast<uint64_t>(next2_r) * (2ULL * K);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EV);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EV);
        AscendC::DataCopy(g16, gateUpGm[g_off2], K);
        AscendC::DataCopy(u16, gateUpGm[g_off2 + K], K);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EV);
    }

    // 1. FP32 SwiGLU: gf = silu(gf) * uf
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(tf, gf, -1.0f, K);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(tf, tf, K);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(tf, tf, 1.0f, K);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(gf, gf, tf, K);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(gf, gf, uf, K);
    AscendC::PipeBarrier<PIPE_V>();

    // 2. Per-token dynamic symmetric INT8 scale (reuse tf for Abs, uf for ReduceMax work!)
    AscendC::Abs(tf, gf, K);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ReduceMax<float>(max_t, tf, uf, K);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EV);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EV);

    float max_val = max_t.GetValue(0);
    float scale = (max_val > 0.0f) ? (max_val / 127.0f) : 0.0f;
    float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    scale_ub.SetValue(local_idx, scale);

    // 3. Scale & exact dav-c220 FP32 -> INT16(RINT) -> FP16(NONE) -> INT8(NONE)
    AscendC::Muls(gf, gf, inv_scale, K);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(i16_buf, gf, AscendC::RoundMode::CAST_RINT, K);
    AscendC::PipeBarrier<PIPE_V>();
    auto h_tmp = i16_buf.ReinterpretCast<half>();
    AscendC::Cast(h_tmp, i16_buf, AscendC::RoundMode::CAST_NONE, K);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EV);
    AscendC::Cast(o8, h_tmp, AscendC::RoundMode::CAST_NONE, K);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EV);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EV);
    AscendC::DataCopy(outGm[static_cast<uint64_t>(r) * K], o8, K);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EV);
}

extern "C" __global__ __aicore__ void aiv_swiglu_dynamic_quant_kernel(
    __gm__ uint8_t* gate_up_ptr,
    __gm__ uint8_t* out_i8_ptr,
    __gm__ uint8_t* scale_f32_ptr,
    uint32_t M,
    uint32_t K
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;

    uint32_t vbid = AscendC::GetBlockIdx();
    uint32_t vbnum = AscendC::GetBlockNum();
    if (M == 0) return;

    // Exact balanced contiguous row partitioning (zero idle cores, contiguous scale write!)
    uint32_t base_rows = M / vbnum;
    uint32_t rem_rows = M % vbnum;
    uint32_t r_begin = vbid * base_rows + (vbid < rem_rows ? vbid : rem_rows);
    uint32_t n_rows = base_rows + (vbid < rem_rows ? 1 : 0);
    if (n_rows == 0) return;

    AscendC::GlobalTensor<half> gateUpGm;
    AscendC::GlobalTensor<int8_t> outGm;
    AscendC::GlobalTensor<float> scaleGm;
    gateUpGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gate_up_ptr), static_cast<uint64_t>(M) * 2ULL * K);
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(out_i8_ptr), static_cast<uint64_t>(M) * K);
    scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale_f32_ptr), M);

    uint32_t scale_cap = ((n_rows + 7) / 8) * 8;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_scale, buf_max;
    pipe.InitBuffer(buf_scale, scale_cap * sizeof(float));
    pipe.InitBuffer(buf_max, 64);
    auto scale_ub = buf_scale.Get<float>();
    auto max_t = buf_max.Get<float>();

    if (K <= 6144) {
        // 1-Pass UB Fusion (fits in <= 156 KB << 192 KB UB up to K=6144!)
        AscendC::TBuf<AscendC::TPosition::VECCALC> buf_g0, buf_g1, buf_u0, buf_u1, buf_o0, buf_o1;
        AscendC::TBuf<AscendC::TPosition::VECCALC> buf_gf, buf_uf, buf_tf, buf_i16;
        pipe.InitBuffer(buf_g0, K * sizeof(half));
        pipe.InitBuffer(buf_u0, K * sizeof(half));
        pipe.InitBuffer(buf_o0, K * sizeof(int8_t));
        pipe.InitBuffer(buf_gf, K * sizeof(float));
        pipe.InitBuffer(buf_uf, K * sizeof(float));
        pipe.InitBuffer(buf_tf, K * sizeof(float));
        pipe.InitBuffer(buf_i16, K * sizeof(int16_t));

        auto g0 = buf_g0.Get<half>();
        auto u0 = buf_u0.Get<half>();
        auto o0 = buf_o0.Get<int8_t>();
        auto gf = buf_gf.Get<float>();
        auto uf = buf_uf.Get<float>();
        auto tf = buf_tf.Get<float>();
        auto i16_buf = buf_i16.Get<int16_t>();

        if (n_rows == 1) {
            uint64_t g_off = static_cast<uint64_t>(r_begin) * (2ULL * K);
            AscendC::DataCopy(g0, gateUpGm[g_off], K);
            AscendC::DataCopy(u0, gateUpGm[g_off + K], K);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            AscendC::Cast(gf, g0, AscendC::RoundMode::CAST_NONE, K);
            AscendC::Cast(uf, u0, AscendC::RoundMode::CAST_NONE, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(tf, gf, -1.0f, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(tf, tf, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(tf, tf, 1.0f, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Div(gf, gf, tf, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(gf, gf, uf, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Abs(tf, gf, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceMax<float>(max_t, tf, uf, K);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

            float max_val = max_t.GetValue(0);
            float scale = (max_val > 0.0f) ? (max_val / 127.0f) : 0.0f;
            float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            scale_ub.SetValue(0, scale);

            AscendC::Muls(gf, gf, inv_scale, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(i16_buf, gf, AscendC::RoundMode::CAST_RINT, K);
            AscendC::PipeBarrier<PIPE_V>();
            auto h_tmp = i16_buf.ReinterpretCast<half>();
            AscendC::Cast(h_tmp, i16_buf, AscendC::RoundMode::CAST_NONE, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(o0, h_tmp, AscendC::RoundMode::CAST_NONE, K);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(outGm[static_cast<uint64_t>(r_begin) * K], o0, K);
        } else {
            pipe.InitBuffer(buf_g1, K * sizeof(half));
            pipe.InitBuffer(buf_u1, K * sizeof(half));
            pipe.InitBuffer(buf_o1, K * sizeof(int8_t));
            auto g1 = buf_g1.Get<half>();
            auto u1 = buf_u1.Get<half>();
            auto o1 = buf_o1.Get<int8_t>();

            uint64_t go0 = static_cast<uint64_t>(r_begin) * (2ULL * K);
            uint64_t go1 = static_cast<uint64_t>(r_begin + 1) * (2ULL * K);
            AscendC::DataCopy(g0, gateUpGm[go0], K);
            AscendC::DataCopy(u0, gateUpGm[go0 + K], K);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::DataCopy(g1, gateUpGm[go1], K);
            AscendC::DataCopy(u1, gateUpGm[go1 + K], K);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);

            for (uint32_t step = 0; step < n_rows; ++step) {
                uint32_t r = r_begin + step;
                bool has_next2 = (step + 2 < n_rows);
                if ((step & 1) == 0) {
                    swiglu_quant_row_pingpong<0>(
                        gateUpGm, outGm, g0, u0, o0, gf, uf, tf, i16_buf, max_t, scale_ub,
                        r, step, r + 2, has_next2, K
                    );
                } else {
                    swiglu_quant_row_pingpong<1>(
                        gateUpGm, outGm, g1, u1, o1, gf, uf, tf, i16_buf, max_t, scale_ub,
                        r, step, r + 2, has_next2, K
                    );
                }
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        }
    } else {
        // UB-safe 2-pass tiled fallback for K > 6144 (e.g., K=8192, 14336)
        AscendC::TBuf<AscendC::TPosition::VECCALC> buf_g0, buf_u0, buf_o0, buf_gf, buf_uf, buf_tf, buf_i16;
        pipe.InitBuffer(buf_g0, W8A8_CHUNK * sizeof(half));
        pipe.InitBuffer(buf_u0, W8A8_CHUNK * sizeof(half));
        pipe.InitBuffer(buf_o0, W8A8_CHUNK * sizeof(int8_t));
        pipe.InitBuffer(buf_gf, W8A8_CHUNK * sizeof(float));
        pipe.InitBuffer(buf_uf, W8A8_CHUNK * sizeof(float));
        pipe.InitBuffer(buf_tf, W8A8_CHUNK * sizeof(float));
        pipe.InitBuffer(buf_i16, W8A8_CHUNK * sizeof(int16_t));

        auto g0 = buf_g0.Get<half>();
        auto u0 = buf_u0.Get<half>();
        auto o0 = buf_o0.Get<int8_t>();
        auto gf = buf_gf.Get<float>();
        auto uf = buf_uf.Get<float>();
        auto tf = buf_tf.Get<float>();
        auto i16_buf = buf_i16.Get<int16_t>();

        for (uint32_t step = 0; step < n_rows; ++step) {
            uint32_t r = r_begin + step;
            float row_max = 0.0f;
            for (uint32_t k0 = 0; k0 < K; k0 += W8A8_CHUNK) {
                uint32_t cur_k = (k0 + W8A8_CHUNK <= K) ? W8A8_CHUNK : (K - k0);
                uint64_t g_off = static_cast<uint64_t>(r) * (2ULL * K) + k0;
                AscendC::DataCopy(g0, gateUpGm[g_off], cur_k);
                AscendC::DataCopy(u0, gateUpGm[g_off + K], cur_k);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Cast(gf, g0, AscendC::RoundMode::CAST_NONE, cur_k);
                AscendC::Cast(uf, u0, AscendC::RoundMode::CAST_NONE, cur_k);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(tf, gf, -1.0f, cur_k);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(tf, tf, cur_k);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(tf, tf, 1.0f, cur_k);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Div(gf, gf, tf, cur_k);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(gf, gf, uf, cur_k);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Abs(tf, gf, cur_k);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceMax<float>(max_t, tf, uf, cur_k);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                float cmax = max_t.GetValue(0);
                if (cmax > row_max) row_max = cmax;
            }
            float scale = (row_max > 0.0f) ? (row_max / 127.0f) : 0.0f;
            float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            scale_ub.SetValue(step, scale);

            for (uint32_t k0 = 0; k0 < K; k0 += W8A8_CHUNK) {
                uint32_t cur_k = (k0 + W8A8_CHUNK <= K) ? W8A8_CHUNK : (K - k0);
                uint64_t g_off = static_cast<uint64_t>(r) * (2ULL * K) + k0;
                AscendC::DataCopy(g0, gateUpGm[g_off], cur_k);
                AscendC::DataCopy(u0, gateUpGm[g_off + K], cur_k);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Cast(gf, g0, AscendC::RoundMode::CAST_NONE, cur_k);
                AscendC::Cast(uf, u0, AscendC::RoundMode::CAST_NONE, cur_k);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(tf, gf, -1.0f, cur_k);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(tf, tf, cur_k);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(tf, tf, 1.0f, cur_k);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Div(gf, gf, tf, cur_k);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(gf, gf, uf, cur_k);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(gf, gf, inv_scale, cur_k);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(i16_buf, gf, AscendC::RoundMode::CAST_RINT, cur_k);
                AscendC::PipeBarrier<PIPE_V>();
                auto h_tmp = i16_buf.ReinterpretCast<half>();
                AscendC::Cast(h_tmp, i16_buf, AscendC::RoundMode::CAST_NONE, cur_k);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(o0, h_tmp, AscendC::RoundMode::CAST_NONE, cur_k);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(outGm[static_cast<uint64_t>(r) * K + k0], o0, cur_k);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }

    // 1-shot contiguous scale write via MTE3 DataCopyPad (zero gm_dcci!)
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
    AscendC::DataCopyExtParams sp{1, static_cast<uint32_t>(n_rows * sizeof(float)), 0, 0, 0};
    AscendC::DataCopyPad(scaleGm[r_begin], scale_ub, sp);
    AscendC::PipeBarrier<PIPE_MTE3>();
}

extern "C" void launch_aiv_swiglu_dynamic_quant(
    uint32_t blockDim, void* stream,
    void* gate_up_ptr, void* out_i8_ptr, void* scale_f32_ptr,
    uint32_t M, uint32_t K
) {
    aiv_swiglu_dynamic_quant_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(gate_up_ptr),
        reinterpret_cast<uint8_t*>(out_i8_ptr),
        reinterpret_cast<uint8_t*>(scale_f32_ptr),
        M, K
    );
}
