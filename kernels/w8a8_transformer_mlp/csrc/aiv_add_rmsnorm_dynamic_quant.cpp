#include "kernel_operator.h"

template <uint32_t SLOT>
__aicore__ inline void add_rmsnorm_quant_row_pingpong(
    AscendC::GlobalTensor<half>& xGm,
    AscendC::GlobalTensor<half>& resGm,
    AscendC::GlobalTensor<half>& resOutGm,
    AscendC::GlobalTensor<int8_t>& outGm,
    AscendC::LocalTensor<half>& x16,
    AscendC::LocalTensor<half>& r16,
    AscendC::LocalTensor<half>& h16_out,
    AscendC::LocalTensor<int8_t>& o8,
    AscendC::LocalTensor<float>& gamma_f,
    AscendC::LocalTensor<float>& hf,
    AscendC::LocalTensor<float>& tf,
    AscendC::LocalTensor<float>& wf,
    AscendC::LocalTensor<float>& red_t,
    AscendC::LocalTensor<float>& scale_ub,
    uint32_t r,
    uint32_t local_idx,
    uint32_t next2_r,
    bool has_next2,
    uint32_t K,
    float inv_k,
    float eps
) {
    constexpr auto EV_IN  = (SLOT == 0) ? EVENT_ID0 : EVENT_ID1;
    constexpr auto EV_RES = (SLOT == 0) ? EVENT_ID2 : EVENT_ID3;
    constexpr auto EV_OUT = (SLOT == 0) ? EVENT_ID4 : EVENT_ID5;

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EV_IN);
    AscendC::Cast(hf, x16, AscendC::RoundMode::CAST_NONE, K);
    AscendC::Cast(tf, r16, AscendC::RoundMode::CAST_NONE, K);

    if (has_next2) {
        uint64_t off2 = static_cast<uint64_t>(next2_r) * K;
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EV_IN);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EV_IN);
        AscendC::DataCopy(x16, xGm[off2], K);
        AscendC::DataCopy(r16, resGm[off2], K);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EV_IN);
    }

    // 1. FP32 Residual Add + async FP16 residual_out writeback overlapped with RMSNorm
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(hf, hf, tf, K);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EV_RES);
    AscendC::Cast(h16_out, hf, AscendC::RoundMode::CAST_RINT, K);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EV_RES);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EV_RES);
    AscendC::DataCopy(resOutGm[static_cast<uint64_t>(r) * K], h16_out, K);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EV_RES);

    // 2. FP32 RMSNorm (gamma_f stays preloaded in UB across all rows!)
    AscendC::Mul(tf, hf, hf, K);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ReduceSum<float>(red_t, tf, wf, K);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(red_t, red_t, inv_k, 8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(red_t, red_t, eps, 8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sqrt(red_t, red_t, 8);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EV_IN);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EV_IN);

    float inv_rms = 1.0f / red_t.GetValue(0);

    AscendC::Muls(hf, hf, inv_rms, K);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(hf, hf, gamma_f, K);
    AscendC::PipeBarrier<PIPE_V>();

    // 3. Per-token symmetric dynamic INT8 quantization (zero-row safe + exact dav-c220 cast)
    AscendC::Abs(tf, hf, K);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ReduceMax<float>(red_t, tf, wf, K);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EV_IN);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EV_IN);

    float max_val = red_t.GetValue(0);
    float scale = (max_val > 0.0f) ? (max_val / 127.0f) : 0.0f;
    float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    scale_ub.SetValue(local_idx, scale);

    AscendC::Muls(hf, hf, inv_scale, K);
    AscendC::PipeBarrier<PIPE_V>();
    auto i16_buf = wf.ReinterpretCast<int16_t>();
    AscendC::Cast(i16_buf, hf, AscendC::RoundMode::CAST_RINT, K);
    AscendC::PipeBarrier<PIPE_V>();
    auto h_tmp = tf.ReinterpretCast<half>();
    AscendC::Cast(h_tmp, i16_buf, AscendC::RoundMode::CAST_NONE, K);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EV_OUT);
    AscendC::Cast(o8, h_tmp, AscendC::RoundMode::CAST_NONE, K);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EV_OUT);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EV_OUT);
    AscendC::DataCopy(outGm[static_cast<uint64_t>(r) * K], o8, K);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EV_OUT);
}

extern "C" __global__ __aicore__ void aiv_add_rmsnorm_dynamic_quant_kernel(
    __gm__ uint8_t* x_ptr,
    __gm__ uint8_t* res_ptr,
    __gm__ uint8_t* gamma_ptr,
    __gm__ uint8_t* res_out_ptr,
    __gm__ uint8_t* out_i8_ptr,
    __gm__ uint8_t* scale_f32_ptr,
    uint32_t M,
    uint32_t K,
    float eps
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;

    uint32_t vbid = AscendC::GetBlockIdx();
    uint32_t vbnum = AscendC::GetBlockNum();
    if (M == 0) return;

    uint32_t base_rows = M / vbnum;
    uint32_t rem_rows = M % vbnum;
    uint32_t r_begin = vbid * base_rows + (vbid < rem_rows ? vbid : rem_rows);
    uint32_t n_rows = base_rows + (vbid < rem_rows ? 1 : 0);
    if (n_rows == 0) return;

    AscendC::GlobalTensor<half> xGm, resGm, gammaGm, resOutGm;
    AscendC::GlobalTensor<int8_t> outGm;
    AscendC::GlobalTensor<float> scaleGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_ptr), static_cast<uint64_t>(M) * K);
    resGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(res_ptr), static_cast<uint64_t>(M) * K);
    gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gamma_ptr), K);
    resOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(res_out_ptr), static_cast<uint64_t>(M) * K);
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(out_i8_ptr), static_cast<uint64_t>(M) * K);
    scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale_f32_ptr), M);

    float inv_k = 1.0f / static_cast<float>(static_cast<int32_t>(K));

    uint32_t scale_cap = ((n_rows + 7) / 8) * 8;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_scale, buf_red;
    pipe.InitBuffer(buf_scale, scale_cap * sizeof(float));
    pipe.InitBuffer(buf_red, 64);
    auto scale_ub = buf_scale.Get<float>();
    auto red_t = buf_red.Get<float>();

    // Shared 1-pass compute buffers (K <= 8192 fits completely in 192 KB UB!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_gamma, buf_hf, buf_tf, buf_wf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_x0, buf_r0, buf_o0;
    pipe.InitBuffer(buf_gamma, K * sizeof(float));
    pipe.InitBuffer(buf_hf, K * sizeof(float));
    pipe.InitBuffer(buf_tf, K * sizeof(float));
    pipe.InitBuffer(buf_wf, K * sizeof(float));
    pipe.InitBuffer(buf_x0, K * sizeof(half));
    pipe.InitBuffer(buf_r0, K * sizeof(half));
    pipe.InitBuffer(buf_o0, K * sizeof(int8_t));

    auto gamma_f = buf_gamma.Get<float>();
    auto hf = buf_hf.Get<float>();
    auto tf = buf_tf.Get<float>();
    auto wf = buf_wf.Get<float>();
    auto x0 = buf_x0.Get<half>();
    auto r0 = buf_r0.Get<half>();
    auto o0 = buf_o0.Get<int8_t>();

    // Preload gamma ONCE into FP32 UB (reused across all rows on this core!)
    AscendC::DataCopy(x0, gammaGm[0], K);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
    AscendC::Cast(gamma_f, x0, AscendC::RoundMode::CAST_NONE, K);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID6);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID6);

    if (n_rows > 1 && K <= 5120) {
        // Full Ping-Pong double-buffered 1-pass (<= 150 KB << 192 KB UB at K=5120)
        AscendC::TBuf<AscendC::TPosition::VECCALC> buf_x1, buf_r1, buf_ho0, buf_ho1, buf_o1;
        pipe.InitBuffer(buf_x1, K * sizeof(half));
        pipe.InitBuffer(buf_r1, K * sizeof(half));
        pipe.InitBuffer(buf_ho0, K * sizeof(half));
        pipe.InitBuffer(buf_ho1, K * sizeof(half));
        pipe.InitBuffer(buf_o1, K * sizeof(int8_t));
        auto x1 = buf_x1.Get<half>();
        auto r1 = buf_r1.Get<half>();
        auto ho0 = buf_ho0.Get<half>();
        auto ho1 = buf_ho1.Get<half>();
        auto o1 = buf_o1.Get<int8_t>();

        uint64_t off0 = static_cast<uint64_t>(r_begin) * K;
        uint64_t off1 = static_cast<uint64_t>(r_begin + 1) * K;
        AscendC::DataCopy(x0, xGm[off0], K);
        AscendC::DataCopy(r0, resGm[off0], K);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::DataCopy(x1, xGm[off1], K);
        AscendC::DataCopy(r1, resGm[off1], K);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);

        for (uint32_t step = 0; step < n_rows; ++step) {
            uint32_t r = r_begin + step;
            bool has_next2 = (step + 2 < n_rows);
            if ((step & 1) == 0) {
                add_rmsnorm_quant_row_pingpong<0>(
                    xGm, resGm, resOutGm, outGm, x0, r0, ho0, o0, gamma_f, hf, tf, wf, red_t, scale_ub,
                    r, step, r + 2, has_next2, K, inv_k, eps
                );
            } else {
                add_rmsnorm_quant_row_pingpong<1>(
                    xGm, resGm, resOutGm, outGm, x1, r1, ho1, o1, gamma_f, hf, tf, wf, red_t, scale_ub,
                    r, step, r + 2, has_next2, K, inv_k, eps
                );
            }
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
    } else {
        // Fast single-buffered 1-pass path (n_rows == 1 OR 5120 < K <= 8192; 168 KB < 192 KB at K=8192!)
        for (uint32_t step = 0; step < n_rows; ++step) {
            uint32_t r = r_begin + step;
            uint64_t off = static_cast<uint64_t>(r) * K;
            AscendC::DataCopy(x0, xGm[off], K);
            AscendC::DataCopy(r0, resGm[off], K);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            AscendC::Cast(hf, x0, AscendC::RoundMode::CAST_NONE, K);
            AscendC::Cast(tf, r0, AscendC::RoundMode::CAST_NONE, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(hf, hf, tf, K);
            AscendC::PipeBarrier<PIPE_V>();

            // Reuse x0 for residual_out writeback
            AscendC::Cast(x0, hf, AscendC::RoundMode::CAST_RINT, K);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::DataCopy(resOutGm[off], x0, K);

            AscendC::Mul(tf, hf, hf, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceSum<float>(red_t, tf, wf, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(red_t, red_t, inv_k, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(red_t, red_t, eps, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sqrt(red_t, red_t, 8);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

            float inv_rms = 1.0f / red_t.GetValue(0);
            AscendC::Muls(hf, hf, inv_rms, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(hf, hf, gamma_f, K);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Abs(tf, hf, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceMax<float>(red_t, tf, wf, K);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

            float max_val = red_t.GetValue(0);
            float scale = (max_val > 0.0f) ? (max_val / 127.0f) : 0.0f;
            float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            scale_ub.SetValue(step, scale);

            AscendC::Muls(hf, hf, inv_scale, K);
            AscendC::PipeBarrier<PIPE_V>();
            auto i16_buf = wf.ReinterpretCast<int16_t>();
            AscendC::Cast(i16_buf, hf, AscendC::RoundMode::CAST_RINT, K);
            AscendC::PipeBarrier<PIPE_V>();
            auto h_tmp = tf.ReinterpretCast<half>();
            AscendC::Cast(h_tmp, i16_buf, AscendC::RoundMode::CAST_NONE, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(o0, h_tmp, AscendC::RoundMode::CAST_NONE, K);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
            AscendC::DataCopy(outGm[off], o0, K);

            if (step + 1 < n_rows) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
        }
    }

    // 1-shot contiguous scale write via MTE3 DataCopyPad
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID7);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID7);
    AscendC::DataCopyExtParams sp{1, static_cast<uint32_t>(n_rows * sizeof(float)), 0, 0, 0};
    AscendC::DataCopyPad(scaleGm[r_begin], scale_ub, sp);
    AscendC::PipeBarrier<PIPE_MTE3>();
}

extern "C" void launch_aiv_add_rmsnorm_dynamic_quant(
    uint32_t blockDim, void* stream,
    void* x_ptr, void* res_ptr, void* gamma_ptr,
    void* res_out_ptr, void* out_i8_ptr, void* scale_f32_ptr,
    uint32_t M, uint32_t K, float eps
) {
    aiv_add_rmsnorm_dynamic_quant_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(x_ptr),
        reinterpret_cast<uint8_t*>(res_ptr),
        reinterpret_cast<uint8_t*>(gamma_ptr),
        reinterpret_cast<uint8_t*>(res_out_ptr),
        reinterpret_cast<uint8_t*>(out_i8_ptr),
        reinterpret_cast<uint8_t*>(scale_f32_ptr),
        M, K, eps
    );
}
