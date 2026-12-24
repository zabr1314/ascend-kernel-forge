#pragma once
#include "kernel_operator.h"

static constexpr uint32_t FLAG_STRIDE_I32 = 16;  // 64B cacheline spacing (zero false sharing)
static constexpr uint64_t MAX_SPIN = 30000000ULL;
static constexpr uint16_t MIX_AIV_TO_AIC_FLAG = 6;
static constexpr uint32_t SWIGLU_CHUNK = 2048;   // 4KB FP16 / 8KB FP32 -> 54KB total UB << 192KB, supports any K%16==0!

template <typename T>
__aicore__ inline void gm_dcci(__gm__ T* addr) {
    AscendC::GlobalTensor<uint8_t> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(addr));
    __asm__ __volatile__("");
    AscendC::DataCacheCleanAndInvalid<uint8_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(g);
    __asm__ __volatile__("");
}

__aicore__ inline bool poll_and_clear_flag(__gm__ int32_t* addr) {
    for (uint64_t s = 0; s < MAX_SPIN; ++s) {
        gm_dcci(addr);
        if (*addr == 1) {
            *addr = 0;
            gm_dcci(addr);
            return true;
        }
        // ~0.15 us scalar backoff prevents 20 AIC cores from flooding L2 coherence directory
        for (volatile uint32_t d = 0; d < 64; ++d) {
            __asm__ __volatile__("");
        }
    }
    return false;
}

__aicore__ inline void record_ts_slot(__gm__ int64_t* ts_gm, uint32_t slot) {
    ts_gm[slot * 8] = AscendC::GetSystemCycle();
    gm_dcci(&ts_gm[slot * 8]);
}

__aicore__ inline void set_mte2_mte1(uint32_t id) {
    if (id == 0) AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
    else if (id == 1) AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);
    else if (id == 2) AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);
    else if (id == 3) AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID3);
    else if (id == 4) AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID4);
    else AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID5);
}

__aicore__ inline void wait_mte2_mte1(uint32_t id) {
    if (id == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
    else if (id == 1) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);
    else if (id == 2) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);
    else if (id == 3) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID3);
    else if (id == 4) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID4);
    else AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID5);
}

__aicore__ inline void set_mte1_mte2(uint32_t id) {
    if (id == 0) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    else if (id == 1) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
    else if (id == 2) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
    else if (id == 3) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
    else if (id == 4) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
    else AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
}

__aicore__ inline void wait_mte1_mte2(uint32_t id) {
    if (id == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
    else if (id == 1) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID1);
    else if (id == 2) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID2);
    else if (id == 3) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID3);
    else if (id == 4) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID4);
    else AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID5);
}

template <uint32_t SLOT>
__aicore__ inline void swiglu_compute_tile_pingpong(
    AscendC::GlobalTensor<half>& gateUpGm,
    AscendC::GlobalTensor<half>& outGm,
    AscendC::LocalTensor<half>& gate16,
    AscendC::LocalTensor<half>& up16,
    AscendC::LocalTensor<half>& out16,
    AscendC::LocalTensor<float>& gate_f,
    AscendC::LocalTensor<float>& up_f,
    AscendC::LocalTensor<float>& tmp_f,
    uint32_t tile_idx,
    uint32_t next2_tile_idx,
    bool has_next2,
    uint32_t K,
    uint32_t k_tiles
) {
    constexpr auto EV = (SLOT == 0) ? EVENT_ID0 : EVENT_ID1;
    uint32_t r = tile_idx / k_tiles;
    uint32_t kt = tile_idx - r * k_tiles;
    uint32_t k0 = kt * SWIGLU_CHUNK;
    uint32_t cur_k = (k0 + SWIGLU_CHUNK <= K) ? SWIGLU_CHUNK : (K - k0);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EV);
    AscendC::Cast(gate_f, gate16, AscendC::RoundMode::CAST_NONE, cur_k);
    AscendC::Cast(up_f, up16, AscendC::RoundMode::CAST_NONE, cur_k);

    if (has_next2) {
        uint32_t r2 = next2_tile_idx / k_tiles;
        uint32_t kt2 = next2_tile_idx - r2 * k_tiles;
        uint32_t k02 = kt2 * SWIGLU_CHUNK;
        uint32_t cur_k2 = (k02 + SWIGLU_CHUNK <= K) ? SWIGLU_CHUNK : (K - k02);
        uint64_t g_off2 = static_cast<uint64_t>(r2) * (2ULL * K) + k02;
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EV);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EV);
        AscendC::DataCopy(gate16, gateUpGm[g_off2], cur_k2);
        AscendC::DataCopy(up16, gateUpGm[g_off2 + K], cur_k2);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EV);
    }

    // FP32 SwiGLU: silu(gate) * up = (gate / (1 + exp(-gate))) * up — zero scalar bubbles!
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(tmp_f, gate_f, -1.0f, cur_k);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(tmp_f, tmp_f, cur_k);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(tmp_f, tmp_f, 1.0f, cur_k);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(gate_f, gate_f, tmp_f, cur_k);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(gate_f, gate_f, up_f, cur_k);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EV);
    AscendC::Cast(out16, gate_f, AscendC::RoundMode::CAST_RINT, cur_k);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EV);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EV);
    AscendC::DataCopy(outGm[static_cast<uint64_t>(r) * K + k0], out16, cur_k);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EV);
}

// 2D-Tiled (M x K) Ping-Pong AIV SwiGLU (gate_up: [M, 2*K] -> act: [M, K]):
//   - Zero cross-column reduction -> scales across up to 40 AIV cores even for small M!
//   - Fixed CHUNK=2048 (54KB UB << 192KB) -> works for arbitrary K (4096, 5120, 8192, 14336...)
//   - USE_HW_MIX_SYNC=false: AIV_ONLY Zero-Epoch MTE2/MTE3 flag broadcast
//   - USE_HW_MIX_SYNC=true : MIX_AIC_1_2 Native HW SyncAll<true>() + CrossCoreSetFlag<0x2, PIPE_MTE3>(6)
template <bool USE_HW_MIX_SYNC>
__aicore__ inline void aiv_swiglu_body(
    AscendC::TPipe& pipe,
    __gm__ uint8_t* gate_up_ptr,
    __gm__ uint8_t* act_ptr,
    __gm__ uint8_t* flags_ptr,
    __gm__ uint8_t* aiv_done_ptr,
    __gm__ uint8_t* err_ptr,
    __gm__ int64_t* ts_gm,
    uint32_t vbid,
    uint32_t vbnum,
    uint32_t M,
    uint32_t K,
    uint32_t publish_flags,
    uint32_t record_ts
) {
    if (record_ts && vbid == 0) record_ts_slot(ts_gm, 0);

    uint32_t k_tiles = (K + SWIGLU_CHUNK - 1) / SWIGLU_CHUNK;
    uint32_t total_tiles = M * k_tiles;
    uint32_t active_aivs = (total_tiles < vbnum) ? total_tiles : vbnum;
    if constexpr (!USE_HW_MIX_SYNC) {
        if (vbid >= active_aivs) return;
    }

    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_flag, buf_done_ub, buf_zero_ub;
    if constexpr (!USE_HW_MIX_SYNC) {
        pipe.InitBuffer(buf_flag, 20 * FLAG_STRIDE_I32 * sizeof(int32_t));
        pipe.InitBuffer(buf_done_ub, 40 * FLAG_STRIDE_I32 * sizeof(int32_t));
        pipe.InitBuffer(buf_zero_ub, 40 * FLAG_STRIDE_I32 * sizeof(int32_t));
        if (publish_flags) {
            auto flag_ub = buf_flag.Get<int32_t>();
            auto zero_ub = buf_zero_ub.Get<int32_t>();
            if (vbid == 0) {
                if (active_aivs > 1) {
                    AscendC::Duplicate<int32_t>(zero_ub, 0, active_aivs * FLAG_STRIDE_I32);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                for (uint32_t c = 0; c < 20; ++c) {
                    flag_ub.SetValue(c * FLAG_STRIDE_I32, 1);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
            } else {
                flag_ub.SetValue(0, 1);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
            }
        }
    }

    if (vbid < active_aivs) {
        uint32_t n_tiles = (total_tiles - 1 - vbid) / active_aivs + 1;

        AscendC::TBuf<AscendC::TPosition::VECCALC> buf_g0, buf_g1, buf_u0, buf_u1, buf_o0, buf_o1, buf_gf, buf_uf, buf_tf;
        pipe.InitBuffer(buf_g0, SWIGLU_CHUNK * sizeof(half));
        pipe.InitBuffer(buf_u0, SWIGLU_CHUNK * sizeof(half));
        pipe.InitBuffer(buf_o0, SWIGLU_CHUNK * sizeof(half));
        pipe.InitBuffer(buf_gf, SWIGLU_CHUNK * sizeof(float));
        pipe.InitBuffer(buf_uf, SWIGLU_CHUNK * sizeof(float));
        pipe.InitBuffer(buf_tf, SWIGLU_CHUNK * sizeof(float));
        if (n_tiles >= 2) {
            pipe.InitBuffer(buf_g1, SWIGLU_CHUNK * sizeof(half));
            pipe.InitBuffer(buf_u1, SWIGLU_CHUNK * sizeof(half));
            pipe.InitBuffer(buf_o1, SWIGLU_CHUNK * sizeof(half));
        }

        AscendC::GlobalTensor<half> gateUpGm, outGm;
        gateUpGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gate_up_ptr), static_cast<uint64_t>(M) * 2ULL * K);
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(act_ptr), static_cast<uint64_t>(M) * K);

        auto g0 = buf_g0.Get<half>();
        auto u0 = buf_u0.Get<half>();
        auto o0 = buf_o0.Get<half>();
        auto gf = buf_gf.Get<float>();
        auto uf = buf_uf.Get<float>();
        auto tf = buf_tf.Get<float>();

        if (n_tiles == 1) {
            uint32_t r = vbid / k_tiles;
            uint32_t kt = vbid - r * k_tiles;
            uint32_t k0 = kt * SWIGLU_CHUNK;
            uint32_t cur_k = (k0 + SWIGLU_CHUNK <= K) ? SWIGLU_CHUNK : (K - k0);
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
            AscendC::Cast(o0, gf, AscendC::RoundMode::CAST_RINT, cur_k);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(outGm[static_cast<uint64_t>(r) * K + k0], o0, cur_k);
        } else {
            auto g1 = buf_g1.Get<half>();
            auto u1 = buf_u1.Get<half>();
            auto o1 = buf_o1.Get<half>();

            // Pre-issue tile 0 and tile 1 into double buffers
            {
                uint32_t r0 = vbid / k_tiles;
                uint32_t kt0 = vbid - r0 * k_tiles;
                uint32_t k0 = kt0 * SWIGLU_CHUNK;
                uint32_t ck0 = (k0 + SWIGLU_CHUNK <= K) ? SWIGLU_CHUNK : (K - k0);
                uint64_t go0 = static_cast<uint64_t>(r0) * (2ULL * K) + k0;
                AscendC::DataCopy(g0, gateUpGm[go0], ck0);
                AscendC::DataCopy(u0, gateUpGm[go0 + K], ck0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            }
            {
                uint32_t t1 = vbid + active_aivs;
                uint32_t r1 = t1 / k_tiles;
                uint32_t kt1 = t1 - r1 * k_tiles;
                uint32_t k1 = kt1 * SWIGLU_CHUNK;
                uint32_t ck1 = (k1 + SWIGLU_CHUNK <= K) ? SWIGLU_CHUNK : (K - k1);
                uint64_t go1 = static_cast<uint64_t>(r1) * (2ULL * K) + k1;
                AscendC::DataCopy(g1, gateUpGm[go1], ck1);
                AscendC::DataCopy(u1, gateUpGm[go1 + K], ck1);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            }

            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);

            for (uint32_t step = 0; step < n_tiles; ++step) {
                uint32_t t_cur = vbid + step * active_aivs;
                uint32_t t_next2 = t_cur + 2 * active_aivs;
                bool has_next2 = (step + 2 < n_tiles);
                if ((step & 1) == 0) {
                    swiglu_compute_tile_pingpong<0>(
                        gateUpGm, outGm, g0, u0, o0, gf, uf, tf,
                        t_cur, t_next2, has_next2, K, k_tiles
                    );
                } else {
                    swiglu_compute_tile_pingpong<1>(
                        gateUpGm, outGm, g1, u1, o1, gf, uf, tf,
                        t_cur, t_next2, has_next2, K, k_tiles
                    );
                }
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        }
        AscendC::PipeBarrier<PIPE_MTE3>();
    }

    if (publish_flags) {
        if constexpr (USE_HW_MIX_SYNC) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID5);
            AscendC::SyncAll<true>();
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(MIX_AIV_TO_AIC_FLAG);
        } else {
            auto flag_ub = buf_flag.Get<int32_t>();
            auto done_ub = buf_done_ub.Get<int32_t>();
            auto zero_ub = buf_zero_ub.Get<int32_t>();
            AscendC::GlobalTensor<int32_t> doneGm;
            doneGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(aiv_done_ptr), 40 * FLAG_STRIDE_I32);
            if (vbid > 0) {
                AscendC::DataCopy(doneGm[vbid * FLAG_STRIDE_I32], flag_ub, 8);
                AscendC::PipeBarrier<PIPE_MTE3>();
            } else {
                if (active_aivs > 1) {
                    bool ok = false;
                    for (uint64_t s = 0; s < MAX_SPIN; ++s) {
                        if (s > 0) {
                            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID4);
                            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID4);
                        }
                        AscendC::DataCopy(done_ub, doneGm, active_aivs * FLAG_STRIDE_I32);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
                        bool all_ready = true;
                        for (uint32_t u = 1; u < active_aivs; ++u) {
                            if (done_ub.GetValue(u * FLAG_STRIDE_I32) != 1) {
                                all_ready = false;
                                break;
                            }
                        }
                        if (all_ready) {
                            ok = true;
                            break;
                        }
                        for (volatile uint32_t d = 0; d < 32; ++d) {
                            __asm__ __volatile__("");
                        }
                    }
                    if (!ok) {
                        __gm__ int32_t* err_gm = reinterpret_cast<__gm__ int32_t*>(err_ptr);
                        *err_gm = 2;
                        gm_dcci(err_gm);
                        return;
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
                }

                AscendC::GlobalTensor<int32_t> flagsGm;
                flagsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(flags_ptr), 20 * FLAG_STRIDE_I32);
                AscendC::DataCopy(flagsGm, flag_ub, 20 * FLAG_STRIDE_I32);
                if (active_aivs > 1) {
                    AscendC::DataCopy(doneGm, zero_ub, active_aivs * FLAG_STRIDE_I32);
                }
                AscendC::PipeBarrier<PIPE_MTE3>();
            }
        }
    }

    if (record_ts && vbid == 0) {
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        record_ts_slot(ts_gm, 1);
    }
}

template <uint32_t BM, uint32_t BK_L1, uint32_t BK_L0, uint32_t L1B_STAGES, uint32_t BN_CAP, bool RESIDENT_L1A, bool ALLOW_HW_MIX_WAIT, uint32_t L1A_STAGES = 2, bool HALF_K_L1A = false>
__aicore__ inline void aic_downproj_body(
    AscendC::TPipe& pipe,
    __gm__ uint8_t* act_ptr,
    __gm__ uint8_t* w_ptr,
    __gm__ uint8_t* y_ptr,
    __gm__ uint8_t* flags_ptr,
    __gm__ uint8_t* err_ptr,
    __gm__ int64_t* ts_gm,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t pdl_mode,
    uint32_t record_ts
) {
    uint32_t bid = AscendC::GetBlockIdx();
    uint32_t bnum = AscendC::GetBlockNum();

    if (record_ts && bid == 0) record_ts_slot(ts_gm, 2);

    uint32_t total_n_fracts = N / 16;
    uint32_t base_f = total_n_fracts / bnum;
    uint32_t rem_f = total_n_fracts % bnum;
    uint32_t my_f_start = bid * base_f + (bid < rem_f ? bid : rem_f);
    uint32_t my_f_count = base_f + (bid < rem_f ? 1 : 0);
    uint32_t my_n_start = my_f_start * 16;
    uint32_t my_n_total = my_f_count * 16;

    uint32_t num_n_tiles = (my_n_total + BN_CAP - 1) / BN_CAP;
    uint32_t num_m_tiles = (M + BM - 1) / BM;
    uint32_t num_k_l1 = K / BK_L1;
    constexpr uint32_t NUM_SUB = BK_L1 / BK_L0;
    uint32_t pref_k = (num_k_l1 < L1B_STAGES) ? num_k_l1 : L1B_STAGES;

    AscendC::TBuf<AscendC::TPosition::A1> buf_l1a;
    AscendC::TBuf<AscendC::TPosition::B1> buf_l1b;
    AscendC::TBuf<AscendC::TPosition::A2> buf_l0a;
    AscendC::TBuf<AscendC::TPosition::B2> buf_l0b;
    AscendC::TBuf<AscendC::TPosition::CO1> buf_l0c;

    constexpr uint32_t BK_A = HALF_K_L1A ? (BK_L1 / 2) : BK_L1;
    constexpr uint32_t L1A_ELEMS_TOTAL = RESIDENT_L1A ? (BM * 4096) : (L1A_STAGES * BM * BK_A);
    constexpr uint32_t L1A_SLOT_ELEMS = BM * BK_A;
    constexpr uint32_t L1B_SLOT_ELEMS = BN_CAP * BK_L1;
    constexpr uint32_t L0A_SLOT_ELEMS = 16384;
    constexpr uint32_t L0B_SLOT_ELEMS = 16384;

    static_assert(L1A_ELEMS_TOTAL * sizeof(half) + L1B_STAGES * L1B_SLOT_ELEMS * sizeof(half) <= 512 * 1024, "L1 > 512KB!");
    static_assert(!HALF_K_L1A || (!RESIDENT_L1A && L1A_STAGES == 1 && (NUM_SUB % 2 == 0)), "Invalid HALF_K_L1A config!");
    static_assert(BM * BK_L0 <= L0A_SLOT_ELEMS, "L0A > 32KB!");
    static_assert(BN_CAP * BK_L0 <= L0B_SLOT_ELEMS, "L0B > 32KB!");
    static_assert(BM * BN_CAP * sizeof(float) <= 128 * 1024, "L0C > 128KB!");

    pipe.InitBuffer(buf_l1a, L1A_ELEMS_TOTAL * sizeof(half));
    pipe.InitBuffer(buf_l1b, L1B_STAGES * L1B_SLOT_ELEMS * sizeof(half));
    pipe.InitBuffer(buf_l0a, 2 * L0A_SLOT_ELEMS * sizeof(half));
    pipe.InitBuffer(buf_l0b, 2 * L0B_SLOT_ELEMS * sizeof(half));
    pipe.InitBuffer(buf_l0c, BM * BN_CAP * sizeof(float));

    auto l1a_base = buf_l1a.Get<half>();
    auto l1b_base = buf_l1b.Get<half>();
    auto l0a_0 = buf_l0a.Get<half>()[0];
    auto l0a_1 = buf_l0a.Get<half>()[L0A_SLOT_ELEMS];
    auto l0b_0 = buf_l0b.Get<half>()[0];
    auto l0b_1 = buf_l0b.Get<half>()[L0B_SLOT_ELEMS];
    auto l0c = buf_l0c.Get<float>();

    AscendC::GlobalTensor<half> xGm, wGm, yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(act_ptr), static_cast<uint64_t>(M) * K);
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(w_ptr), static_cast<uint64_t>(N) * K);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y_ptr), static_cast<uint64_t>(M) * N);

    uint32_t first_bn = (my_n_total > BN_CAP) ? BN_CAP : my_n_total;
    bool prefetched_first = false;

    if (pdl_mode == 1 || pdl_mode == 2) {
        if (my_n_total > 0) {
            AscendC::Nd2NzParams pb;
            pb.ndNum = 1; pb.nValue = first_bn; pb.dValue = BK_L1;
            pb.srcNdMatrixStride = 0; pb.srcDValue = K;
            pb.dstNzC0Stride = first_bn; pb.dstNzNStride = 1; pb.dstNzMatrixStride = 0;
            for (uint32_t kt = 0; kt < pref_k; ++kt) {
                uint64_t w_off = static_cast<uint64_t>(my_n_start) * K + static_cast<uint64_t>(kt) * BK_L1;
                AscendC::DataCopy(l1b_base[kt * L1B_SLOT_ELEMS], wGm[w_off], pb);
                set_mte2_mte1(kt);
            }
            prefetched_first = true;
        }
        if (record_ts && bid == 0) record_ts_slot(ts_gm, 3);

        if (pdl_mode == 1) {
            __gm__ int32_t* my_flag = reinterpret_cast<__gm__ int32_t*>(flags_ptr) + bid * FLAG_STRIDE_I32;
            if (!poll_and_clear_flag(my_flag)) {
                __gm__ int32_t* err_gm = reinterpret_cast<__gm__ int32_t*>(err_ptr);
                *err_gm = 1;
                gm_dcci(err_gm);
                return;
            }
        } else {
            if constexpr (ALLOW_HW_MIX_WAIT) {
                AscendC::CrossCoreWaitFlag(MIX_AIV_TO_AIC_FLAG);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID6);
        if (record_ts && bid == 0) record_ts_slot(ts_gm, 4);
    }

    if (my_n_total == 0) return;

    for (uint32_t mt = 0; mt < num_m_tiles; ++mt) {
        uint32_t m0 = mt * BM;
        uint32_t cur_m = (m0 + BM <= M) ? BM : (M - m0);

        if constexpr (RESIDENT_L1A) {
            AscendC::Nd2NzParams pa_all;
            pa_all.ndNum = 1; pa_all.nValue = cur_m; pa_all.dValue = K;
            pa_all.srcNdMatrixStride = 0; pa_all.srcDValue = K;
            pa_all.dstNzC0Stride = BM; pa_all.dstNzNStride = 1; pa_all.dstNzMatrixStride = 0;
            AscendC::DataCopy(l1a_base, xGm[static_cast<uint64_t>(m0) * K], pa_all);
            set_mte2_mte1(5);
            wait_mte2_mte1(5);
        }

        AscendC::Nd2NzParams pa;
        pa.ndNum = 1; pa.nValue = cur_m; pa.dValue = BK_A;
        pa.srcNdMatrixStride = 0; pa.srcDValue = K;
        pa.dstNzC0Stride = BM; pa.dstNzNStride = 1; pa.dstNzMatrixStride = 0;

        for (uint32_t nt = 0; nt < num_n_tiles; ++nt) {
            uint32_t n_local = nt * BN_CAP;
            uint32_t cur_bn = (n_local + BN_CAP <= my_n_total) ? BN_CAP : (my_n_total - n_local);
            uint64_t n0 = static_cast<uint64_t>(my_n_start + n_local);

            AscendC::Nd2NzParams pb;
            pb.ndNum = 1; pb.nValue = cur_bn; pb.dValue = BK_L1;
            pb.srcNdMatrixStride = 0; pb.srcDValue = K;
            pb.dstNzC0Stride = cur_bn; pb.dstNzNStride = 1; pb.dstNzMatrixStride = 0;

            bool already_pref = prefetched_first && (mt == 0) && (nt == 0);
            if (!already_pref) {
                for (uint32_t kt = 0; kt < pref_k; ++kt) {
                    uint64_t w_off = n0 * K + static_cast<uint64_t>(kt) * BK_L1;
                    AscendC::DataCopy(l1b_base[kt * L1B_SLOT_ELEMS], wGm[w_off], pb);
                    set_mte2_mte1(kt);
                }
            }

            if constexpr (!RESIDENT_L1A && !HALF_K_L1A) {
                uint32_t a_pref = (num_k_l1 < L1A_STAGES) ? num_k_l1 : L1A_STAGES;
                for (uint32_t kt = 0; kt < a_pref; ++kt) {
                    uint64_t a_off = static_cast<uint64_t>(m0) * K + static_cast<uint64_t>(kt) * BK_L1;
                    AscendC::DataCopy(l1a_base[kt * L1A_SLOT_ELEMS], xGm[a_off], pa);
                    set_mte2_mte1(4 + kt);
                }
            }

            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);

            AscendC::LoadData2DParams la;
            la.repeatTimes = BK_L0 / 16; la.srcStride = BM / 16; la.sid = 0; la.dstGap = 0; la.ifTranspose = false; la.addrMode = 0;
            AscendC::LoadData2DParams lb;
            lb.startIndex = 0; lb.repeatTimes = (BK_L0 / 16) * (cur_bn / 16); lb.srcStride = 1; lb.sid = 0; lb.dstGap = 0; lb.ifTranspose = false; lb.addrMode = 0;
            AscendC::MmadParams mp;
            mp.m = BM; mp.n = cur_bn; mp.k = BK_L0; mp.unitFlag = 0; mp.cmatrixSource = false;

            for (uint32_t kt = 0; kt < num_k_l1; ++kt) {
                uint32_t b_slot = kt % L1B_STAGES;
                uint32_t a_slot = (L1A_STAGES == 1) ? 0 : (kt & 1);

                wait_mte2_mte1(b_slot);
                if constexpr (!RESIDENT_L1A && !HALF_K_L1A) {
                    wait_mte2_mte1(4 + a_slot);
                }

                auto l1b_cur = l1b_base[b_slot * L1B_SLOT_ELEMS];
                auto l1a_cur = RESIDENT_L1A ? l1a_base[kt * L1A_SLOT_ELEMS] : l1a_base[a_slot * L1A_SLOT_ELEMS];

                for (uint32_t sub = 0; sub < NUM_SUB; sub += 2) {
                    if constexpr (HALF_K_L1A) {
                        if (sub == 0 || sub == NUM_SUB / 2) {
                            uint64_t a_off = static_cast<uint64_t>(m0) * K + static_cast<uint64_t>(kt) * BK_L1 + static_cast<uint64_t>(sub) * BK_L0;
                            AscendC::DataCopy(l1a_base, xGm[a_off], pa);
                            set_mte2_mte1(4);
                            wait_mte2_mte1(4);
                        }
                    }
                    uint32_t a_sub0 = HALF_K_L1A ? (sub % (NUM_SUB / 2)) : sub;
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
                    {
                        auto l1a_sub = l1a_cur[a_sub0 * BK_L0 * BM];
                        #pragma unroll
                        for (uint32_t mb = 0; mb < BM / 16; ++mb) {
                            la.startIndex = mb;
                            AscendC::LoadData(l0a_0[mb * BK_L0 * 16], l1a_sub, la);
                        }
                        AscendC::LoadData(l0b_0, l1b_cur[sub * BK_L0 * cur_bn], lb);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID3);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID3);
                    mp.cmatrixInitVal = (kt == 0 && sub == 0);
                    AscendC::Mmad(l0c, l0a_0, l0b_0, mp);
                    if ((BM / 16) * (cur_bn / 16) < 10) AscendC::PipeBarrier<PIPE_M>();
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);

                    uint32_t a_sub1 = HALF_K_L1A ? ((sub + 1) % (NUM_SUB / 2)) : (sub + 1);
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
                    {
                        uint32_t sub1 = sub + 1;
                        auto l1a_sub1 = l1a_cur[a_sub1 * BK_L0 * BM];
                        #pragma unroll
                        for (uint32_t mb = 0; mb < BM / 16; ++mb) {
                            la.startIndex = mb;
                            AscendC::LoadData(l0a_1[mb * BK_L0 * 16], l1a_sub1, la);
                        }
                        AscendC::LoadData(l0b_1, l1b_cur[sub1 * BK_L0 * cur_bn], lb);
                    }
                    if constexpr (HALF_K_L1A) {
                        if (sub + 1 == NUM_SUB / 2 - 1 || sub + 1 == NUM_SUB - 1) {
                            set_mte1_mte2(4);
                            wait_mte1_mte2(4);
                        }
                    }
                    if (sub + 1 == NUM_SUB - 1) {
                        set_mte1_mte2(b_slot);
                        if constexpr (!RESIDENT_L1A && !HALF_K_L1A) {
                            set_mte1_mte2(4 + a_slot);
                        }
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID4);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID4);
                    mp.cmatrixInitVal = false;
                    AscendC::Mmad(l0c, l0a_1, l0b_1, mp);
                    if ((BM / 16) * (cur_bn / 16) < 10) AscendC::PipeBarrier<PIPE_M>();
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
                }

                wait_mte1_mte2(b_slot);
                if (kt + L1B_STAGES < num_k_l1) {
                    uint64_t w_off = n0 * K + static_cast<uint64_t>(kt + L1B_STAGES) * BK_L1;
                    AscendC::DataCopy(l1b_cur, wGm[w_off], pb);
                    set_mte2_mte1(b_slot);
                }

                if constexpr (!RESIDENT_L1A && !HALF_K_L1A) {
                    wait_mte1_mte2(4 + a_slot);
                    if (kt + L1A_STAGES < num_k_l1) {
                        uint64_t a_off = static_cast<uint64_t>(m0) * K + static_cast<uint64_t>(kt + L1A_STAGES) * BK_L1;
                        AscendC::DataCopy(l1a_cur, xGm[a_off], pa);
                        set_mte2_mte1(4 + a_slot);
                    }
                }
            }

            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);

            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);

            auto fixParams = AscendC::FixpipeParamsV220(cur_bn, cur_m, BM, N, false);
            fixParams.quantPre = QuantMode_t::F322F16;
            AscendC::Fixpipe<half, float, AscendC::CFG_ROW_MAJOR>(
                yGm[static_cast<uint64_t>(m0) * N + n0], l0c, fixParams
            );

            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        }
    }

    if (record_ts && bid == 0) record_ts_slot(ts_gm, 5);
}

template <bool ALLOW_HW_MIX_WAIT>
__aicore__ inline void dispatch_aic_downproj(
    AscendC::TPipe& pipe,
    __gm__ uint8_t* act_ptr,
    __gm__ uint8_t* w_ptr,
    __gm__ uint8_t* y_ptr,
    __gm__ uint8_t* flags_ptr,
    __gm__ uint8_t* err_ptr,
    __gm__ int64_t* ts_gm,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t pdl_mode,
    uint32_t record_ts
) {
    // Gen 1 Evolution (AscendKernelForge): When K >= 5120 && K % 512 == 0, wide HBM row stride (10-16 KB)
    // hurts 512B (BK_L1=256) bursts. Doubling BK_L1 -> 512 (1024B HBM bursts!) halves strided Nd2Nz commands
    // while staying <= 480 KB L1!
    if (M <= 16 && K <= 4096) {
        if (N <= 2560 && (K % 512 == 0)) {
            aic_downproj_body<16, 512, 128, 3, 128, true, ALLOW_HW_MIX_WAIT>(pipe, act_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
        } else if (N <= 4096) {
            aic_downproj_body<16, 256, 64, 3, 208, true, ALLOW_HW_MIX_WAIT>(pipe, act_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
        } else {
            aic_downproj_body<16, 256, 64, 2, 256, true, ALLOW_HW_MIX_WAIT>(pipe, act_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
        }
    } else if (M <= 16 && K > 4096 && (K % 512 == 0) && N <= 4096) {
        // 32KB L1A + 416KB L1B (2 stages * BK_L1=512 * BN=208) = 448KB <= 512KB!
        aic_downproj_body<16, 512, 64, 2, 208, false, ALLOW_HW_MIX_WAIT>(pipe, act_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
    } else if (M <= 32) {
        if (N <= 2560 && (K % 512 == 0)) {
            aic_downproj_body<32, 512, 128, 3, 128, false, ALLOW_HW_MIX_WAIT>(pipe, act_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
        } else if (N <= 4096 && K >= 5120 && (K % 512 == 0)) {
            // 64KB L1A + 416KB L1B (2 stages * BK_L1=512 * BN=208) = 480KB <= 512KB!
            aic_downproj_body<32, 512, 64, 2, 208, false, ALLOW_HW_MIX_WAIT>(pipe, act_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
        } else if (N <= 4096) {
            // Suggested by AscendKernelForge (akf suggest-tiles): 32KB L1A + 416KB L1B (4 stages) = 448KB <= 512KB!
            aic_downproj_body<32, 256, 64, 4, 208, false, ALLOW_HW_MIX_WAIT>(pipe, act_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
        } else {
            aic_downproj_body<32, 256, 64, 3, 256, false, ALLOW_HW_MIX_WAIT>(pipe, act_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
        }
    } else if (M <= 64) {
        if (N <= 2560) {
            aic_downproj_body<64, 256, 128, 4, 128, false, ALLOW_HW_MIX_WAIT>(pipe, act_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
        } else if (N <= 4096) {
            // Gen 2 Pareto Crossover: keep double-buffered L1A (L1A_STAGES=2) + 4-stage L1B (480KB <= 512KB);
            // Gen 1 proved single-buffered L1A_STAGES=1 stalls MTE1 by 5-11 us at M>=64.
            aic_downproj_body<64, 256, 64, 4, 208, false, ALLOW_HW_MIX_WAIT>(pipe, act_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
        } else {
            aic_downproj_body<64, 256, 64, 3, 256, false, ALLOW_HW_MIX_WAIT>(pipe, act_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
        }
    } else {
        if (N <= 2560) {
            aic_downproj_body<128, 256, 128, 4, 128, false, ALLOW_HW_MIX_WAIT>(pipe, act_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
        } else if (N <= 4096) {
            // Gen 2 Pareto Crossover: keep double-buffered L1A + 3-stage L1B (440KB <= 512KB)
            aic_downproj_body<128, 256, 64, 3, 208, false, ALLOW_HW_MIX_WAIT>(pipe, act_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
        } else {
            aic_downproj_body<128, 256, 64, 2, 256, false, ALLOW_HW_MIX_WAIT>(pipe, act_ptr, w_ptr, y_ptr, flags_ptr, err_ptr, ts_gm, M, N, K, pdl_mode, record_ts);
        }
    }
}
