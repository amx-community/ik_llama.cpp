// AMX-BF16 matrix multiplication, flash attention and indexer scores for prompt processing. See iqk_amx.cpp.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// weight types understood by iqk_amx_mul_mat (the caller maps ggml types to these)
#define IQK_AMX_Q8_0    1
#define IQK_AMX_Q8_0_R8 2
// BF16 rows packed into the tiles without rounding (MoE experts; dense BF16 uses the same packer via IQK_AMX_DEQ_BASE)
#define IQK_AMX_BF16    3
// any ggml type with to_float, dequantized to bf16 while packing: IQK_AMX_DEQ_BASE + ggml type
#define IQK_AMX_DEQ_BASE 1000
bool iqk_amx_deq_supported(int ggml_type);

// AMX usable in this process (compiled in, CPU + kernel permission granted, IK_AMX not "0")
bool iqk_amx_enabled(void);
// BF16 expert path usable (AMX enabled and IK_AMX_BF16 not "0")
bool iqk_amx_bf16_enabled(void);
// shape/type check for one matrix: N weight rows, K row length
bool iqk_amx_supports(int type, long N, long K);
// thread 0, before the barrier: make room for M x K bf16 activations
void iqk_amx_prepare(long M, long K);
// all threads, then a barrier: X (M rows of K f32, row stride x_row_bytes) -> shared bf16 buffer
void iqk_amx_convert(long M, long K, const char * X, size_t x_row_bytes, int ith, int nth);
// all threads, after the barrier: C (M rows, row stride c_row_bytes) = X * W^T for this thread's share of N
void iqk_amx_mul_mat(int type, long N, long M, long K, const void * W, size_t w_row_bytes,
                     float * C, size_t c_row_bytes, int ith, int nth);

// quality-check reference: exact f32 dequantization and fp32 FMA (slow), selected with IK_AMX_REF=1
void iqk_amx_ref_mul_mat(int type, long N, long M, long K, const void * W, size_t w_row_bytes,
                         const char * X, size_t x_row_bytes, float * C, size_t c_row_bytes, int ith, int nth);

// MoE fused gate/up for experts with >= min_rows rows in the ubatch (silu(gate) * up, no biases, optional clamp).
// thread 0, before a barrier: select experts, size the buffer; returns the number of gathered rows (0: nothing to do)
int64_t iqk_amx_moe_prepare(int n_as, const int64_t * counts, int min_rows, long N, long K, int nth);
// all threads, then a barrier: gather the selected experts' activation rows (bf16), rows = ggml mmid_row_mapping
void iqk_amx_moe_gather(const int64_t * counts, const void * rows, long rows_stride, int ne11,
                        const char * src1, size_t nb11, size_t nb12, long K, int ith, int nth);
// all threads: work items "expert x 32 output columns" from an atomic counter; writes silu(gate) * up rows of dst
void iqk_amx_moe_up_gate(int type, const int64_t * counts, const void * rows, long rows_stride,
                         long N, long K, const char * w_gate, const char * w_up, size_t nb02, size_t w_row_bytes,
                         float * dst, size_t nb1, size_t nb2, int ith, int nth);

// all threads (after gather + barrier): plain expert matmul (down projection)
void iqk_amx_moe_mul_mat(int type, const int64_t * counts, const void * rows, long rows_stride,
                         long N, long K, const char * w, size_t nb02, size_t w_row_bytes,
                         float * dst, size_t nb1, size_t nb2, int ith, int nth);

// Experts stored as IQ3_S / IQ4_XS / Q6_K / Q4_0 / Q5_0 / IQ4_NL take the Q8_0_R8 path: each work item first converts its
// 32 weight rows to Q8_0_R8 (exact int8 values, per-32 scale rounded to fp16); Q4_K / Q5_K go through Q8_1_R8 or, for
// Q4_K, straight into the tiles. IK_AMX_MOE_CONV=0 disables. N rows of length K.
bool iqk_amx_moe_conv_supported(int ggml_type, long N, long K);
// thread 0, before iqk_amx_moe_prepare: ggml type of the expert weights to convert, 0 for native Q8_0 / Q8_0_R8
void iqk_amx_moe_set_src(int ggml_type);
// thread 0, before iqk_amx_moe_up_gate: SwiGLU clamp (op_params[1] of MOE_FUSED_UP_GATE), 0 = none
void iqk_amx_moe_set_limit(float limit);

// quality-check reference for MoE (IK_AMX_REF=1): all experts, exact f32; w_up == NULL -> plain matmul, else silu(gate)*up
void iqk_amx_moe_ref(int type, int n_as, const int64_t * counts, const void * rows, long rows_stride,
                     long N, long K, const char * w_gate, const char * w_up, size_t nb02, size_t w_row_bytes,
                     int ne11, const char * src1, size_t nb11, size_t nb12,
                     float * dst, size_t nb1, size_t nb2, int ith, int nth);


// prompt-processing flash attention on AMX (see iqk_amx.cpp). iqk_amx_fa_min_rows: 0 = off (IK_AMX_FA=0 or AMX off)
int iqk_amx_fa_min_rows(void);
// all threads; returns false when not handled. idx (optional): [idx_ne0 x neq1] cell indices per query, -1 = unused
bool iqk_amx_flash_attn(bool kv_bf16, int Dk, int Dv, int neq1, int neq2, int nek1, int nek2,
        long stride_q, long nbq2, long stride_k, long nbk2, long stride_v, long nbv2, long stride_m,
        const void * q, const void * k, const void * v, const void * mask,
        const int32_t * idx, long idx_ne0, long idx_nb1,
        float scale, float * qkv, long nb1, int ne1, int ith, int nth);


// INDEXER_TOPK block scores on AMX (IK_AMX_TOPK=0 disables): prepare (thread 0) -> barrier -> pack (all) -> barrier -> scores
bool iqk_amx_idx_enabled(void);
void iqk_amx_idx_prepare(int nb, int D);
void iqk_amx_idx_pack(const void * k, long k_nb1, int nb, int D, int ith, int nth);
void iqk_amx_idx_scores(const void * q, long q_nb1, long q_nb2, int nh, const float * w, long w_nb1,
                        int t0, int nt, int D, int nb, float * out, long out_stride);

#ifdef __cplusplus
}
#endif
