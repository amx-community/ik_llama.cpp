// AMX-BF16 matrix multiplication for prompt processing (Sapphire Rapids and later).
//
// C[m][n] = sum_k X[m][k] * W[n][k], X = f32 activations (converted to bf16 once per call), W = weights dequantized
// to bf16 (Q8_0: q * d, rounded once) in the AMX B-tile layout, panel by panel so a panel stays in L2.
// Accumulation is fp32 in the tiles over the whole K, so there is no per-block rescaling.
// Numerics differ from the iqk VNNI path, which quantizes activations to Q8 per block of 32: here activations keep
// bf16 precision (8 mantissa bits) and each weight is rounded to bf16 once.
//
// Threading follows ggml: every thread calls iqk_amx_mul_mat with its ith/nth; the caller provides the barrier.

#include "iqk_amx.h"

#if defined(__AMX_TILE__) && defined(__AMX_BF16__) && defined(__AVX512BF16__) && defined(__AVX512F__)

#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <cmath>
#include <cstdio>
#include <vector>
#include <algorithm>

#include "ggml.h"

// iqk converters to Q8_0_R8 used by the MoE conversion path
bool iqk_convert_kquants_q8X_r8(int type, int n, const void * vx, size_t bx, void * vy, int nrc_x);   // iqk_gemm_kquants.cpp
bool iqk_amx_convert_iq3_s_q8_0_r8(int n, const void * vx, size_t bx, void * vy, int nrc_x);       // iqk_gemm_iquants.cpp
bool iqk_convert_legacy_quants_q8_0_r8(int type, int n, const void * vx, size_t bx, void * vy, int nrc_x); // iqk_gemm_legacy_quants.cpp

namespace {

constexpr int kQK = 32;
inline __m512 fa_exp(__m512 x);   // vector helpers, defined below
inline void transpose16(__m512i * r);
bool amx_ext_on();                // IK_AMX_EXT, defined below

struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[kQK];
};
static_assert(sizeof(BlockQ8_0) == 34, "block_q8_0 layout");

struct BlockQ8_0_R8 {
    uint16_t d[8];
    int8_t qs[8 * kQK];
};
static_assert(sizeof(BlockQ8_0_R8) == 8 * 34, "block_q8_0_r8 layout");

struct alignas(64) TileConfig {
    uint8_t palette_id;
    uint8_t start_row;
    uint8_t reserved[14];
    uint16_t colsb[16];
    uint8_t rows[16];
};

int g_amx_state = -1;  // -1 unknown, 0 off, 1 on
std::once_flag g_amx_once;

void amx_init() {
    const char * env = getenv("IK_AMX");
    if (env && env[0] == '0') { g_amx_state = 0; return; }
    // Linux: the process must ask for the AMX tile data state before the first tile instruction.
    constexpr long ARCH_REQ_XCOMP_PERM = 0x1023;
    constexpr long XFEATURE_XTILEDATA = 18;
    g_amx_state = syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) == 0 ? 1 : 0;
}

void tile_config_load() {
    TileConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.palette_id = 1;
    for (int t = 0; t < 8; ++t) { cfg.rows[t] = 16; cfg.colsb[t] = 64; }
    _tile_loadconfig(&cfg);
}

// Shared bf16 activation buffer, grown by thread 0 before the barrier.
uint16_t * g_xbuf = nullptr;
size_t g_xbuf_size = 0;

// Per-thread packed weight panel.
thread_local uint16_t * t_wbuf = nullptr;
thread_local size_t t_wbuf_size = 0;

uint16_t * thread_wbuf(size_t n) {
    if (n > t_wbuf_size) {
        free(t_wbuf);
        t_wbuf = (uint16_t *) aligned_alloc(64, (n * 2 + 63) / 64 * 64);
        t_wbuf_size = n;
    }
    return t_wbuf;
}

// 16 lanes x 4 int8 (lane n = weight row n, bytes = k0..k3) times per-row scale -> two B-tile rows (k pairs 0-1, 2-3).
inline void pack4(__m512i v, __m512 d, uint16_t * row01, uint16_t * row23, __m512i perm) {
    __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(v, 24), 24)), d);
    __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(v, 16), 24)), d);
    __m512 f2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(v, 8), 24)), d);
    __m512 f3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(v, 24)), d);
    // cvtne2ps: elements 0-15 from the second argument, 16-31 from the first; the permutation interleaves them so that
    // 32-bit lane n holds (k_even, k_odd) of row n, as TDPBF16PS expects.
    __m512i p01 = _mm512_permutexvar_epi16(perm, (__m512i) _mm512_cvtne2ps_pbh(f1, f0));
    __m512i p23 = _mm512_permutexvar_epi16(perm, (__m512i) _mm512_cvtne2ps_pbh(f3, f2));
    _mm512_store_si512((__m512i *) row01, p01);
    _mm512_store_si512((__m512i *) row23, p23);
}

inline __m512i interleave_perm() {
    alignas(64) uint16_t idx[32];
    for (int n = 0; n < 16; ++n) { idx[2 * n] = n; idx[2 * n + 1] = 16 + n; }
    return _mm512_load_si512((const __m512i *) idx);
}

// Packs weight rows [n0, n0+16) for k block ib into one B tile (16 rows of 64 bytes = 16 k pairs x 16 columns).
void pack_block_r8(const char * W, size_t row_size, int n0, int ib, uint16_t * tile, __m512i perm) {
    const BlockQ8_0_R8 * lo = (const BlockQ8_0_R8 *) (W + (size_t) n0 * row_size) + ib;
    const BlockQ8_0_R8 * hi = (const BlockQ8_0_R8 *) (W + (size_t) (n0 + 8) * row_size) + ib;
    __m512 d = _mm512_cvtph_ps(_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *) lo->d)),
                                                       _mm_loadu_si128((const __m128i *) hi->d), 1));
    for (int h = 0; h < 2; ++h) {        // k 0-15, 16-31
        for (int l = 0; l < 4; ++l) {    // 4 k per step
            __m512i v = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) (lo->qs + 128 * h + 32 * l))),
                                           _mm256_loadu_si256((const __m256i *) (hi->qs + 128 * h + 32 * l)), 1);
            int kk = 8 * h + 2 * l;      // k pair index inside the 32-k block
            pack4(v, d, tile + 32 * kk, tile + 32 * (kk + 1), perm);
        }
    }
}

// Q8_1_R8 (iqk's conversion target for Q4_K / Q5_K): per block of 32 and group of 8 rows, d[0..7] = scales, d[8..15] =
// offsets (-dmin * m), qs as in Q8_0_R8 with unsigned values 0..31; value = d[r] * q + d[8 + r].
struct BlockQ8_1_R8 {
    uint16_t d[16];
    int8_t qs[8 * kQK];
};
static_assert(sizeof(BlockQ8_1_R8) == 8 * 36, "block_q8_1_r8 layout");

inline void pack4_off(__m512i v, __m512 d, __m512 m, uint16_t * row01, uint16_t * row23, __m512i perm) {
    const __m512i lo = _mm512_set1_epi32(0xff);
    __m512 f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(v, lo)), d, m);
    __m512 f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(v, 8), lo)), d, m);
    __m512 f2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(v, 16), lo)), d, m);
    __m512 f3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(v, 24)), d, m);
    __m512i p01 = _mm512_permutexvar_epi16(perm, (__m512i) _mm512_cvtne2ps_pbh(f1, f0));
    __m512i p23 = _mm512_permutexvar_epi16(perm, (__m512i) _mm512_cvtne2ps_pbh(f3, f2));
    _mm512_store_si512((__m512i *) row01, p01);
    _mm512_store_si512((__m512i *) row23, p23);
}

void pack_block_r81(const char * W, size_t row_size, int n0, int ib, uint16_t * tile, __m512i perm) {
    const BlockQ8_1_R8 * lo = (const BlockQ8_1_R8 *) (W + (size_t) n0 * row_size) + ib;
    const BlockQ8_1_R8 * hi = (const BlockQ8_1_R8 *) (W + (size_t) (n0 + 8) * row_size) + ib;
    __m512 d = _mm512_cvtph_ps(_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *) lo->d)),
                                                       _mm_loadu_si128((const __m128i *) hi->d), 1));
    __m512 m = _mm512_cvtph_ps(_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *) (lo->d + 8))),
                                                       _mm_loadu_si128((const __m128i *) (hi->d + 8)), 1));
    for (int h = 0; h < 2; ++h) {
        for (int l = 0; l < 4; ++l) {
            __m512i v = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) (lo->qs + 128 * h + 32 * l))),
                                           _mm256_loadu_si256((const __m256i *) (hi->qs + 128 * h + 32 * l)), 1);
            int kk = 8 * h + 2 * l;
            pack4_off(v, d, m, tile + 32 * kk, tile + 32 * (kk + 1), perm);
        }
    }
}

// Q4_K straight into a B tile (no Q8_1_R8 step): rows [n0, n0+16) of a Q4_K matrix, k block ib = sub-block ib % 8 of
// super-block ib / 8. value = d * sc * q - dmin * m; the 32 values of sub-block j are the low (j even) or high (j odd)
// nibbles of qs[32 * (j / 2) .. + 31].
struct BlockQ4K { uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[128]; };
static_assert(sizeof(BlockQ4K) == 144, "block_q4_K layout");

inline void q4k_scale_min(int j, const uint8_t * q, int & sc, int & m) {
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

void pack_block_q4k(const char * W, size_t row_size, int n0, int ib, uint16_t * tile, __m512i perm) {
    const int isb = ib / 8, j = ib % 8;
    const char * base = W + (size_t) n0 * row_size + (size_t) isb * sizeof(BlockQ4K);
    alignas(64) float dd[16], mm[16];
    for (int n = 0; n < 16; ++n) {
        const BlockQ4K * x = (const BlockQ4K *) (base + n * row_size);
        int sc, m;
        q4k_scale_min(j, x->scales, sc, m);
        dd[n] = _cvtsh_ss(x->d) * (float) sc;
        mm[n] = -_cvtsh_ss(x->dmin) * (float) m;
    }
    const __m512 d = _mm512_load_ps(dd), mv = _mm512_load_ps(mm);
    const __m512i rows = _mm512_mullo_epi32(_mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
                                            _mm512_set1_epi32((int) row_size));
    const char * q = base + offsetof(BlockQ4K, qs) + 32 * (j / 2);
    const int shift = 4 * (j % 2);
    const __m512i m4 = _mm512_set1_epi32(0x0F0F0F0F);
    for (int g = 0; g < 8; ++g) {
        __m512i v = _mm512_and_si512(_mm512_srli_epi32(_mm512_i32gather_epi32(rows, q + 4 * g, 1), shift), m4);
        pack4_off(v, d, mv, tile + 32 * (2 * g), tile + 32 * (2 * g + 1), perm);
    }
}

// A whole Q4_K super-block (8 k blocks) of rows [n0, n0+16): the tile of k block 8 * isb + j goes to tile0 + j * tstride.
// Scales decoded once per row; qs read as two 64-byte rows per 16 rows and transposed (no gathers).
void pack_sb_q4k(const char * W, size_t row_size, int n0, int isb, uint16_t * tile0, size_t tstride, __m512i perm) {
    const char * base = W + (size_t) n0 * row_size + (size_t) isb * sizeof(BlockQ4K);
    alignas(64) float dd[8][16], mm[8][16];
    for (int n = 0; n < 16; ++n) {
        const BlockQ4K * x = (const BlockQ4K *) (base + n * row_size);
        const float d = _cvtsh_ss(x->d), dm = _cvtsh_ss(x->dmin);
        for (int j = 0; j < 8; ++j) { int sc, m; q4k_scale_min(j, x->scales, sc, m); dd[j][n] = d * (float) sc; mm[j][n] = -dm * (float) m; }
    }
    const __m512i m4 = _mm512_set1_epi32(0x0F0F0F0F);
    for (int pp = 0; pp < 2; ++pp) {           // qs bytes 64 pp .. + 63 = sub-blocks 4 pp .. 4 pp + 3
        __m512i r[16];
        for (int n = 0; n < 16; ++n) r[n] = _mm512_loadu_si512((const void *) (base + n * row_size + offsetof(BlockQ4K, qs) + 64 * pp));
        transpose16(r);                        // r[g] lane n = dword g of row n
        for (int h2 = 0; h2 < 2; ++h2) {       // 32-byte half p = 2 pp + h2: dwords 8 h2 .. 8 h2 + 7
            for (int h = 0; h < 2; ++h) {      // low / high nibbles -> sub-block j = 2 p + h
                const int j = 2 * (2 * pp + h2) + h;
                const __m512 d = _mm512_load_ps(dd[j]), mv = _mm512_load_ps(mm[j]);
                uint16_t * tile = tile0 + j * tstride;
                for (int g = 0; g < 8; ++g) {
                    __m512i v = _mm512_and_si512(_mm512_srli_epi32(r[8 * h2 + g], 4 * h), m4);
                    pack4_off(v, d, mv, tile + 32 * (2 * g), tile + 32 * (2 * g + 1), perm);
                }
            }
        }
    }
}

void pack_block_q8(const char * W, size_t row_size, int n0, int ib, uint16_t * tile, __m512i perm) {
    alignas(64) float dd[16];
    const char * base = W + (size_t) n0 * row_size + (size_t) ib * sizeof(BlockQ8_0);
    for (int n = 0; n < 16; ++n) {
        uint16_t h = ((const BlockQ8_0 *) (base + n * row_size))->d;
        dd[n] = _cvtsh_ss(h);
    }
    __m512 d = _mm512_load_ps(dd);
    __m512i rows = _mm512_mullo_epi32(_mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
                                      _mm512_set1_epi32((int) row_size));
    for (int g = 0; g < 8; ++g) {        // 4 k per step, k = 4g..4g+3
        __m512i v = _mm512_i32gather_epi32(rows, base + 2 + 4 * g, 1);
        pack4(v, d, tile + 32 * (2 * g), tile + 32 * (2 * g + 1), perm);
    }
}

// IQ4_XS -> Q8_0_R8: the 16 non-linear levels are int8 already, the per-32 scale is d * (ls - 32) rounded to fp16.
// Q8_0_R8 stores, per block of 32 and group of 8 rows, values 4l..4l+3 of row k at bytes 32l + 4k (+128 for 16..31).
struct BlockIQ4XS { uint16_t d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; };
static_assert(sizeof(BlockIQ4XS) == 136, "block_iq4_xs layout");
alignas(16) const int8_t kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

void convert_iq4_xs_q8_0_r8(int K, const char * vx, size_t bx, char * vy, int nrc_x) {
    const __m128i table = _mm_load_si128((const __m128i *) kIQ4NL);
    const __m128i m4 = _mm_set1_epi8(0xf);
    BlockQ8_0_R8 * y = (BlockQ8_0_R8 *) vy;
    for (int ix = 0; ix < nrc_x; ix += 8) {
        for (int i = 0; i < K / 256; ++i) {
            for (int k = 0; k < 8; ++k) {
                const BlockIQ4XS * x = (const BlockIQ4XS *) (vx + (size_t) (ix + k) * bx) + i;
                const float d = _cvtsh_ss(x->d);
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((x->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((x->scales_h >> 2 * ib) & 3) << 4);
                    y[ib].d[k] = _cvtss_sh(d * (float) (ls - 32), _MM_FROUND_TO_NEAREST_INT);
                    const __m128i q = _mm_loadu_si128((const __m128i *) (x->qs + 16 * ib));
                    alignas(16) uint32_t b[8];
                    _mm_store_si128((__m128i *) b, _mm_shuffle_epi8(table, _mm_and_si128(q, m4)));
                    _mm_store_si128((__m128i *) b + 1, _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(q, 4), m4)));
                    uint32_t * q8 = (uint32_t *) y[ib].qs;
                    for (int l = 0; l < 4; ++l) { q8[8 * l + k] = b[l]; q8[8 * l + k + 32] = b[l + 4]; }
                }
            }
            y += 8;
        }
    }
}


// B tiles from 16 weight rows of any type with to_float. The rows are dequantized once into a per-thread f32 cache
// keyed by (W, n0) and every k block of them is then packed from there.
thread_local float * t_deq = nullptr;
thread_local size_t t_deq_cap = 0;
thread_local const char * t_deq_w = nullptr;
thread_local int t_deq_n0 = -1;
thread_local long t_deq_k = 0;
void pack_block_deq(int gtype, const char * W, size_t row_size, int n0, int ib, long K, uint16_t * tile) {
    if (t_deq_w != W || t_deq_n0 != n0 || t_deq_k != K) {
        if ((size_t) (16 * K) > t_deq_cap) { free(t_deq); t_deq = (float *) aligned_alloc(64, 16 * K * 4); t_deq_cap = 16 * K; }
        const ggml_type_traits_t tt = ggml_internal_get_type_traits((enum ggml_type) gtype);
        for (int n = 0; n < 16; ++n) tt.to_float(W + (size_t) (n0 + n) * row_size, t_deq + n * K, K);
        t_deq_w = W; t_deq_n0 = n0; t_deq_k = K;
    }
    alignas(64) uint32_t tmp[16 * 16];   // [row n][k pair]
    for (int n = 0; n < 16; ++n) {
        const float * f = t_deq + n * K + 32 * ib;
        _mm512_store_si512((__m512i *) (tmp + 16 * n), (__m512i) _mm512_cvtne2ps_pbh(_mm512_loadu_ps(f + 16), _mm512_loadu_ps(f)));
    }
    const __m512i col = _mm512_mullo_epi32(_mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), _mm512_set1_epi32(16));
    for (int kk = 0; kk < 16; ++kk) {    // tile row kk: lane n = (k 2kk, k 2kk+1) of row n
        _mm512_store_si512((__m512i *) (tile + 32 * kk), _mm512_i32gather_epi32(_mm512_add_epi32(col, _mm512_set1_epi32(kk)), (const void *) tmp, 4));
    }
}
inline void pack_any(int type, const char * W, size_t row_size, int n0, int ib, long K, uint16_t * tile, __m512i perm) {
    if (type >= IQK_AMX_DEQ_BASE) pack_block_deq(type - IQK_AMX_DEQ_BASE, W, row_size, n0, ib, K, tile);
    else if (type == IQK_AMX_Q8_0_R8) pack_block_r8(W, row_size, n0, ib, tile, perm);
    else pack_block_q8(W, row_size, n0, ib, tile, perm);
}

// Q8_0, two k blocks of rows [n0, n0+16) at once without gathers: the 2 x 32 quants of a row in one zmm, 16 rows
// transposed; the same values and scales as pack_block_q8, so the same tiles bit for bit.
void pack_pair_q8(const char * W, size_t row_size, int n0, int ib, uint16_t * tile_a, uint16_t * tile_b, __m512i perm) {
    const char * base = W + (size_t) n0 * row_size + (size_t) ib * sizeof(BlockQ8_0);
    alignas(64) float da[16], db[16];
    __m512i r[16];
    for (int n = 0; n < 16; ++n) {
        const BlockQ8_0 * x = (const BlockQ8_0 *) (base + n * row_size);
        da[n] = _cvtsh_ss(x[0].d); db[n] = _cvtsh_ss(x[1].d);
        r[n] = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) x[0].qs)),
                                  _mm256_loadu_si256((const __m256i *) x[1].qs), 1);
    }
    transpose16(r);                            // r[g] lane n: dword g of row n (g < 8: block ib, else ib + 1)
    const __m512 d0 = _mm512_load_ps(da), d1 = _mm512_load_ps(db);
    for (int g = 0; g < 8; ++g) {
        pack4(r[g], d0, tile_a + 32 * (2 * g), tile_a + 32 * (2 * g + 1), perm);
        pack4(r[8 + g], d1, tile_b + 32 * (2 * g), tile_b + 32 * (2 * g + 1), perm);
    }
}

// IK_AMX_PACK2=0: pack_rows16 falls back to one pack_any per k block
static bool pack2_on() {
    static int on = -1;
    if (on < 0) { const char * e = getenv("IK_AMX_PACK2"); on = (!e || atoi(e) != 0) && amx_ext_on(); }
    return on;
}

// All kblk B tiles of weight rows [n0, n0+16): tile of k block ib at tile0 + ib * tstride. Q8_0 in pairs of k blocks,
// Q4_K (dense, deq path) by super-blocks, the rest one block at a time.
void pack_rows16(int type, const char * W, size_t row_size, int n0, long K, uint16_t * tile0, size_t tstride, __m512i perm) {
    const long kblk = K / 32;
    long ib = 0;
    if (pack2_on()) {
        if (type == IQK_AMX_Q8_0) {
            for (; ib + 1 < kblk; ib += 2) pack_pair_q8(W, row_size, n0, (int) ib, tile0 + ib * tstride, tile0 + (ib + 1) * tstride, perm);
        } else if (type == IQK_AMX_DEQ_BASE + GGML_TYPE_Q4_K) {
            for (; ib + 8 <= kblk; ib += 8) pack_sb_q4k(W, row_size, n0, (int) (ib / 8), tile0 + ib * tstride, tstride, perm);
        }
    }
    for (; ib < kblk; ++ib) pack_any(type, W, row_size, n0, (int) ib, K, tile0 + ib * tstride, perm);
}

// Q4_K / Q5_K convert to Q8_1_R8 (scale + offset per 32), everything else in the conversion list to Q8_0_R8
inline bool conv_to_q81(int src_type) { return src_type == GGML_TYPE_Q4_K || src_type == GGML_TYPE_Q5_K; }

// B tile from converted rows: Q8_1_R8 for Q4_K / Q5_K sources, else Q8_0_R8 (src_type 0) or Q8_0 (native, type)
// IK_AMX_Q4K_DIRECT=0: Q4_K experts through Q8_1_R8 (iqk converter) instead of straight from Q4_K
static bool q4k_direct_on() {
    static int on = -1;
    if (on < 0) { const char * e = getenv("IK_AMX_Q4K_DIRECT"); on = !e || atoi(e) != 0; }
    return on;
}
inline bool moe_direct(int src_type) { return src_type == GGML_TYPE_Q4_K && q4k_direct_on(); }

inline void pack_moe(int type, int src_type, const char * W, size_t row_size, int n0, int ib, uint16_t * tile, __m512i perm) {
    if (moe_direct(src_type)) pack_block_q4k(W, row_size, n0, ib, tile, perm);
    else if (conv_to_q81(src_type)) pack_block_r81(W, row_size, n0, ib, tile, perm);
    else if (type == IQK_AMX_Q8_0_R8) pack_block_r8(W, row_size, n0, ib, tile, perm);
    else pack_block_q8(W, row_size, n0, ib, tile, perm);
}

// The 32 weight rows [r0, r0 + 32) of an expert as Q8_0_R8 / Q8_1_R8 in a per-thread buffer (slot: gate / up);
// row stride -> rb
thread_local std::vector<char> t_conv[2];
const char * moe_conv_rows(int src_type, const char * w, size_t w_row_bytes, long r0, long K, int slot, size_t & rb) {
    rb = (size_t) (K / 32) * (conv_to_q81(src_type) ? sizeof(BlockQ8_1_R8) / 8 : sizeof(BlockQ8_0));
    std::vector<char> & buf = t_conv[slot];
    if (buf.size() < 32 * rb) buf.resize(32 * rb);
    const char * src = w + (size_t) r0 * w_row_bytes;
    switch (src_type) {
        case GGML_TYPE_IQ3_S:  iqk_amx_convert_iq3_s_q8_0_r8((int) K, src, w_row_bytes, buf.data(), 32); break;
        case GGML_TYPE_IQ4_XS: convert_iq4_xs_q8_0_r8((int) K, src, w_row_bytes, buf.data(), 32); break;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:   iqk_convert_kquants_q8X_r8(src_type, (int) K, src, w_row_bytes, buf.data(), 32); break;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_IQ4_NL: iqk_convert_legacy_quants_q8_0_r8(src_type, (int) K, src, w_row_bytes, buf.data(), 32); break;
        default: GGML_ABORT("iqk_amx: no Q8_0_R8 conversion for type %d", src_type);
    }
    return buf.data();
}

}  // namespace

// IK_AMX_EXT=0: the later type additions off (Q4_K / Q5_K / Q4_0 / Q5_0 / IQ4_NL experts, dense Q4_0 / Q4_1 / Q5_0 /
// Q5_1, dense K % 32 instead of K % 256, paired Q8_0 / Q4_K packing, vector SiLU in the MoE epilogue)
namespace {
bool amx_ext_on() {
    static int on = -1;
    if (on < 0) { const char * e = getenv("IK_AMX_EXT"); on = !e || atoi(e) != 0; }
    return on;
}
}  // namespace

extern "C" bool iqk_amx_enabled(void) {
    std::call_once(g_amx_once, amx_init);
    return g_amx_state == 1;
}

extern "C" bool iqk_amx_deq_supported(int t) {
    static int on = -1;
    if (on < 0) { const char * e = getenv("IK_AMX_DEQ"); on = !e || atoi(e) != 0; }
    if (!on) return false;
    switch (t) {
        case GGML_TYPE_IQ1_M: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ4_XS: case GGML_TYPE_IQ4_NL: case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_Q2_0:
        case GGML_TYPE_BF16:   // not F16: bf16 tiles lose its precision (2e-3 against 3e-7)
            return ggml_internal_get_type_traits((enum ggml_type) t).to_float != nullptr;
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1:   // blocks of 32 (IK_AMX_EXT)
            return amx_ext_on() && ggml_internal_get_type_traits((enum ggml_type) t).to_float != nullptr;
        default: return false;
    }
}

extern "C" bool iqk_amx_supports(int type, long N, long K) {
    if (!iqk_amx_enabled()) return false;
    if (type >= IQK_AMX_DEQ_BASE) {
        const int t = type - IQK_AMX_DEQ_BASE;
        const long kq = amx_ext_on() ? std::max<long>(32, ggml_blck_size((enum ggml_type) t)) : 256;
        return iqk_amx_deq_supported(t) && N % 32 == 0 && K % kq == 0;
    }
    if (type != IQK_AMX_Q8_0 && type != IQK_AMX_Q8_0_R8) return false;
    return N % 32 == 0 && K % 32 == 0;
}

extern "C" void iqk_amx_prepare(long M, long K) {
    long Mpad = (M + 31) / 32 * 32;
    size_t need = (size_t) Mpad * K;
    if (need > g_xbuf_size) {
        free(g_xbuf);
        g_xbuf = (uint16_t *) aligned_alloc(64, (need * 2 + 63) / 64 * 64);
        g_xbuf_size = need;
    }
}

// Activations are stored in tile order: tile (row block of 16, k block of 32) = 16 x 32 bf16 = 1 KiB contiguous,
// so a tile load reads 16 consecutive 64-byte lines instead of 16 lines K*2 bytes apart.
static inline uint16_t * tile_row(uint16_t * base, long row, long kb, long kblk) {
    return base + ((row / 16) * kblk + kb) * 512 + (row % 16) * 32;
}

static inline void convert_row(const float * x, long K, uint16_t * base, long row) {
    const long kblk = K / 32;
    for (long kb = 0; kb < kblk; ++kb) {
        __m512bh b = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(x + 32 * kb + 16), _mm512_loadu_ps(x + 32 * kb));
        _mm512_store_si512((__m512i *) tile_row(base, row, kb, kblk), (__m512i) b);
    }
}

extern "C" void iqk_amx_convert(long M, long K, const char * X, size_t x_row_bytes, int ith, int nth) {
    long Mpad = (M + 31) / 32 * 32;
    const long kblk = K / 32;
    for (long m = ith; m < Mpad; m += nth) {
        if (m >= M) {
            for (long kb = 0; kb < kblk; ++kb) _mm512_store_si512((__m512i *) tile_row(g_xbuf, m, kb, kblk), _mm512_setzero_si512());
            continue;
        }
        convert_row((const float *) (X + m * x_row_bytes), K, g_xbuf, m);
    }
}

namespace {

// Small N: thread ith takes a contiguous range of the nblk x mblk (column block, 32-row block) pairs in column-major
// order, repacking B only when the column block changes (at most twice per thread when nblk < nth).
void mul_mat_small_n(int type, long N, long M, long K, const void * W, size_t w_row_bytes,
                     float * C, size_t c_row_bytes, int ith, int nth) {
    const long nblk = N / 32, kblk = K / 32;
    const long mblk = (M + 31) / 32;
    const long total = nblk * mblk;
    const long w0 = total * ith / nth, w1 = total * (ith + 1) / nth;
    if (w0 >= w1) return;
    const __m512i perm = interleave_perm();
    uint16_t * wp = thread_wbuf((size_t) kblk * 2 * 512);
    alignas(64) float tmp[16 * 16];
    tile_config_load();
    long packed = -1;
    for (long w = w0; w < w1; ++w) {
        const long b = w / mblk, m = (w % mblk) * 32;
        if (b != packed) {
            for (int t = 0; t < 2; ++t)
                pack_rows16(type, (const char *) W, w_row_bytes, (int) (32 * b + 16 * t), K, wp + t * 512, 2 * 512, perm);
            packed = b;
        }
        const uint16_t * a0 = g_xbuf + (m / 16) * kblk * 512;
        const uint16_t * a1 = a0 + kblk * 512;
        _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
        for (long ib = 0; ib < kblk; ++ib) {
            _tile_loadd(4, a0 + ib * 512, 64);
            _tile_loadd(5, a1 + ib * 512, 64);
            _tile_loadd(6, wp + (ib * 2 + 0) * 512, 64);
            _tile_loadd(7, wp + (ib * 2 + 1) * 512, 64);
            _tile_dpbf16ps(0, 4, 6);
            _tile_dpbf16ps(1, 4, 7);
            _tile_dpbf16ps(2, 5, 6);
            _tile_dpbf16ps(3, 5, 7);
        }
        for (int i = 0; i < 2; ++i) {
            long r0 = m + 16 * i;
            for (int j = 0; j < 2; ++j) {
                float * c = (float *) ((char *) C + r0 * c_row_bytes) + 32 * b + 16 * j;
                if (r0 + 16 <= M) {
                    if (i == 0 && j == 0) _tile_stored(0, c, c_row_bytes);
                    if (i == 0 && j == 1) _tile_stored(1, c, c_row_bytes);
                    if (i == 1 && j == 0) _tile_stored(2, c, c_row_bytes);
                    if (i == 1 && j == 1) _tile_stored(3, c, c_row_bytes);
                } else if (r0 < M) {
                    if (i == 0 && j == 0) _tile_stored(0, tmp, 64);
                    if (i == 0 && j == 1) _tile_stored(1, tmp, 64);
                    if (i == 1 && j == 0) _tile_stored(2, tmp, 64);
                    if (i == 1 && j == 1) _tile_stored(3, tmp, 64);
                    for (long r = r0; r < M; ++r) memcpy((char *) C + r * c_row_bytes + (32 * b + 16 * j) * 4, tmp + (r - r0) * 16, 64);
                }
            }
        }
    }
    _tile_release();
}

}  // namespace

extern "C" void iqk_amx_mul_mat(int type, long N, long M, long K, const void * W, size_t w_row_bytes,
                                float * C, size_t c_row_bytes, int ith, int nth) {
    const long nblk = N / 32;
    static int small_n = -1;
    if (small_n < 0) { const char * e = getenv("IK_AMX_SMALLN"); small_n = e ? atoi(e) : 1; }
    if (small_n && nblk < 2 * nth) { mul_mat_small_n(type, N, M, K, W, w_row_bytes, C, c_row_bytes, ith, nth); return; }
    const long b0 = nblk * ith / nth, b1 = nblk * (ith + 1) / nth;
    if (b0 >= b1) return;
    const long Mpad = (M + 31) / 32 * 32;
    const long kblk = K / 32;
    // a panel of P 32-row blocks: 2 tiles x 1 KiB per k block each; keep it near 1 MiB so it stays in L2
    long P = (1L << 20) / (kblk * 2048);
    if (P < 1) P = 1;
    const __m512i perm = interleave_perm();
    tile_config_load();
    alignas(64) float tmp[16 * 16];
    for (long p0 = b0; p0 < b1; p0 += P) {
        long p1 = p0 + P < b1 ? p0 + P : b1;
        uint16_t * wp = thread_wbuf((size_t) (p1 - p0) * kblk * 2 * 512);
        for (long b = p0; b < p1; ++b) {
            for (int t = 0; t < 2; ++t)
                pack_rows16(type, (const char *) W, w_row_bytes, (int) (32 * b + 16 * t), K, wp + ((b - p0) * kblk * 2 + t) * 512, 2 * 512, perm);
        }
        for (long m = 0; m < Mpad; m += 32) {
            const uint16_t * a0 = g_xbuf + (m / 16) * kblk * 512;
            const uint16_t * a1 = a0 + kblk * 512;
            for (long b = p0; b < p1; ++b) {
                const uint16_t * bp = wp + (b - p0) * kblk * 2 * 512;
                _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
                for (long ib = 0; ib < kblk; ++ib) {
                    _tile_loadd(4, a0 + ib * 512, 64);
                    _tile_loadd(5, a1 + ib * 512, 64);
                    _tile_loadd(6, bp + (ib * 2 + 0) * 512, 64);
                    _tile_loadd(7, bp + (ib * 2 + 1) * 512, 64);
                    _tile_dpbf16ps(0, 4, 6);
                    _tile_dpbf16ps(1, 4, 7);
                    _tile_dpbf16ps(2, 5, 6);
                    _tile_dpbf16ps(3, 5, 7);
                }
                // C tile (i, j): rows m + 16 i, columns 32 b + 16 j
                for (int i = 0; i < 2; ++i) {
                    long r0 = m + 16 * i;
                    for (int j = 0; j < 2; ++j) {
                        float * c = (float *) ((char *) C + r0 * c_row_bytes) + 32 * b + 16 * j;
                        bool full = r0 + 16 <= M;
                        if (full) {
                            if (i == 0 && j == 0) _tile_stored(0, c, c_row_bytes);
                            if (i == 0 && j == 1) _tile_stored(1, c, c_row_bytes);
                            if (i == 1 && j == 0) _tile_stored(2, c, c_row_bytes);
                            if (i == 1 && j == 1) _tile_stored(3, c, c_row_bytes);
                        } else if (r0 < M) {
                            if (i == 0 && j == 0) _tile_stored(0, tmp, 64);
                            if (i == 0 && j == 1) _tile_stored(1, tmp, 64);
                            if (i == 1 && j == 0) _tile_stored(2, tmp, 64);
                            if (i == 1 && j == 1) _tile_stored(3, tmp, 64);
                            for (long r = r0; r < M; ++r) {
                                memcpy((char *) C + r * c_row_bytes + (32 * b + 16 * j) * 4, tmp + (r - r0) * 16, 64);
                            }
                        }
                    }
                }
            }
        }
    }
    _tile_release();
}

namespace {
// exact f32 row n of a Q8_0 / Q8_0_R8 matrix
void ref_dequant_row(int type, const void * W, size_t w_row_bytes, long n, long K, float * w) {
    for (long ib = 0; ib < K / kQK; ++ib) {
        float d;
        int8_t tmp[kQK];
        const int8_t * q;
        if (type == IQK_AMX_Q8_0_R8) {
            const BlockQ8_0_R8 * b = (const BlockQ8_0_R8 *) ((const char *) W + (size_t) (n / 8 * 8) * w_row_bytes) + ib;
            int r = n % 8;
            d = _cvtsh_ss(b->d[r]);
            for (int l = 0; l < 4; ++l) for (int i = 0; i < 4; ++i) {
                tmp[4 * l + i]      = b->qs[32 * l + 4 * r + i];
                tmp[16 + 4 * l + i] = b->qs[128 + 32 * l + 4 * r + i];
            }
            q = tmp;
        } else {
            const BlockQ8_0 * b = (const BlockQ8_0 *) ((const char *) W + (size_t) n * w_row_bytes) + ib;
            d = _cvtsh_ss(b->d);
            q = b->qs;
        }
        for (int i = 0; i < kQK; ++i) w[ib * kQK + i] = d * q[i];
    }
}
inline float ref_dot(const float * w, const float * x, long K) {
    __m512 acc = _mm512_setzero_ps();
    for (long k = 0; k < K; k += 16) acc = _mm512_fmadd_ps(_mm512_load_ps(w + k), _mm512_loadu_ps(x + k), acc);
    return _mm512_reduce_add_ps(acc);
}
struct RefRow { int32_t i1, i2; };
}  // namespace

// MoE references (IK_AMX_REF=1): every expert, exact f32. Work split by (expert, row of weights) across threads.
extern "C" void iqk_amx_moe_ref(int type, int n_as, const int64_t * counts, const void * vrows, long rows_stride,
                                long N, long K, const char * w_gate, const char * w_up, size_t nb02, size_t w_row_bytes,
                                int ne11, const char * src1, size_t nb11, size_t nb12,
                                float * dst, size_t nb1, size_t nb2, int ith, int nth) {
    const RefRow * rows = (const RefRow *) vrows;
    float * wg = (float *) aligned_alloc(64, (K * 4 + 63) / 64 * 64);
    float * wu = (float *) aligned_alloc(64, (K * 4 + 63) / 64 * 64);
    long item = 0;
    for (int a = 0; a < n_as; ++a) {
        if (counts[a] == 0) continue;
        for (long n = 0; n < N; ++n, ++item) {
            if (item % nth != ith) continue;
            ref_dequant_row(type, w_gate + (size_t) a * nb02, w_row_bytes, n, K, wg);
            if (w_up) ref_dequant_row(type, w_up + (size_t) a * nb02, w_row_bytes, n, K, wu);
            for (int64_t j = 0; j < counts[a]; ++j) {
                const RefRow r = rows[a * rows_stride + j];
                const float * x = (const float *) (src1 + (r.i1 % ne11) * nb11 + r.i2 * nb12);
                float * y = (float *) ((char *) dst + r.i1 * nb1 + r.i2 * nb2);
                float g = ref_dot(wg, x, K);
                if (w_up) { float u = ref_dot(wu, x, K); y[n] = u * (g / (1.0f + expf(-g))); }
                else y[n] = g;
            }
        }
    }
    free(wg); free(wu);
}

// Reference (quality checks only, IK_AMX_REF=1): weights dequantized to f32 exactly (q * d), f32 activations, fp32 FMA.
extern "C" void iqk_amx_ref_mul_mat(int type, long N, long M, long K, const void * W, size_t w_row_bytes,
                                    const char * X, size_t x_row_bytes, float * C, size_t c_row_bytes, int ith, int nth) {
    const long n0 = N * ith / nth, n1 = N * (ith + 1) / nth;
    float * w = (float *) aligned_alloc(64, (K * 4 + 63) / 64 * 64);
    for (long n = n0; n < n1; ++n) {
        for (long ib = 0; ib < K / kQK; ++ib) {
            float d;
            const int8_t * q;
            int8_t tmp[kQK];
            if (type == IQK_AMX_Q8_0_R8) {
                const BlockQ8_0_R8 * b = (const BlockQ8_0_R8 *) ((const char *) W + (size_t) (n / 8 * 8) * w_row_bytes) + ib;
                int r = n % 8;
                d = _cvtsh_ss(b->d[r]);
                for (int l = 0; l < 4; ++l) for (int i = 0; i < 4; ++i) {
                    tmp[4 * l + i]      = b->qs[32 * l + 4 * r + i];
                    tmp[16 + 4 * l + i] = b->qs[128 + 32 * l + 4 * r + i];
                }
                q = tmp;
            } else {
                const BlockQ8_0 * b = (const BlockQ8_0 *) ((const char *) W + (size_t) n * w_row_bytes) + ib;
                d = _cvtsh_ss(b->d);
                q = b->qs;
            }
            for (int i = 0; i < kQK; ++i) w[ib * kQK + i] = d * q[i];
        }
        for (long m = 0; m < M; ++m) {
            const float * x = (const float *) (X + m * x_row_bytes);
            __m512 acc = _mm512_setzero_ps();
            for (long k = 0; k < K; k += 16) acc = _mm512_fmadd_ps(_mm512_load_ps(w + k), _mm512_loadu_ps(x + k), acc);
            ((float *) ((char *) C + m * c_row_bytes))[n] = _mm512_reduce_add_ps(acc);
        }
    }
    free(w);
}

// ---------------------------------------------------------------------------------------------------------------
// MoE: fused gate/up (silu(gate) * up) for experts with many rows in this ubatch. Rows of every selected expert are
// gathered (bf16) into one contiguous buffer, then work items "expert x 32 output columns" are taken from an atomic
// counter: dequantize 32 gate rows + 32 up rows into B tiles, run the expert's rows through them, epilogue to dst.

namespace {

struct MmidRow { int32_t i1, i2; };  // same layout as ggml's mmid_row_mapping

struct MoeState {
    int src_type = 0;             // ggml type converted to Q8_0_R8 per work item (0: native Q8_0 / Q8_0_R8)
    float limit = 0.0f;           // SwiGLU clamp as in iqk: min(silu(gate), limit) * clamp(up, -limit, limit); 0 = none
    int n_as = 0;
    int min_rows = 0;
    int64_t total = 0;
    int64_t * off = nullptr;      // [n_as] row offset in g_xbuf, -1 if the expert is not on the AMX path
    int * sel = nullptr;          // selected experts
    int n_sel = 0;
    long nblk = 0;
    std::atomic<long> next{0};
    size_t cap = 0;
};
MoeState g_moe;

}  // namespace

extern "C" bool iqk_amx_moe_conv_supported(int t, long N, long K) {
    static int on = -1;
    if (on < 0) { const char * e = getenv("IK_AMX_MOE_CONV"); on = !e || atoi(e) != 0; }
    if (!on || !iqk_amx_enabled()) return false;
    if (N % 32) return false;
    if (t == GGML_TYPE_IQ3_S || t == GGML_TYPE_IQ4_XS || t == GGML_TYPE_Q6_K) return K % 256 == 0;
    if (!amx_ext_on()) return false;
    if (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K) return K % 256 == 0;                              // -> Q8_1_R8
    if (t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q5_0 || t == GGML_TYPE_IQ4_NL) return K % 32 == 0;       // -> Q8_0_R8, exact
    return false;
}

extern "C" void iqk_amx_moe_set_src(int t) { g_moe.src_type = t; }
extern "C" void iqk_amx_moe_set_limit(float limit) { g_moe.limit = limit; }

extern "C" int64_t iqk_amx_moe_prepare(int n_as, const int64_t * counts, int min_rows, long N, long K, int nth) {
    MoeState & s = g_moe;
    if ((size_t) n_as > s.cap) {
        free(s.off); free(s.sel);
        s.off = (int64_t *) malloc(n_as * sizeof(int64_t));
        s.sel = (int *) malloc(n_as * sizeof(int));
        s.cap = n_as;
    }
    s.n_as = n_as; s.min_rows = min_rows; s.n_sel = 0;
    int64_t total = 0;
    for (int a = 0; a < n_as; ++a) {
        // each expert starts at a 32-row boundary, so its rows fill whole tiles (bf16 tile order)
        if (counts[a] >= min_rows) { s.off[a] = total; total += (counts[a] + 31) / 32 * 32; s.sel[s.n_sel++] = a; }
        else s.off[a] = -1;
    }
    s.total = total;
    s.nblk = N / 32;
    s.next.store(nth);
    if (total > 0) iqk_amx_prepare(total + 32, K);
    return total;
}

extern "C" void iqk_amx_moe_gather(const int64_t * counts, const void * vrows, long rows_stride, int ne11,
                                   const char * src1, size_t nb11, size_t nb12, long K, int ith, int nth) {
    const MoeState & s = g_moe;
    const MmidRow * rows = (const MmidRow *) vrows;
    for (int i = 0; i < s.n_sel; ++i) {
        int a = s.sel[i];
        for (int64_t j = 0; j < counts[a]; ++j) {
            int64_t g = s.off[a] + j;
            if (g % nth != ith) continue;
            const MmidRow r = rows[a * rows_stride + j];
            const float * x = (const float *) (src1 + (r.i1 % ne11) * nb11 + r.i2 * nb12);
            convert_row(x, K, g_xbuf, g);
        }
    }
}

namespace {

// C (32 rows x 32 cols, row stride 32 floats) = A rows [a0, a0+32) x packed B (2 tiles per k block)
// a0: the first of the 32 rows' tiles in tile order (row block of 16 x k block of 32 = 512 bf16 each)
inline void tiles_32x32(const uint16_t * a0, long kblk, const uint16_t * bp, size_t bstride, float * out) {
    const uint16_t * a1 = a0 + kblk * 512;
    _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
    for (long ib = 0; ib < kblk; ++ib) {
        _tile_loadd(4, a0 + ib * 512, 64);
        _tile_loadd(5, a1 + ib * 512, 64);
        _tile_loadd(6, bp + ib * bstride, 64);
        _tile_loadd(7, bp + ib * bstride + 512, 64);
        _tile_dpbf16ps(0, 4, 6);
        _tile_dpbf16ps(1, 4, 7);
        _tile_dpbf16ps(2, 5, 6);
        _tile_dpbf16ps(3, 5, 7);
    }
    _tile_stored(0, out, 128);
    _tile_stored(1, out + 16, 128);
    _tile_stored(2, out + 16 * 32, 128);
    _tile_stored(3, out + 16 * 32 + 16, 128);
}

}  // namespace

// MoE plain matmul (down projection): rows of the selected experts (gathered by iqk_amx_moe_gather) times expert
// weights; work items "expert x 32 output columns"; writes dst rows of the mapping.
extern "C" void iqk_amx_moe_mul_mat(int type, const int64_t * counts, const void * vrows, long rows_stride,
                                    long N, long K, const char * w, size_t nb02, size_t w_row_bytes,
                                    float * dst, size_t nb1, size_t nb2, int ith, int nth) {
    (void) N; (void) nth;
    MoeState & s = g_moe;
    const MmidRow * rows = (const MmidRow *) vrows;
    const long kblk = K / 32;
    const long n_items = (long) s.n_sel * s.nblk;
    if (n_items == 0) return;
    const __m512i perm = interleave_perm();
    uint16_t * wp = thread_wbuf((size_t) kblk * 2 * 512);
    alignas(64) float tc[32 * 32];
    tile_config_load();
    for (long it = ith; it < n_items; it = s.next.fetch_add(1)) {
        const int a = s.sel[it / s.nblk];
        const long b = it % s.nblk;
        const char * wa = w + (size_t) a * nb02;
        size_t rb = w_row_bytes;
        long nb0 = 32 * b;
        if (s.src_type && !moe_direct(s.src_type)) { wa = moe_conv_rows(s.src_type, wa, w_row_bytes, 32 * b, K, 0, rb); nb0 = 0; }
        if (moe_direct(s.src_type)) {
            for (long isb = 0; isb < kblk / 8; ++isb)
                for (int t = 0; t < 2; ++t) pack_sb_q4k(wa, rb, (int) (nb0 + 16 * t), (int) isb, wp + (isb * 16 + t) * 512, 2 * 512, perm);
        } else if (!s.src_type && type == IQK_AMX_Q8_0) {
            for (int t = 0; t < 2; ++t) pack_rows16(type, wa, rb, (int) (nb0 + 16 * t), K, wp + t * 512, 2 * 512, perm);
        } else {
            for (long ib = 0; ib < kblk; ++ib) {
                for (int t = 0; t < 2; ++t) {
                    int n0 = (int) (nb0 + 16 * t);
                    pack_moe(type, s.src_type, wa, rb, n0, (int) ib, wp + (ib * 2 + t) * 512, perm);
                }
            }
        }
        const int64_t cnt = counts[a];
        for (int64_t m = 0; m < cnt; m += 32) {
            const uint16_t * a0 = g_xbuf + ((s.off[a] + m) / 16) * kblk * 512;
            tiles_32x32(a0, kblk, wp, 2 * 512, tc);
            const int64_t nr = cnt - m < 32 ? cnt - m : 32;
            for (int64_t r = 0; r < nr; ++r) {
                const MmidRow mr = rows[a * rows_stride + m + r];
                float * y = (float *) ((char *) dst + mr.i1 * nb1 + mr.i2 * nb2) + 32 * b;
                _mm512_storeu_ps(y, _mm512_load_ps(tc + 32 * r));
                _mm512_storeu_ps(y + 16, _mm512_load_ps(tc + 32 * r + 16));
            }
        }
    }
    _tile_release();
}

extern "C" void iqk_amx_moe_up_gate(int type, const int64_t * counts, const void * vrows, long rows_stride,
                                    long N, long K, const char * w_gate, const char * w_up, size_t nb02, size_t w_row_bytes,
                                    float * dst, size_t nb1, size_t nb2, int ith, int nth) {
    (void) N; (void) nth;
    MoeState & s = g_moe;
    const MmidRow * rows = (const MmidRow *) vrows;
    const long kblk = K / 32;
    const long n_items = (long) s.n_sel * s.nblk;
    if (n_items == 0) return;
    const __m512i perm = interleave_perm();
    // per k block: gate tile 0, gate tile 1, up tile 0, up tile 1 (512 uint16 each)
    uint16_t * wp = thread_wbuf((size_t) kblk * 4 * 512);
    alignas(64) float tg[32 * 32], tu[32 * 32];
    const bool vsilu = amx_ext_on();
    tile_config_load();
    for (long it = ith; it < n_items; it = s.next.fetch_add(1)) {
        const int a = s.sel[it / s.nblk];
        const long b = it % s.nblk;
        const char * wg = w_gate + (size_t) a * nb02;
        const char * wu = w_up + (size_t) a * nb02;
        size_t rb = w_row_bytes;
        long nb0 = 32 * b;
        if (s.src_type && !moe_direct(s.src_type)) {
            wg = moe_conv_rows(s.src_type, wg, w_row_bytes, 32 * b, K, 0, rb);
            wu = moe_conv_rows(s.src_type, wu, w_row_bytes, 32 * b, K, 1, rb);
            nb0 = 0;
        }
        if (moe_direct(s.src_type)) {
            for (long isb = 0; isb < kblk / 8; ++isb) {
                for (int t = 0; t < 2; ++t) {
                    pack_sb_q4k(wg, rb, (int) (nb0 + 16 * t), (int) isb, wp + (isb * 32 + t) * 512, 4 * 512, perm);
                    pack_sb_q4k(wu, rb, (int) (nb0 + 16 * t), (int) isb, wp + (isb * 32 + 2 + t) * 512, 4 * 512, perm);
                }
            }
        } else if (!s.src_type && type == IQK_AMX_Q8_0) {
            for (int t = 0; t < 2; ++t) {
                pack_rows16(type, wg, rb, (int) (nb0 + 16 * t), K, wp + t * 512, 4 * 512, perm);
                pack_rows16(type, wu, rb, (int) (nb0 + 16 * t), K, wp + (2 + t) * 512, 4 * 512, perm);
            }
        } else {
            for (long ib = 0; ib < kblk; ++ib) {
                for (int t = 0; t < 2; ++t) {
                    int n0 = (int) (nb0 + 16 * t);
                    pack_moe(type, s.src_type, wg, rb, n0, (int) ib, wp + (ib * 4 + t) * 512, perm);
                    pack_moe(type, s.src_type, wu, rb, n0, (int) ib, wp + (ib * 4 + 2 + t) * 512, perm);
                }
            }
        }
        const int64_t cnt = counts[a];
        for (int64_t m = 0; m < cnt; m += 32) {
            const uint16_t * a0 = g_xbuf + ((s.off[a] + m) / 16) * kblk * 512;
            tiles_32x32(a0, kblk, wp, 4 * 512, tg);
            tiles_32x32(a0, kblk, wp + 2 * 512, 4 * 512, tu);
            const int64_t nr = cnt - m < 32 ? cnt - m : 32;
            for (int64_t r = 0; r < nr; ++r) {
                const MmidRow mr = rows[a * rows_stride + m + r];
                float * y = (float *) ((char *) dst + mr.i1 * nb1 + mr.i2 * nb2) + 32 * b;
                for (int j = 0; j < 32; j += 16) {
                    __m512 g = _mm512_load_ps(tg + 32 * r + j);
                    __m512 u = _mm512_load_ps(tu + 32 * r + j);
                    // silu(g) = g / (1 + exp(-g)); vector exp, expf per element with IK_AMX_EXT=0
                    __m512 a;
                    if (vsilu) {
                        a = _mm512_div_ps(g, _mm512_add_ps(_mm512_set1_ps(1.0f), fa_exp(_mm512_sub_ps(_mm512_setzero_ps(), g))));
                    } else {
                        alignas(64) float gg[16];
                        _mm512_store_ps(gg, g);
                        for (int q = 0; q < 16; ++q) gg[q] = gg[q] / (1.0f + expf(-gg[q]));
                        a = _mm512_load_ps(gg);
                    }
                    if (s.limit > 1e-6f) {
                        const __m512 lim = _mm512_set1_ps(s.limit);
                        a = _mm512_min_ps(a, lim);
                        u = _mm512_max_ps(_mm512_sub_ps(_mm512_setzero_ps(), lim), _mm512_min_ps(u, lim));
                    }
                    _mm512_storeu_ps(y + j, _mm512_mul_ps(a, u));
                }
            }
        }
    }
    _tile_release();
}

// ---------------------------------------------------------------------------------------------------------------
// Vector helpers shared by the kernels above and below.

namespace {

inline __m512 fa_exp(__m512 x) {  // v_expf from iqk_utils.h (Arm optimized routine), -inf -> 0
    const __m512 r = _mm512_set1_ps(0x1.8p23f);
    const __m512 z = _mm512_fmadd_ps(x, _mm512_set1_ps(0x1.715476p+0f), r);
    const __m512 n = _mm512_sub_ps(z, r);
    const __m512 b = _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.7f7d1cp-20f), _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.62e4p-1f), x));
    const __mmask16 d = _mm512_cmp_ps_mask(_mm512_abs_ps(n), _mm512_set1_ps(192), _CMP_GT_OQ);
    const __m512 u = _mm512_mul_ps(b, b);
    const __m512 j = _mm512_fmadd_ps(
        _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_set1_ps(0x1.0e4020p-7f), b, _mm512_set1_ps(0x1.573e2ep-5f)), u,
                        _mm512_fmadd_ps(_mm512_set1_ps(0x1.555e66p-3f), b, _mm512_set1_ps(0x1.fffdb6p-2f))),
        u, _mm512_fmadd_ps(_mm512_set1_ps(0x1.ffffecp-1f), b, _mm512_set1_ps(1.0F)));
    const __m512 res = _mm512_scalef_ps(j, n);
    if (_mm512_kortestz(d, d)) return res;
    const __m512 alt = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(n, _mm512_setzero_ps(), _CMP_LE_OQ),
                                            _mm512_set1_ps(INFINITY), _mm512_setzero_ps());
    return _mm512_mask_blend_ps(d, res, alt);
}

// 16 x 16 transpose of 32-bit elements: r[i] lane j -> r[j] lane i
inline void transpose16(__m512i * r) {
    __m512i t[16];
    for (int i = 0; i < 8; ++i) {
        t[2 * i]     = _mm512_unpacklo_epi32(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = _mm512_unpackhi_epi32(r[2 * i], r[2 * i + 1]);
    }
    for (int i = 0; i < 4; ++i) {
        r[4 * i + 0] = _mm512_unpacklo_epi64(t[4 * i + 0], t[4 * i + 2]);
        r[4 * i + 1] = _mm512_unpackhi_epi64(t[4 * i + 0], t[4 * i + 2]);
        r[4 * i + 2] = _mm512_unpacklo_epi64(t[4 * i + 1], t[4 * i + 3]);
        r[4 * i + 3] = _mm512_unpackhi_epi64(t[4 * i + 1], t[4 * i + 3]);
    }
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 4; ++j) {
            t[8 * i + j]     = _mm512_shuffle_i32x4(r[8 * i + j], r[8 * i + 4 + j], 0x88);
            t[8 * i + 4 + j] = _mm512_shuffle_i32x4(r[8 * i + j], r[8 * i + 4 + j], 0xdd);
        }
    }
    for (int j = 0; j < 8; ++j) {
        r[j]     = _mm512_shuffle_i32x4(t[j], t[8 + j], 0x88);
        r[8 + j] = _mm512_shuffle_i32x4(t[j], t[8 + j], 0xdd);
    }
}

}  // namespace

#else  // no AMX at compile time

extern "C" bool iqk_amx_enabled(void) { return false; }
extern "C" bool iqk_amx_supports(int, long, long) { return false; }
extern "C" bool iqk_amx_deq_supported(int) { return false; }
extern "C" void iqk_amx_prepare(long, long) {}
extern "C" void iqk_amx_convert(long, long, const char *, size_t, int, int) {}
extern "C" void iqk_amx_mul_mat(int, long, long, long, const void *, size_t, float *, size_t, int, int) {}
extern "C" void iqk_amx_ref_mul_mat(int, long, long, long, const void *, size_t, const char *, size_t, float *, size_t, int, int) {}
extern "C" int64_t iqk_amx_moe_prepare(int, const int64_t *, int, long, long, int) { return 0; }
extern "C" void iqk_amx_moe_gather(const int64_t *, const void *, long, int, const char *, size_t, size_t, long, int, int) {}
extern "C" void iqk_amx_moe_up_gate(int, const int64_t *, const void *, long, long, long, const char *, const char *, size_t, size_t, float *, size_t, size_t, int, int) {}
extern "C" void iqk_amx_moe_mul_mat(int, const int64_t *, const void *, long, long, long, const char *, size_t, size_t, float *, size_t, size_t, int, int) {}
extern "C" bool iqk_amx_moe_conv_supported(int, long, long) { return false; }
extern "C" void iqk_amx_moe_set_src(int) {}
extern "C" void iqk_amx_moe_set_limit(float) {}
extern "C" void iqk_amx_moe_ref(int, int, const int64_t *, const void *, long, long, long, const char *, const char *, size_t, size_t, int, const char *, size_t, size_t, float *, size_t, size_t, int, int) {}

#endif
