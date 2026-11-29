#pragma once

#include "iqk_common.h"

#ifdef IQK_IMPLEMENT

#include <array>
#include <utility>

bool iqk_set_kernels_legacy_quants(int ne00, int typeA, int typeB, std::array<mul_mat_t, IQK_MAX_NY>& kernels, mul_mat_t& func16);

void iqk_gemm_legacy_fa(int D, int nq, int type_k, const char * k, size_t stride_k, DataInfo& info, int k_step);

bool iqk_convert_legacy_quants_q8_r8(int type, int n, const void * vx, size_t bx, void * vy, int nrc_x);

// Q4_0 / Q5_0 / IQ4_NL -> Q8_0_R8 on every x86 build (the AMX MoE path needs the 8-row layout)
bool iqk_convert_legacy_quants_q8_0_r8(int type, int n, const void * vx, size_t bx, void * vy, int nrc_x);

#endif
