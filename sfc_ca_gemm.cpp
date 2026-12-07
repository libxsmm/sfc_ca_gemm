/******************************************************************************
* Copyright (c) Intel Corporation - All rights reserved.                      *
* This file is part of the LIBXSMM library.                                   *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/libxsmm/libxsmm/                    *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
/* Evangelos Georganas (Intel Corp.)
******************************************************************************/

#include "sfc_ca_gemm.hpp"
#include "sfc_ca_gemm_groups.hpp"
#include <algorithm>
#include <vector>

extern "C" {
  #include "knn_model.h"
  #include "roofline_predictor.h"
}

#define REDUCTION_N_UNROLL 8

#define PRINT_THREAD_WORK_ASSIGNMENT

// Define struct to store work per thread
typedef struct
{
  long thread_id;
  long m_block;
  long n_block;
  long k_layer;
} thread_work_t;

// Per-thread timestamps of the GEMM loop, recorded only by the SFC_CA_GEMM_LAYER_TIMES pass.
static double *g_thread_start = NULL, *g_thread_done = NULL;

template<typename DType, int skip_c_reduction = 0>
void run_gemm(gemm_config_t *config, DType *A, DType *B, typename output_type<DType>::type *C) {
  // Unpack configuration struct
  using CType = typename output_type<DType>::type;
  long M = config->M, N = config->N, K = config->K, Mb = config->Mb, Nb = config->Nb, Kb = config->Kb, bm = config->bm, bn = config->bn, bk = config->bk, K_layers = config->K_layers, brcount = config->brcount;
  long unblocked_bc = config->unblocked_bc;
  CType **scratch_C = (CType**)config->gemm_scratch;
  unsigned char *sfc_index_map = config->sfc_index_map;
  unsigned int index_tsize = config->index_tsize;
  libxsmm_gemmfunction brgemm_kernel = config->brgemm_kernel;
  libxsmm_meltwfunction_unary zero_kernel = config->zero_kernel;
  libxsmm_tilecfgfunction tileconfig_kernel = config->tileconfig_kernel;
  libxsmm_tilecfgfunction tilerelease_kernel = config->tilerelease_kernel;
  libxsmm_meltwfunction_binary l_add_kernel = config->l_add_kernel;
  libxsmm_meltwfunction_unary l_reduce_kernel = config->l_reduce_kernel;
  long Kb_per_layer = (Kb + K_layers - 1) / K_layers;
  long Kb_last_layer = Kb - (K_layers - 1) * Kb_per_layer;
  long K_rounds_per_layer = (Kb_per_layer + brcount - 1) / brcount;

  // Upfront packing of B from flat to blocked (unblocked_bc == 2)
  if (unblocked_bc == 2) {
    DType *scratch_B_buf = (DType *)config->scratch_B;
    libxsmm_meltwfunction_unary b_xform_kernel = config->b_xform_kernel;
    #pragma omp parallel for collapse(2)
    for (int i_n = 0; i_n < Nb; i_n++) {
      for (int i_k = 0; i_k < Kb; i_k++) {
        libxsmm_meltw_unary_param xform_param;
        xform_param.in.primary = (void *)((DType *)B + i_n * K * bn + i_k * bk);
        xform_param.out.primary = (void *)((DType *)scratch_B_buf + i_n * K * bn + i_k * bk * bn);
        b_xform_kernel(&xform_param);
      }
    }
  }
  
#pragma omp parallel
  {
    long brcount_use = brcount;
    if (g_thread_start) g_thread_start[omp_get_thread_num()] = getTime();
    if (tileconfig_kernel != NULL) tileconfig_kernel(NULL);
    auto task = [&](int i_k, int i_sfc) {
        long brcount_use = brcount;
        libxsmm_gemm_param gemm_param;
        int i_m, i_n, i_k_layer = 0;
        sfc_ca_gemm_extract_indices_from_sfc(&i_m, &i_n, sfc_index_map, i_sfc % (Mb * Nb), index_tsize);
        i_k_layer = i_sfc / (Mb * Nb);
        if (i_k_layer == K_layers - 1) {
          if (i_k + brcount > Kb_last_layer) {
            brcount_use = Kb_last_layer - i_k;
          }
        } else {
          if (i_k + brcount > Kb_per_layer) {
            brcount_use = Kb_per_layer - i_k;
          }
        }
        gemm_param.op.tertiary = (void *)&brcount_use;
        // Round-major layout: [Kb/brcount][Mb or Nb][brcount][bk][bm or bn]
        const long rm_round = (i_k_layer * Kb_per_layer + i_k) / brcount;
        gemm_param.a.primary = config->round_major ? (void *)((DType *)A + rm_round * M * brcount * bk + i_m * brcount * bk * bm)
                                                   : (void *)((DType *)A + i_m * K * bm + i_k * bk * bm + i_k_layer * Kb_per_layer * bk * bm);
        if (unblocked_bc == 2) {
          gemm_param.b.primary = (void *)((DType *)config->scratch_B + i_n * K * bn + i_k * bk * bn + i_k_layer * Kb_per_layer * bk * bn);
        } else if (unblocked_bc == 1) {
          gemm_param.b.primary = (void *)((DType *)B + i_n * K * bn + i_k * bk + i_k_layer * Kb_per_layer * bk);
        } else if (config->round_major) {
          gemm_param.b.primary = (void *)((DType *)B + rm_round * N * brcount * bk + i_n * brcount * bk * bn);
        } else {
          gemm_param.b.primary = (void *)((DType *)B + i_n * K * bn + i_k * bk * bn + i_k_layer * Kb_per_layer * bk * bn);
        }
        if (unblocked_bc > 0) {
          gemm_param.c.primary = (i_k_layer > 0) ? (void *)((CType *)scratch_C[i_k_layer - 1] + i_n * M * bn + i_m * bm)
                                                 : (void *)((CType *)C + i_n * M * bn + i_m * bm);
        } else {
          const long c_off = c_tile_offset(config, i_sfc % (Mb * Nb), i_m, i_n);
          gemm_param.c.primary = (i_k_layer > 0) ? (void *)((CType *)scratch_C[i_k_layer - 1] + c_off)
                                                 : (void *)((CType *)C + c_off);
        }
        if ((i_k == 0) && (K_rounds_per_layer != 1) && !config->force_beta0){
          libxsmm_meltw_unary_param zero_param;
          zero_param.out.primary = (void*)gemm_param.c.primary;
          zero_kernel( &zero_param );
        }
        if (config->pf_c_dist > 0 && i_sfc + config->pf_c_dist < Mb * Nb * K_layers) {
          const int p_sfc = i_sfc + (int)config->pf_c_dist, p_layer = p_sfc / (Mb * Nb);
          int p_m, p_n;
          sfc_ca_gemm_extract_indices_from_sfc(&p_m, &p_n, sfc_index_map, p_sfc % (Mb * Nb), index_tsize);
          const CType *p_base = (p_layer > 0) ? scratch_C[p_layer - 1] : C;
          const bool pf_w = config->pf_c_write;
          auto pf = [pf_w](const char *a) { if (pf_w) _mm_prefetch(a, _MM_HINT_ET0); else _mm_prefetch(a, _MM_HINT_T1); };
          if (unblocked_bc > 0) {
            const char *p = (const char *)(p_base + p_n * M * bn + p_m * bm);
            for (long j = 0; j < bn; j++)
              for (long b = 0; b < bm * (long)sizeof(CType); b += 64) pf(p + j * M * sizeof(CType) + b);
          } else {
            const char *p = (const char *)(p_base + c_tile_offset(config, p_sfc % (Mb * Nb), p_m, p_n));
            for (long b = 0; b < bm * bn * (long)sizeof(CType); b += 64) pf(p + b);
          }
        }
        if (brcount_use > 0) {
          brgemm_kernel( &gemm_param );
        }
        // Fused I8 -> F32 dequant when K_layers == 1: apply at the final kbf round,
        // when the I32 accumulator for this block is complete.
        if (config->dequant_f32 && K_layers == 1 && (i_k + brcount >= Kb_per_layer)) {
          libxsmm_meqn_param eqn_param;
          libxsmm_matrix_arg arg_array[3];
          arg_array[0].primary = (void*)((float*)config->a_scales + i_m * bm);
          arg_array[1].primary = (void*)((float*)config->b_scales + i_n * bn);
          arg_array[2].primary = gemm_param.c.primary;
          eqn_param.inputs = arg_array;
          eqn_param.output.primary = gemm_param.c.primary;
          config->dequant_kernel(&eqn_param);
        }
    };
    if (config->c_group > 0) {
      sfc_ca_gemm_run_groups(config, Kb_per_layer, task);
    } else {
      for (int i_k = 0; i_k < Kb_per_layer; i_k += brcount) {
#pragma omp for nowait
        for (int i_sfc = 0; i_sfc < Mb * Nb * K_layers; i_sfc++) task(i_k, i_sfc);
        if (config->round_barrier) {
#pragma omp barrier
        }
      }
    }
    if (g_thread_done) g_thread_done[omp_get_thread_num()] = getTime();
    if (tilerelease_kernel != NULL) tilerelease_kernel(NULL);
  }
  if constexpr (skip_c_reduction == 0) {
    if (K_layers > 1) {
      #pragma omp parallel for
      for (int i_red = 0; i_red < Mb*Nb; i_red++) {
        int i_m, i_n;
        sfc_ca_gemm_extract_indices_from_sfc(&i_m, &i_n, sfc_index_map, i_red, index_tsize);
        if (K_layers == 2) {
          libxsmm_meltw_binary_param add_param;
          if (unblocked_bc > 0) {
            add_param.in0.primary  = (void*)((CType*)scratch_C[0] + i_n * M * bn + i_m * bm );
            add_param.in1.primary  = (void*)((CType*)C + i_n * M * bn + i_m * bm );
            add_param.out.primary = (void*)((CType*)C + i_n * M * bn + i_m * bm );
          } else {
            const long c_off = c_tile_offset(config, i_red, i_m, i_n);
            add_param.in0.primary  = (void*)((CType*)scratch_C[0] + c_off );
            add_param.in1.primary  = (void*)((CType*)C + c_off );
            add_param.out.primary = (void*)((CType*)C + c_off );
          }
          l_add_kernel(&add_param);
        } else {
          libxsmm_meltw_binary_param add_param;
          libxsmm_meltw_unary_param reduce_param;
          if (unblocked_bc > 0) {
            // Check for AVX-512 BF16 specialized path (bm=32, bn=32, BF16 output)
            if constexpr (sizeof(CType) == 2) {
              if (bm == 32 && bn == 32) {
                // AVX-512 vectorized reduction for 32x32 BF16 blocks
                // Unrolls by REDUCTION_N_UNROLL rows in N → 2*REDUCTION_N_UNROLL ZMM FP32 accumulators
                long base_off = i_n * M * bn + i_m * bm;
                int n_copies = K_layers - 1;
                for (long l_batch = 0; l_batch < 32; l_batch += REDUCTION_N_UNROLL) {
                  __m512 acc[2*REDUCTION_N_UNROLL];
                  // Load first scratch copy (512-bit load per row), convert BF16→FP32
                  for (int r = 0; r < REDUCTION_N_UNROLL; r++) {
                    CType *src = (CType*)scratch_C[0] + base_off + (l_batch + r) * M;
                    __m512i row = _mm512_loadu_si512((__m512i*)(src));
                    acc[2*r]   = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(row)), 16));
                    acc[2*r+1] = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(row, 1)), 16));
                  }
                  // Accumulate remaining scratch copies
                  for (int k = 1; k < n_copies; k++) {
                    for (int r = 0; r < REDUCTION_N_UNROLL; r++) {
                      CType *src = (CType*)scratch_C[k] + base_off + (l_batch + r) * M;
                      __m512i row = _mm512_loadu_si512((__m512i*)(src));
                      acc[2*r]   = _mm512_add_ps(acc[2*r],   _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(row)), 16)));
                      acc[2*r+1] = _mm512_add_ps(acc[2*r+1], _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(row, 1)), 16)));
                    }
                  }
                  // Add to C and convert FP32→BF16 (round-to-nearest-even)
                  for (int r = 0; r < REDUCTION_N_UNROLL; r++) {
                    CType *c_ptr = (CType*)C + base_off + (l_batch + r) * M;
                    __m512i c_row = _mm512_loadu_si512((__m512i*)(c_ptr));
                    acc[2*r]   = _mm512_add_ps(acc[2*r],   _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(c_row)), 16)));
                    acc[2*r+1] = _mm512_add_ps(acc[2*r+1], _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(c_row, 1)), 16)));
                    // RNE FP32→BF16 conversion (VCVTNE2PS2BF16) and 512-bit store
                    __m512bh out_row = _mm512_cvtne2ps_pbh(acc[2*r+1], acc[2*r]);
                    _mm512_storeu_si512((__m512i*)(c_ptr), (__m512i)out_row);
                  }
                }
              } else {
                CType reduce_scratch[bm];
                for (long l_in = 0; l_in < bn; l_in++) {
                  reduce_param.in.primary = (void*)((CType*)scratch_C[0] + i_n * M * bn + i_m * bm + l_in * M);
                  reduce_param.out.primary = (void*)reduce_scratch;
                  add_param.in0.primary = (void*)reduce_scratch;
                  add_param.in1.primary = (void*)((CType*)C + i_n * M * bn + i_m * bm + l_in * M);
                  add_param.out.primary = (void*)((CType*)C + i_n * M * bn + i_m * bm + l_in * M);
                  l_reduce_kernel(&reduce_param);
                  l_add_kernel(&add_param);
                }
              }
            } else {
              CType reduce_scratch[bm];
              for (long l_in = 0; l_in < bn; l_in++) {
                reduce_param.in.primary = (void*)((CType*)scratch_C[0] + i_n * M * bn + i_m * bm + l_in * M);
                reduce_param.out.primary = (void*)reduce_scratch;
                add_param.in0.primary = (void*)reduce_scratch;
                add_param.in1.primary = (void*)((CType*)C + i_n * M * bn + i_m * bm + l_in * M);
                add_param.out.primary = (void*)((CType*)C + i_n * M * bn + i_m * bm + l_in * M);
                l_reduce_kernel(&reduce_param);
                l_add_kernel(&add_param);
              }
            }
          } else if (std::is_same<CType, libxsmm_bfloat16>::value && (bm * bn) % 16 == 0) {
            // Explicit loop: the JIT reduce kernel strides copies by M*N elements and crashes for large C.
            const long off = c_tile_offset(config, i_red, i_m, i_n);
            uint16_t *c_ptr = (uint16_t *)((CType *)C + off);
            for (long e = 0; e < bm * bn; e += 16) {
              __m512 acc = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((__m256i *)(c_ptr + e))), 16));
              for (long k = 0; k < K_layers - 1; k++) {
                const uint16_t *s = (const uint16_t *)((CType *)scratch_C[k] + off) + e;
                acc = _mm512_add_ps(acc, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)s)), 16)));
              }
              _mm256_storeu_si256((__m256i *)(c_ptr + e), (__m256i)_mm512_cvtneps_pbh(acc));
            }
          } else {
            CType reduce_scratch[bm*bn];
            const long c_off = c_tile_offset(config, i_red, i_m, i_n);
            reduce_param.in.primary = (void*)((CType*)scratch_C[0] + c_off );
            reduce_param.out.primary  = (void*)reduce_scratch;
            add_param.in0.primary  = (void*)reduce_scratch;
            add_param.in1.primary  = (void*)((CType*)C + c_off );
            add_param.out.primary = (void*)((CType*)C + c_off );
            l_reduce_kernel(&reduce_param);
            l_add_kernel(&add_param);
          }
        }
        // Fused I8 -> F32 dequant when K_layers > 1: apply right after the reduction
        // has produced the complete I32 result for this block.
        if (config->dequant_f32) {
          void *c_block_ptr = (unblocked_bc > 0)
              ? (void*)((CType*)C + i_n * M * bn + i_m * bm)
              : (void*)((CType*)C + c_tile_offset(config, i_red, i_m, i_n));
          libxsmm_meqn_param eqn_param;
          libxsmm_matrix_arg arg_array[3];
          arg_array[0].primary = (void*)((float*)config->a_scales + i_m * bm);
          arg_array[1].primary = (void*)((float*)config->b_scales + i_n * bn);
          arg_array[2].primary = c_block_ptr;
          eqn_param.inputs = arg_array;
          eqn_param.output.primary = c_block_ptr;
          config->dequant_kernel(&eqn_param);
        }
      }
    }
  }
  return;
}

// Lock-based variant (K_layers > 1, blocked B/C): each BRGEMM computes its partial result into a
// per-thread scratch tile, then adds it into the single C under the tile's lock. The first
// contribution to a tile overwrites it, so C needs no zeroing and no K_layers copies exist.
template<typename DType, int skip_c_reduction = 0>
void run_gemm_locked(gemm_config_t *config, DType *A, DType *B, typename output_type<DType>::type *C) {
  using CType = typename output_type<DType>::type;
  const long M = config->M, K = config->K, Mb = config->Mb, Nb = config->Nb, Kb = config->Kb;
  const long bm = config->bm, bn = config->bn, bk = config->bk, K_layers = config->K_layers, brcount = config->brcount;
  const long Kb_per_layer = (Kb + K_layers - 1) / K_layers;
  const long Kb_last_layer = Kb - (K_layers - 1) * Kb_per_layer;
  const int contributions = (int)config->c_contributions;
  unsigned char *sfc_index_map = config->sfc_index_map;
  const unsigned int index_tsize = config->index_tsize;
  libxsmm_gemmfunction brgemm_kernel = config->brgemm_partial_kernel;
  libxsmm_meltwfunction_unary copy_kernel = config->c_copy_kernel;
  libxsmm_meltwfunction_binary acc_kernel = config->c_acc_kernel;
  libxsmm_tilecfgfunction tileconfig_kernel = config->tileconfig_kernel;
  libxsmm_tilecfgfunction tilerelease_kernel = config->tilerelease_kernel;
  c_tile_sync_t *sync = config->c_tile_sync;

#pragma omp parallel
  {
    void *c_part = (char *)config->c_partial_scratch + (size_t)omp_get_thread_num() * bm * bn * config->c_comp_size;
    if (g_thread_start) g_thread_start[omp_get_thread_num()] = getTime();
    // Same contiguous partition as schedule(static) in libiomp.
    const long total = Mb * Nb * K_layers, nthr = omp_get_num_threads();
    const long chunk = (total + nthr - 1) / nthr;
    const long lo = std::min(total, omp_get_thread_num() * chunk), n = std::min(total, lo + chunk) - lo;
    // Threads of different K-layers own the same C tiles; rotating each layer's start by n/K_layers
    // keeps them on different tiles at any moment, without changing which tiles a thread computes.
    const long rot = (config->lock_stagger && n > 0) ? ((lo / (Mb * Nb)) * n) / K_layers : 0;
    if (tileconfig_kernel != NULL) tileconfig_kernel(NULL);
    for (long i_k = 0; i_k < Kb_per_layer; i_k += brcount) {
      for (long q = 0; q < n; q++) {
        const long i_sfc = lo + (q + rot) % n;
        int i_m, i_n;
        sfc_ca_gemm_extract_indices_from_sfc(&i_m, &i_n, sfc_index_map, i_sfc % (Mb * Nb), index_tsize);
        const long i_k_layer = i_sfc / (Mb * Nb);
        const long kb_layer = (i_k_layer == K_layers - 1) ? Kb_last_layer : Kb_per_layer;
        long brcount_use = std::min(brcount, kb_layer - i_k);
        if (brcount_use <= 0) continue;
        libxsmm_gemm_param gemm_param;
        gemm_param.op.tertiary = (void *)&brcount_use;
        if (config->round_major) {
          const long rm_round = (i_k_layer * Kb_per_layer + i_k) / brcount;
          gemm_param.a.primary = (void *)(A + rm_round * M * brcount * bk + i_m * brcount * bk * bm);
          gemm_param.b.primary = (void *)(B + rm_round * config->N * brcount * bk + i_n * brcount * bk * bn);
        } else {
          gemm_param.a.primary = (void *)(A + i_m * K * bm + (i_k_layer * Kb_per_layer + i_k) * bk * bm);
          gemm_param.b.primary = (void *)(B + i_n * K * bn + (i_k_layer * Kb_per_layer + i_k) * bk * bn);
        }
        gemm_param.c.primary = c_part;
        brgemm_kernel(&gemm_param);
        if constexpr (skip_c_reduction == 0) {
          CType *c_tile = C + c_tile_offset(config, i_sfc % (Mb * Nb), i_m, i_n);
          c_tile_sync_t *s = &sync[i_n * Mb + i_m];
          c_tile_lock(s);
          if (s->count == 0) {
            libxsmm_meltw_unary_param copy_param;
            copy_param.in.primary = c_part;
            copy_param.out.primary = (void *)c_tile;
            copy_kernel(&copy_param);
          } else {
            libxsmm_meltw_binary_param acc_param;
            acc_param.in0.primary = c_part;
            acc_param.in1.primary = (void *)c_tile;
            acc_param.out.primary = (void *)c_tile;
            acc_kernel(&acc_param);
          }
          s->count = (s->count + 1 == contributions) ? 0 : s->count + 1;
          c_tile_unlock(s);
        }
      }
    }
    if (g_thread_done) g_thread_done[omp_get_thread_num()] = getTime();
    if (tilerelease_kernel != NULL) tilerelease_kernel(NULL);
  }
}

template<typename DType, int skip_c_reduction = 0>
inline void run_gemm_layer(gemm_config_t *config, DType *A, DType *B, typename output_type<DType>::type *C) {
  if (config->locked_reduction) run_gemm_locked<DType, skip_c_reduction>(config, A, B, C);
  else run_gemm<DType, skip_c_reduction>(config, A, B, C);
}

template<typename DType>
void run_gemm_n_layers(long n_layers, gemm_config_t *config, DType **A, DType **B, typename output_type<DType>::type **C) {
  for (int i = 0; i < n_layers; i++) {
    run_gemm_layer<DType>(config, A[i], B[i], C[i]);
  }
  return;
}

template <typename DType>
void run_gemm_n_layers_no_reduction(long n_layers, gemm_config_t *config, DType **A, DType **B, typename output_type<DType>::type **C)
{
  for (int i = 0; i < n_layers; i++)
  {
    run_gemm_layer<DType, 1>(config, A[i], B[i], C[i]);
  }
  return;
}

template<typename DType>
int gemm_benchmark(int argc, char** argv, bool dequant_f32 = false) {
  using CType = typename output_type<DType>::type;
  // Setup default GEMM sizes
  long M = 1024*4, N = 1024*4, K = 1024*4;
  long bm = 32, bn = 32, bk = 32;
  long kbf = 1;
  long K_layers = 1;
  long n_layers = 1;
  long n_iters = 1;
  long i;
  long check_correctness = 0;
  long m_step = 1, n_step = 1;
  long unblocked_bc = 0;
  long use_nts = 0;

  ifreq = 1.0 / getFreq();
  // Read command line arguments
  if (argc > 1) {
    M = atoi(argv[1]);
    N = atoi(argv[2]);
    K = atoi(argv[3]);
    bm = atoi(argv[4]);
    while (M % bm != 0) bm--;
    bn = atoi(argv[5]);
    while (N % bn != 0) bn--;
    bk = atoi(argv[6]);
    while (K % bk != 0 || bk % 2 != 0) {
      bk--;
      if (bk <= 0) {
        printf("Error: could not find suitable bk value\n");
        exit(0);
      }
    }
    if (argc > 7) {
      kbf = atoi(argv[7]);
    }
    if (argc > 8){
      K_layers = atoi(argv[8]);
    }
    if (argc > 9) {
      n_layers = atoi(argv[9]);
      if (n_layers == -1) {
        double size_total = (double)1.0 * ((double)sizeof(DType) * (double)M * (double)K + (double)sizeof(CType) * (double)M * (double)N + (double)sizeof(DType) * (double)K * (double)N) / (1024.0 * 1024.0 * 1024.0);
        double low_limit_in_gb = 5.0;
        n_layers = 1;
        while (size_total < low_limit_in_gb) {
          n_layers++;
          size_total = (double)n_layers * ((double)sizeof(DType) * (double)M * (double)K + (double)sizeof(CType) * (double)M * (double)N + (double)sizeof(DType) * (double)K * (double)N) / (1024.0 * 1024.0 * 1024.0);
        }
        printf("Autocalculated %ld layers with total size %.2g GB\n", n_layers, size_total);
      }
    }
    if (argc > 10) {
      n_iters = atoi(argv[10]);
    }
    if (argc > 11) {
      check_correctness = atoi(argv[11]);
    }
    // argv[12] is dtype, parsed in main()
    if (argc > 13) {
      m_step = atoi(argv[13]);
    }
    if (argc > 14) {
      n_step = atoi(argv[14]);
    }
    if (argc > 15) {
      unblocked_bc = atoi(argv[15]);
    }
    if (argc > 16) {
      use_nts = atoi(argv[16]);
    }
  }

  /* If kbf == -2 and K_layers == -2, use roofline model predictor (predicts K_layers / c_copies and nstep1) */
  if (kbf == -2 && K_layers == -2) {
    int predicted_kbf, predicted_K_layers;
    long long hw_threads, hw_bm, hw_bn, hw_c_copies_limit;
    double hw_bw_per_core, hw_c_bw_per_core, hw_compute_per_core;
    get_platform_roofline_params(
        &hw_threads, &hw_bm, &hw_bn,
        &hw_bw_per_core, &hw_c_bw_per_core, &hw_compute_per_core,
        &hw_c_copies_limit
    );
    predict_config_roofline(
        M, N, K, &predicted_kbf, &predicted_K_layers,
        hw_threads, hw_bm, hw_bn,
        hw_bw_per_core, hw_c_bw_per_core, hw_compute_per_core,
        hw_c_copies_limit
    );
    kbf = predicted_kbf;
    K_layers = predicted_K_layers;
    printf("Roofline Model Prediction: M=%ld N=%ld K=%ld -> kbf=%ld, K_layers=%ld\n", M, N, K, kbf, K_layers);
  }

  /* If kbf == -3 and K_layers == -3, use k-NN predictor */
  if (kbf == -3 && K_layers == -3) {
    int predicted_kbf, predicted_K_layers;
    predict_config_knn((int)M, (int)N, (int)K, &predicted_kbf, &predicted_K_layers);
    kbf = predicted_kbf;
    K_layers = predicted_K_layers;
    printf("k-NN Model Prediction: M=%ld N=%ld K=%ld -> kbf=%ld, K_layers=%ld\n", M, N, K, kbf, K_layers);
  }

  /* If any of kbf, K_layers, m_step, n_step, unblocked_bc is -1, apply H9 heuristic (size-bin lookup) */
  if (kbf == -1 || K_layers == -1 || m_step == -1 || n_step == -1 || unblocked_bc == -1) {
    long h_kbf, h_K_layers, h_m_step, h_n_step, h_flat;
    sfc_heuristic_h9(M, N, K, bm, bn, bk, &h_kbf, &h_K_layers, &h_m_step, &h_n_step, &h_flat);
    if (kbf == -1)          kbf = h_kbf;
    if (K_layers == -1)     K_layers = h_K_layers;
    if (m_step == -1)       m_step = h_m_step;
    if (n_step == -1)       n_step = h_n_step;
    if (unblocked_bc == -1) unblocked_bc = h_flat;
    printf("Heuristic H9 (size-bin): kbf=%ld K_layers=%ld m_step=%ld n_step=%ld flat=%ld\n",
           kbf, K_layers, m_step, n_step, unblocked_bc);
  }

  long Mb = M/bm, Nb = N/bn, Kb = K/bk;
  // Allocate buffers
  DType **B = (DType**) malloc(n_layers*sizeof(DType*));
  check_null_ptr(B, "B array");
  CType **C = (CType**) malloc(n_layers*sizeof(CType*));
  check_null_ptr(C, "C array");
  DType **A = (DType**) malloc(n_layers    *sizeof(DType*));
  check_null_ptr(A, "A array");
  for (i = 0; i < n_layers; i++) {
    A[i] = (DType*) libxsmm_aligned_malloc(M*K*sizeof(DType), ALIGNMENT_SIZE);
    B[i] = (DType*) libxsmm_aligned_malloc(K*N*sizeof(DType), ALIGNMENT_SIZE);
    C[i] = (CType*) libxsmm_aligned_malloc(M*N*sizeof(CType), ALIGNMENT_SIZE);
    check_null_ptr(A[i], "A[i] array");
    check_null_ptr(B[i], "B[i] array");
    check_null_ptr(C[i], "C[i] array");
  }
  
  // Allocate reference buffers
  float *naive_b = (float*)libxsmm_aligned_malloc( K*N*sizeof(float), ALIGNMENT_SIZE);
  check_null_ptr(naive_b, "naive_b array");
  float *naive_c = (float*)libxsmm_aligned_malloc( M*N*sizeof(float), ALIGNMENT_SIZE);
  check_null_ptr(naive_c, "naive_c array");
  float *naive_c_opt = (float*)libxsmm_aligned_malloc( M*N*sizeof(float), ALIGNMENT_SIZE);
  check_null_ptr(naive_c_opt, "naive_c_opt array");
  float *naive_a = (float*)libxsmm_aligned_malloc( M*K*sizeof(float), ALIGNMENT_SIZE);
  check_null_ptr(naive_a, "naive_a array");
  DType *naive_b_lp  = (DType*)libxsmm_aligned_malloc( K*N*sizeof(DType), ALIGNMENT_SIZE);
  check_null_ptr(naive_b_lp, "naive_b_lp array");
  CType *naive_c_lp = (CType*)libxsmm_aligned_malloc( M*N*sizeof(CType), ALIGNMENT_SIZE);
  check_null_ptr(naive_c_lp, "naive_c_lp array");
  DType *naive_a_lp = (DType*)libxsmm_aligned_malloc( M*K*sizeof(DType), ALIGNMENT_SIZE);
  check_null_ptr(naive_a_lp, "naive_a_lp array");

  // Allocate and initialize per-M / per-N dequant scales (I8F32 variant)
  float *a_scales = NULL;
  float *b_scales = NULL;
  if (dequant_f32) {
    a_scales = (float*)libxsmm_aligned_malloc( M*sizeof(float), ALIGNMENT_SIZE);
    check_null_ptr(a_scales, "a_scales array");
    b_scales = (float*)libxsmm_aligned_malloc( N*sizeof(float), ALIGNMENT_SIZE);
    check_null_ptr(b_scales, "b_scales array");
    for (long im = 0; im < M; im++) a_scales[im] = 0.001f + (float)(rand() % 100) / 100000.0f;
    for (long in = 0; in < N; in++) b_scales[in] = 0.001f + (float)(rand() % 100) / 100000.0f;
  }
  
  // Init buffers - for I8, initialize directly; for others, use float conversion
  if (std::is_same<DType, char>::value) {
    // Direct I8 initialization
    init_buf_int((char*)naive_a_lp, M*K, -128, 127);
    init_buf_int((char*)naive_b_lp, K*N, -128, 127);
    init_buf_int((int*)naive_c_lp, M*N, -1000000, 1000000);
    // Convert to float for reference computation
    sfc_ca_gemm_convert_lp_f32<DType>((void*)naive_a_lp, naive_a, M*K);
    sfc_ca_gemm_convert_lp_f32<DType>((void*)naive_b_lp, naive_b, N*K);
    sfc_ca_gemm_convert_lp_f32<CType>((void*)naive_c_lp, naive_c, N*M);
  } else {
    // Original float-based initialization for BF16/FP32
    init_buf( naive_b,    K*N, 0, 0 );
    init_buf( naive_c,    M*N, 0, 0 );
    init_buf( naive_a,    M*K, 0, 0 );
    sfc_ca_gemm_rne_convert_fp32_lp<DType>( naive_b,     (void*)naive_b_lp,     N*K);
    sfc_ca_gemm_convert_lp_f32<DType>( (void*)naive_b_lp, naive_b, N*K);
    sfc_ca_gemm_rne_convert_fp32_lp<CType>( naive_c,    (void*)naive_c_lp,    N*M);
    sfc_ca_gemm_convert_lp_f32<CType>( (void*)naive_c_lp, naive_c, N*M);
    sfc_ca_gemm_rne_convert_fp32_lp<DType>( naive_a,    (void*)naive_a_lp,    M*K);
    sfc_ca_gemm_convert_lp_f32<DType>( (void*)naive_a_lp, naive_a, M*K);
  }
  for (i = 0; i < n_layers; i++) {
    sfc_ca_gemm_matrix_copy_KC_to_KCCK<DType>( (void*)naive_a_lp, (void*)A[i], K, M, bk, bm);
    if (unblocked_bc > 0) {
      memcpy((void *)B[i], (void *)naive_b_lp, N*K*sizeof(DType));
      memcpy((void *)C[i], (void *)naive_c_lp, N*M*sizeof(CType));
    } else {
      sfc_ca_gemm_matrix_copy_NC_to_NCNC<DType>( (void*)naive_b_lp, (void*)B[i] , N, K, bn, bk);
      sfc_ca_gemm_matrix_copy_NC_to_NCNC<CType>( (void*)naive_c_lp, (void*)C[i], N, M, bn, bm);
    }
  }
  
  // Compute reference if requested
  if (check_correctness) {
    naive_gemm_t naive_param;
    naive_param.N = N;
    naive_param.K = K;
    naive_param.M = M;
    naive_param.fuse_type = 0;
    naive_gemm_fp(&naive_param, naive_b, naive_c, naive_a);
    if (dequant_f32) {
      // Reference for I8F32: dequantize the exact I32 result with the per-M/per-N scales.
      // naive_c is stored as [N][M] (c[n*M + m]).
      for (long in = 0; in < N; in++) {
        for (long im = 0; im < M; im++) {
          naive_c[in * M + im] *= a_scales[im] * b_scales[in];
        }
      }
    } else {
      sfc_ca_gemm_rne_convert_fp32_lp<CType>( naive_c,     (void*)naive_c_lp, (N*M) );
      sfc_ca_gemm_convert_lp_f32<CType>( (void*)naive_c_lp, naive_c, N*M);
    }
  } 
  
  // Setup GEMM configuration
  gemm_config_t *gemm_cfg = setup_gemm_config<DType>(M, N, K, bm, bn, bk, kbf, K_layers, m_step, n_step, unblocked_bc, use_nts, dequant_f32 ? 1 : 0);
  sfc_ca_gemm_setup_groups(gemm_cfg, (double)bm * bn * sizeof(CType));
  if (dequant_f32) {
    gemm_cfg->a_scales = (void*)a_scales;
    gemm_cfg->b_scales = (void*)b_scales;
  }
  if (gemm_cfg->a_mpanel) {
    // Each A block [bk/vp][bm][vp] -> [bm/16][bk/vp][16][vp], so every AMX A tile is one contiguous 1 KB load.
    const long vp = libxsmm_cpuid_dot_pack_factor(sfc_ca_gemm_get_libxsmm_dtype<DType>()), blk = bk * bm;
    for (i = 0; i < n_layers; i++) {
#pragma omp parallel for
      for (long b = 0; b < Mb * Kb; b++) {
        DType *p = A[i] + b * blk;
        std::vector<DType> t(p, p + blk);
        for (long kp = 0; kp < bk / vp; kp++)
          for (long m = 0; m < bm; m++)
            for (long v = 0; v < vp; v++)
              p[(((m / 16) * (bk / vp) + kp) * 16 + m % 16) * vp + v] = t[(kp * bm + m) * vp + v];
      }
    }
  }
  if (gemm_cfg->round_major) {
    const long brc = gemm_cfg->brcount, blk = bk * bm;
    DType *tmp = (DType *)libxsmm_aligned_malloc(LIBXSMM_MAX(M, N) * K * sizeof(DType), ALIGNMENT_SIZE);
    auto repack = [&](DType *buf, long Pb) {
      memcpy(tmp, buf, Pb * Kb * blk * sizeof(DType));
#pragma omp parallel for collapse(2)
      for (long p = 0; p < Pb; p++)
        for (long kb = 0; kb < Kb; kb++)
          memcpy(buf + (((kb / brc) * Pb + p) * brc + kb % brc) * blk, tmp + (p * Kb + kb) * blk, blk * sizeof(DType));
    };
    for (i = 0; i < n_layers; i++) { repack(A[i], Mb); repack(B[i], Nb); }
    libxsmm_free(tmp);
  }
  // Permute C tiles between [Nb][Mb] order and SFC order (to_sfc = 0 is the inverse).
  auto permute_c = [&](CType *dst, const CType *src, bool to_sfc) {
    const long blk = bm * bn;
#pragma omp parallel for
    for (long s = 0; s < Mb * Nb; s++) {
      int i_m, i_n;
      sfc_ca_gemm_extract_indices_from_sfc(&i_m, &i_n, gemm_cfg->sfc_index_map, (int)s, gemm_cfg->index_tsize);
      const long std_off = ((long)i_n * Mb + i_m) * blk;
      memcpy(dst + (to_sfc ? s * blk : std_off), src + (to_sfc ? std_off : s * blk), blk * sizeof(CType));
    }
  };
  if (gemm_cfg->c_sfc) {
    CType *tmp = (CType *)libxsmm_aligned_malloc(M * N * sizeof(CType), ALIGNMENT_SIZE);
    for (i = 0; i < n_layers; i++) {
      memcpy(tmp, C[i], M * N * sizeof(CType));
      permute_c(C[i], tmp, true);
    }
    libxsmm_free(tmp);
  }

  // Warmup iteration
  run_gemm_n_layers<DType>(n_layers, gemm_cfg, A, B, C);

  // Check correctness if requested
  printf("##############################################################\n");
  printf("    %ld Sets of GEMMS with sizes  %ld x %ld x %ld  (M x N x K)  \n", n_layers, M, N, K);
  printf("##############################################################\n");

  if (check_correctness) {
    libxsmm_matdiff_info norms, diff;
    libxsmm_matdiff_clear(&norms);
    libxsmm_matdiff_clear(&diff);
    if (dequant_f32) {
      // C already holds F32 (dequantized); copy/de-block directly as F32.
      if (unblocked_bc > 0) {
        memcpy((void *)naive_c_opt, (void *)C[n_layers-1], N*M*sizeof(float));
      } else if (gemm_cfg->c_sfc) {
        CType *c_std = (CType *)libxsmm_aligned_malloc(M * N * sizeof(CType), ALIGNMENT_SIZE);
        permute_c(c_std, C[n_layers-1], false);
        sfc_ca_gemm_matrix_copy_NCNC_to_NC<float>( (void*)c_std, (void*)naive_c_opt, N, M, bn, bm );
        libxsmm_free(c_std);
      } else {
        sfc_ca_gemm_matrix_copy_NCNC_to_NC<float>( (void*)C[n_layers-1], (void*)naive_c_opt, N, M, bn, bm );
      }
    } else {
      if (unblocked_bc > 0) {
        memcpy((void *)naive_c_lp, (void *)C[n_layers-1], N*M*sizeof(CType));
      } else if (gemm_cfg->c_sfc) {
        CType *c_std = (CType *)libxsmm_aligned_malloc(M * N * sizeof(CType), ALIGNMENT_SIZE);
        permute_c(c_std, C[n_layers-1], false);
        sfc_ca_gemm_matrix_copy_NCNC_to_NC<CType>( (void*)c_std, (void*)naive_c_lp, N, M, bn, bm );
        libxsmm_free(c_std);
      } else {
        sfc_ca_gemm_matrix_copy_NCNC_to_NC<CType>( (void*)C[n_layers-1], (void*)naive_c_lp, N, M, bn, bm );
      }
      sfc_ca_gemm_convert_lp_f32<CType>( (void*)naive_c_lp, naive_c_opt, N*M );
    }
    printf("##########################################\n");
    printf("#           Correctness                  #\n");
    printf("##########################################\n");
    libxsmm_matdiff(&norms, LIBXSMM_DATATYPE_F32, N*M, 1, naive_c, naive_c_opt, 0, 0);
    printf("L1 reference  : %.25g\n", norms.l1_ref);
    printf("L1 test       : %.25g\n", norms.l1_tst);
    printf("L2 abs.error  : %.24f\n", norms.l2_abs);
    printf("L2 rel.error  : %.24f\n", norms.l2_rel);
    printf("Linf abs.error: %.24f\n", norms.linf_abs);
    printf("Linf rel.error: %.24f\n", norms.linf_rel);
    printf("Check-norm    : %.24f\n", norms.normf_rel);
    libxsmm_matdiff_reduce(&diff, &norms);
  }

  // benchmark the GEMM
  // SFC_CA_GEMM_SKIP_REDUCTION=1 times only the GEMM phase (C is incomplete when K_layers > 1).
  const bool skip_reduction = getenv("SFC_CA_GEMM_SKIP_REDUCTION") && atoi(getenv("SFC_CA_GEMM_SKIP_REDUCTION")) > 0;
  if (skip_reduction) printf("SFC_CA_GEMM_SKIP_REDUCTION: timing without the K_layers C reduction\n");
  const int n_threads = omp_get_max_threads();
  std::vector<int> cyc_fd(n_threads, -1);
#pragma omp parallel
  cyc_fd[omp_get_thread_num()] = open_thread_cycles_counter();
#ifdef __linux__
  for (int fd : cyc_fd) if (fd >= 0) { ioctl(fd, PERF_EVENT_IOC_RESET, 0); ioctl(fd, PERF_EVENT_IOC_ENABLE, 0); }
#endif
  auto t_start = getTime();
  for (long it = 0; it < n_iters; it++) {
    if (skip_reduction) run_gemm_n_layers_no_reduction<DType>(n_layers, gemm_cfg, A, B, C);
    else run_gemm_n_layers<DType>(n_layers, gemm_cfg, A, B, C);
  }
  auto t_end = getTime();
  double cyc_sum = 0.0;
  int n_cyc = 0;
#ifdef __linux__
  for (int fd : cyc_fd) {
    if (fd < 0) continue;
    ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);
    unsigned long long c = 0;
    if (read(fd, &c, sizeof(c)) == sizeof(c)) { cyc_sum += (double)c; n_cyc++; }
    close(fd);
  }
#endif

  // Print performance/model numbers
  double gflop = (2.0*(double)n_layers*(double)M*(double)N*(double)K) / (1000*1000*1000);
  printf("Time is %.5g ms (%.7g GFLOPS)\n", 1000.0*(t_end-t_start)/(1.0*n_iters), gflop/((t_end-t_start)/(1.0*n_iters)));
  printf("Effective A sizes: %.5g GB\n", ((double)sizeof(DType)*(double)n_layers*(double)M*(double)K)/(1024.0*1024.0*1024.0));
  printf("Effective total GEMM sizes: %.5g GB\n", ((double)n_layers * ((double)sizeof(DType) * (double)M * (double)K + (double)sizeof(CType) * (double)M * (double)N + (double)sizeof(DType) * (double)K * (double)N))/(1024.0*1024.0*1024.0));
  printf("Effective A BW is %.5g GB/s\n", (((double)sizeof(DType)*(double)n_layers*(double)M*(double)K) / (1024.0*1024.0*1024.0))/((t_end-t_start)/(1.0*n_iters)));
  printf("MEASURE %.7g SFC_CA_GEMM_%ld_%ld_%ld_%ld_%ld_%ld_bf%ld_replication_%ld_stepM_%ld_stepN_%ld_act_%ld_nts_%ld_threads%d\n", gflop / ((t_end - t_start) / (1.0 * n_iters)), M, N, K, bm, bn, bk, kbf, K_layers, m_step, n_step, unblocked_bc, use_nts, omp_get_max_threads());

  // Peak FLOPs/cycle/core defaults to the generic AMX/AVX-512 rates; override with SFC_CA_GEMM_FLOPS_PER_CYCLE.
  double flops_per_cycle = std::is_same<DType, libxsmm_bfloat16>::value ? 1024.0 :
                           (std::is_same<DType, libxsmm_bfloat8>::value || std::is_same<DType, char>::value) ? 2048.0 :
                           std::is_same<DType, float>::value ? 64.0 : 32.0;
  if (getenv("SFC_CA_GEMM_FLOPS_PER_CYCLE")) flops_per_cycle = atof(getenv("SFC_CA_GEMM_FLOPS_PER_CYCLE"));
  // Optional reference % of peak at a fixed nominal frequency (SFC_CA_GEMM_FREQ_GHZ).
  if (getenv("SFC_CA_GEMM_FREQ_GHZ")) {
    double freq_ghz = atof(getenv("SFC_CA_GEMM_FREQ_GHZ"));
    double peak_gflops = (double)omp_get_max_threads() * freq_ghz * flops_per_cycle;
    printf("Peak is %.7g GFLOPS (%d cores x %.3g GHz x %.0f FLOPs/cycle) -> %.2f%% of peak\n", peak_gflops, omp_get_max_threads(), freq_ghz, flops_per_cycle, 100.0 * (gflop / ((t_end - t_start) / (1.0 * n_iters))) / peak_gflops);
  }
  if (n_cyc == n_threads) {
    // Spin-waiting threads keep counting, so this is the average core clock over the timed loop.
    double cyc_avg = cyc_sum / n_cyc;
    double meas_ghz = cyc_avg / (t_end - t_start) / 1e9;
    double fpc = gflop * 1e9 * (double)n_iters / ((double)n_threads * cyc_avg);
    printf("Measured freq %.3f GHz -> %.1f FLOPs/cycle/core -> %.2f%% of peak at measured freq\n", meas_ghz, fpc, 100.0 * fpc / flops_per_cycle);
  } else {
    printf("Measured freq unavailable (perf_event_open failed on %d/%d threads)\n", n_threads - n_cyc, n_threads);
  }

  if (getenv("SFC_CA_GEMM_LAYER_TIMES") && atoi(getenv("SFC_CA_GEMM_LAYER_TIMES")) > 0) {
    std::vector<double> t_st(n_threads), t_dn(n_threads), layer_ms(n_layers, 0.0);
    double s_fork = 0, s_first = 0, s_med = 0, s_last = 0, s_end = 0;
    g_thread_start = t_st.data();
    g_thread_done = t_dn.data();
    for (long it = 0; it < n_iters; it++) {
      for (long l = 0; l < n_layers; l++) {
        double t0 = getTime();
        run_gemm_layer<DType>(gemm_cfg, A[l], B[l], C[l]);
        double t1 = getTime();
        std::sort(t_st.begin(), t_st.end());
        std::sort(t_dn.begin(), t_dn.end());
        s_fork  += t_st[n_threads - 1] - t0;
        s_first += t_dn[0] - t0;
        s_med   += t_dn[n_threads / 2] - t0;
        s_last  += t_dn[n_threads - 1] - t0;
        s_end   += t1 - t0;
        layer_ms[l] += 1000.0 * (t1 - t0);
      }
    }
    g_thread_start = g_thread_done = NULL;
    const double n = 1000.0 / (double)(n_iters * n_layers);
    printf("Layer times [ms]:");
    for (long l = 0; l < n_layers; l++) printf(" %.3f", layer_ms[l] / (double)n_iters);
    printf("\nAvg layer [ms]: last thread started %.3f | threads done: first %.3f median %.3f last %.3f | layer end %.3f\n",
           s_fork * n, s_first * n, s_med * n, s_last * n, s_end * n);
  }

#ifdef PRINT_THREAD_WORK_ASSIGNMENT
  // We run foo loop to capture work assignment thread_work_t
  // Open a file to write the thread work assignment
  FILE *f = fopen("thread_work_assignment.txt", "w");
  thread_work_t *thread_work = (thread_work_t *)malloc(Mb * Nb * K_layers * sizeof(thread_work_t));
  long index_to_store = 0;
#pragma omp parallel for
  for (int i_sfc = 0; i_sfc < Mb * Nb * K_layers; i_sfc++)
  {
    int tid = omp_get_thread_num();
    int i_m, i_n, i_k_layer = 0;
    sfc_ca_gemm_extract_indices_from_sfc(&i_m, &i_n, gemm_cfg->sfc_index_map, i_sfc % (Mb * Nb), gemm_cfg->index_tsize);
    i_k_layer = i_sfc / (Mb * Nb);
#pragma omp critical
    {
      thread_work[index_to_store].thread_id = tid;
      thread_work[index_to_store].m_block = i_m;
      thread_work[index_to_store].n_block = i_n;
      thread_work[index_to_store].k_layer = i_k_layer;
      index_to_store++;
    }
  }
  // Print the info stored in thread_work
  for (long i = 0; i < index_to_store; i++)
  {
    fprintf(f, "Thread %ld, M-block %ld, N-block %ld, K-layer %ld\n",
            thread_work[i].thread_id,
            thread_work[i].m_block,
            thread_work[i].n_block,
            thread_work[i].k_layer);
  }
  fclose(f);
  free(thread_work);
#endif

#if 0
  if (K_layers > 1) {
    // Now run without reduction inside the kernel and time that
    double time_full_gemm = (t_end - t_start) / (1.0 * n_iters);
    double time_reduction = 0.0;
    // Estimate time spent in reduction
    t_start = getTime();
    for (long it = 0; it < n_iters; it++) {
      run_gemm_n_layers_no_reduction<DType>(n_layers, gemm_cfg, A, B, C);
    }
    t_end = getTime();
    printf("Time without reduction is %.5g ms (%.7g GFLOPS)\n", 1000.0*(t_end-t_start)/(1.0*n_iters), gflop/((t_end-t_start)/(1.0*n_iters)));
    printf("MEASURE %.7g SFC_CA_GEMM_NO_REDUCTION_%ld_%ld_%ld_%ld_%ld_%ld_bf%ld_replication_%ld_threads%d\n", gflop / ((t_end - t_start) / (1.0 * n_iters)), M, N, K, bm, bn, bk, kbf, K_layers, omp_get_max_threads());
    time_reduction = time_full_gemm - (t_end - t_start) / (1.0 * n_iters);
    double total_c_reduction_volume = (double)sizeof(CType) * (double)M * (double)N * (double)(n_layers) * (double)(K_layers);
    double reduction_bw = (total_c_reduction_volume / (1024.0 * 1024.0 * 1024.0)) / (time_reduction);
    printf("Estimated reduction time is %.5g ms (%.5g GB/s)\n", 1000.0 * time_reduction, reduction_bw);
  }
#endif

  // Free buffers
  libxsmm_free(naive_b);
  libxsmm_free(naive_c);
  libxsmm_free(naive_c_opt);
  libxsmm_free(naive_a);
  libxsmm_free(naive_b_lp);
  libxsmm_free(naive_c_lp);
  libxsmm_free(naive_a_lp);
  if (a_scales != NULL) libxsmm_free(a_scales);
  if (b_scales != NULL) libxsmm_free(b_scales);
  for (i = 0; i < n_layers; i++) {
    libxsmm_free(A[i]);
    libxsmm_free(B[i]);
    libxsmm_free(C[i]);
  }
  // Free config buffers
  if (gemm_cfg->sfc_index_map != NULL) {
    libxsmm_free(gemm_cfg->sfc_index_map);
  }

  if (gemm_cfg->scratch_B != NULL) {
    libxsmm_free(gemm_cfg->scratch_B);
  }

  CType **output_partial_array = (CType**)gemm_cfg->gemm_scratch;
  if (output_partial_array[0] != NULL)
  {
    libxsmm_free(output_partial_array[0]);
  }
  if (gemm_cfg->c_tile_sync != NULL) libxsmm_free(gemm_cfg->c_tile_sync);
  if (gemm_cfg->c_partial_scratch != NULL) libxsmm_free(gemm_cfg->c_partial_scratch);
  free(B);
  free(C);
  free(A);
  libxsmm_free(gemm_cfg->gemm_scratch);
  delete gemm_cfg;
  return 0;
}

int main(int argc, char** argv) {
  int use_dtype = 1;
  if (argc > 12) {
    if (strcmp(argv[12],"BF16") == 0) {
      use_dtype = 1;
    }
    if (strcmp(argv[12],"BF8") == 0) {
      use_dtype = 2;
    }
    if (strcmp(argv[12],"F32") == 0) {
      use_dtype = 3;
    }
    if (strcmp(argv[12],"I8") == 0) {
      use_dtype = 4;
    }
    if (strcmp(argv[12],"F64") == 0) {
      use_dtype = 5;
    }
    if (strcmp(argv[12],"I8F32") == 0) {
      use_dtype = 6;
    }
  }
  if (use_dtype == 1) {
    return gemm_benchmark<libxsmm_bfloat16>(argc, argv);  
  } else if (use_dtype == 2) {
    return gemm_benchmark<libxsmm_bfloat8>(argc, argv);
  } else if (use_dtype == 3) {
    return gemm_benchmark<float>(argc, argv);
  } else if (use_dtype == 4) {
    return gemm_benchmark<char>(argc, argv);
  } else if (use_dtype == 5) {
    return gemm_benchmark<double>(argc, argv);
  } else if (use_dtype == 6) {
    return gemm_benchmark<char>(argc, argv, true);
  } else {
    return 0;
  }
}