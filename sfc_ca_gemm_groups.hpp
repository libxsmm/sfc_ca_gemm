/******************************************************************************
* Copyright (c) Intel Corporation - All rights reserved.                      *
* This file is part of the LIBXSMM library.                                   *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/libxsmm/libxsmm/                    *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
// C grouping for run_gemm: bound the live C working set when C does not fit the LLC.
//
// SFC_CA_GEMM_C_GROUP=G          tasks per group (0 = off). All threads run all K rounds of one group,
//                                then barrier, then the next group.
// SFC_CA_GEMM_C_GROUP_LAYERED=1  (K_layers = c > 1) a group is G/c consecutive SFC tiles taken from every
//                                layer, so the c thread teams still split K concurrently (2.5D/3D kept).
//                                Off: groups are consecutive tasks of the flat layer-major index space.
// SFC_CA_GEMM_C_GROUP_BARRIER=0  drop the barrier between groups (experiment).
#pragma once

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <algorithm>

inline void sfc_ca_gemm_setup_groups(gemm_config_t *config, double c_tile_bytes) {
  const long Kb_per_layer = (config->Kb + config->K_layers - 1) / config->K_layers;
  const long K_rounds = (Kb_per_layer + config->brcount - 1) / config->brcount;
  const char *g = getenv("SFC_CA_GEMM_C_GROUP");
  const char *b = getenv("SFC_CA_GEMM_C_GROUP_BARRIER");
  const char *l = getenv("SFC_CA_GEMM_C_GROUP_LAYERED");
  config->c_group = (g && K_rounds > 1 && !config->locked_reduction) ? std::max(0L, atol(g)) : 0;
  config->c_group_barrier = (b && atoi(b) == 0) ? 0 : 1;
  config->c_group_layered = (l && atoi(l) > 0 && config->K_layers > 1) ? 1 : 0;
  if (config->c_group > 0)
    printf("C grouping: all %ld K rounds per group of %ld tasks (%.1f MiB of C)%s, barrier %s\n", K_rounds,
           config->c_group, (double)config->c_group * c_tile_bytes / 1048576.0,
           config->c_group_layered ? ", layers interleaved" : "", config->c_group_barrier ? "on" : "off");
}

// Called inside the parallel region of run_gemm; task(i_k, i_sfc) is the per-tile BRGEMM body.
template <typename Task>
void sfc_ca_gemm_run_groups(const gemm_config_t *config, long Kb_per_layer, Task &&task) {
  const long MbNb = config->Mb * config->Nb, KL = config->K_layers, brcount = config->brcount;
  if (config->c_group_layered) {
    // Each group covers the same tile range in every layer: tasks are ordered [layer][tile] within
    // the group, so the static split hands each layer's sub-range to its own team of ~T/KL threads.
    const long g_tiles = std::max(1L, config->c_group / KL);
    for (long t0 = 0; t0 < MbNb; t0 += g_tiles) {
      const long len = std::min(g_tiles, MbNb - t0);
      const int n = (int)(len * KL);
      for (long i_k = 0; i_k < Kb_per_layer; i_k += brcount) {
#pragma omp for nowait
        for (int j = 0; j < n; j++) task((int)i_k, (int)((j / len) * MbNb + t0 + j % len));
      }
      if (config->c_group_barrier) {
#pragma omp barrier
      }
    }
  } else {
    const long n_tasks = MbNb * KL;
    for (long g0 = 0; g0 < n_tasks; g0 += config->c_group) {
      const int g1 = (int)std::min(g0 + config->c_group, n_tasks);
      for (long i_k = 0; i_k < Kb_per_layer; i_k += brcount) {
#pragma omp for nowait
        for (int i_sfc = (int)g0; i_sfc < g1; i_sfc++) task((int)i_k, i_sfc);
      }
      // Without it, fast threads run ahead into the next group and the LLC holds two groups' C.
      if (config->c_group_barrier) {
#pragma omp barrier
      }
    }
  }
}
