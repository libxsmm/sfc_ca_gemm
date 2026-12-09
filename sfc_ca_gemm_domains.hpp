/******************************************************************************
* Copyright (c) Intel Corporation - All rights reserved.                      *
* This file is part of the LIBXSMM library.                                   *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/libxsmm/libxsmm/                    *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
// Hierarchical partition for run_gemm: K_layers inside thread domains (e.g. NUMA nodes).
//
// SFC_CA_GEMM_DOMAINS=D  split the threads into D contiguous teams (compact pinning puts a team on one domain)
//                        and the SFC tile range into D contiguous bands. Team d computes band d for all K_layers,
//                        tasks ordered [layer][tile], split statically among its threads, so every K-layer's
//                        partial C and the A rows of band d stay within the domain. Without it, the flat
//                        layer-major task split hands whole K-layers to thread ranges, i.e. to domains.
// SFC_CA_GEMM_BIND_DOMAINS=1  (with D > 1) move every A/B panel to the NUMA node of the team that reads most of its
//                        tiles (ties spread round-robin over the tied teams) and every C tile and K-layer partial to the
//                        node of its band's team. A team's node is the node of its first thread.
#pragma once

#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <vector>

inline void sfc_ca_gemm_setup_domains(gemm_config_t *config) {
  const char *d = getenv("SFC_CA_GEMM_DOMAINS");
  const long T = omp_get_max_threads();
  config->domains = d ? std::max(1L, atol(d)) : 1;
  if (config->domains <= 1) { config->domains = 1; return; }
  if (config->locked_reduction || config->c_group > 0 || config->thread_chunk > 0 || config->domains > T ||
      config->domains > config->Mb * config->Nb) {
    printf("SFC_CA_GEMM_DOMAINS=%ld needs no lock-based reduction, C grouping or thread chunks, and <= threads/tiles; disabled\n",
           config->domains);
    config->domains = 1;
    return;
  }
  printf("Domains: %ld teams of ~%ld threads, each computing %ld SFC tiles x %ld K-layer(s)%s\n", config->domains,
         T / config->domains, config->Mb * config->Nb / config->domains, config->K_layers,
         (config->red_mode == 1 || config->red_mode == 3) ? " (owner/tree reduction uses the flat task ranges)" : "");
}

// Called inside the parallel region of run_gemm; task(i_round, i_sfc) is the per-tile BRGEMM body,
// i_sfc = layer * Mb*Nb + SFC tile index.
template <typename Task>
void sfc_ca_gemm_run_domains(const gemm_config_t *config, Task &&task) {
  const long MbNb = config->Mb * config->Nb, KL = config->K_layers, R = config->k_rounds, D = config->domains;
  const long T = omp_get_num_threads(), t = omp_get_thread_num();
  const long d = t * D / T;
  const long t_lo = (d * T + D - 1) / D, t_hi = ((d + 1) * T + D - 1) / D;  // threads of team d
  const long b_lo = d * MbNb / D, b_len = (d + 1) * MbNb / D - b_lo;      // SFC tiles of band d
  const long n = b_len * KL, nt = t_hi - t_lo, lt = t - t_lo, q = n / nt, r = n % nt;
  const long j0 = lt * q + std::min(lt, r), j1 = j0 + q + (lt < r ? 1 : 0);
  for (long i_r = 0; i_r < R; i_r++) {
    for (long j = j0; j < j1; j++) task((int)i_r, (int)((j / b_len) * MbNb + b_lo + j % b_len));
    if (config->round_barrier) {
#pragma omp barrier
    }
  }
}

// After the A/B repacking and C permutation, before the first GEMM. Blocked A/B/C only; C needs SFC_CA_GEMM_C_SFC=1.
template <typename DType, typename CType>
void sfc_ca_gemm_bind_domains(const gemm_config_t *cfg, DType **A, DType **B, CType **C, long n_layers) {
  const char *e = getenv("SFC_CA_GEMM_BIND_DOMAINS");
  if (!e || atoi(e) <= 0) return;
  if (cfg->domains <= 1 || cfg->unblocked_bc > 0) {
    printf("SFC_CA_GEMM_BIND_DOMAINS needs SFC_CA_GEMM_DOMAINS > 1 and blocked A/B/C; skipped\n");
    return;
  }
  const long D = cfg->domains, Mb = cfg->Mb, Nb = cfg->Nb, MbNb = Mb * Nb, KL = cfg->K_layers;
  const long M = cfg->M, N = cfg->N, K = cfg->K, bm = cfg->bm, bn = cfg->bn, bk = cfg->bk;
  std::vector<long> node(D, 0);
#pragma omp parallel
  {
    const long T = omp_get_num_threads(), t = omp_get_thread_num(), d = t * D / T;
    if (t == (d * T + D - 1) / D) {
      unsigned cpu = 0, nd = 0;
      syscall(SYS_getcpu, &cpu, &nd, NULL);
      node[d] = nd;
    }
  }
  // Owner team of each A panel (row) and B panel (column): the team with most of its tiles.
  std::vector<long> cntA(Mb * D, 0), cntB(Nb * D, 0), ownA(Mb), ownB(Nb);
  for (long d = 0; d < D; d++) {
    for (long s = d * MbNb / D; s < (d + 1) * MbNb / D; s++) {
      int i_m, i_n;
      sfc_ca_gemm_extract_indices_from_sfc(&i_m, &i_n, cfg->sfc_index_map, (int)s, cfg->index_tsize);
      cntA[i_m * D + d]++;
      cntB[i_n * D + d]++;
    }
  }
  auto owner = [D](const long *cnt, long p) {
    const long mx = *std::max_element(cnt, cnt + D);
    long n_tied = 0;
    for (long d = 0; d < D; d++) n_tied += (cnt[d] == mx);
    for (long d = 0, k = p % n_tied; d < D; d++) if (cnt[d] == mx && k-- == 0) return d;
    return 0L;
  };
  for (long p = 0; p < Mb; p++) ownA[p] = owner(&cntA[p * D], p);
  for (long p = 0; p < Nb; p++) ownB[p] = owner(&cntB[p * D], p);

  // Ownership is resolved per 2 MiB chunk (the team owning most of its bytes), so transparent huge pages are not
  // split by mbind; consecutive chunks with the same team are bound with one call.
  const size_t H = 2UL << 20;
  double moved = 0;
  long failed = 0;
  struct Buf { const char *base; size_t len; std::vector<double> bytes; };  // bytes[chunk * D + team]
  auto new_buf = [&](const void *base, size_t len) { return Buf{(const char *)base, len, std::vector<double>(((len + H - 1) / H) * D, 0.0)}; };
  auto add = [&](Buf &b, size_t off, size_t len, long team) {
    for (size_t o = off, end = off + len; o < end;) {
      const size_t c = o / H, e = std::min(end, (c + 1) * H);
      b.bytes[c * D + team] += (double)(e - o);
      o = e;
    }
  };
  auto bind_buf = [&](const Buf &b) {
    const long nc = (long)(b.bytes.size() / D);
    std::vector<long> own(nc, -1);
    for (long c = 0; c < nc; c++) {
      const double *x = &b.bytes[c * D];
      const long t = (long)(std::max_element(x, x + D) - x);
      if (x[t] > 0) own[c] = node[t];
    }
    for (long c0 = 0; c0 < nc;) {
      long c1 = c0 + 1;
      while (c1 < nc && own[c1] == own[c0]) c1++;
      if (own[c0] >= 0) {
        const uintptr_t a0 = ((uintptr_t)b.base + c0 * H) & ~(uintptr_t)4095;
        const uintptr_t a1 = ((uintptr_t)b.base + std::min(b.len, c1 * H) + 4095) & ~(uintptr_t)4095;
        unsigned long mask[16] = {0};
        mask[own[c0] / 64] |= 1UL << (own[c0] % 64);
        // MPOL_BIND=2, MPOL_MF_MOVE=2
        if (syscall(SYS_mbind, (void *)a0, a1 - a0, 2, mask, 1024, 2) == 0) moved += (double)(a1 - a0); else failed++;
      }
      c0 = c1;
    }
  };
  // Panel p of a slice spans [off + p*stride, +stride).
  auto add_panels = [&](Buf &b, size_t off, long np, size_t stride, const std::vector<long> &own) {
    for (long p = 0; p < np; p++) add(b, off + p * stride, stride, own[p]);
  };
  const size_t es = sizeof(DType);
  for (long i = 0; i < n_layers; i++) {
    Buf a = new_buf(A[i], M * K * es), bb = new_buf(B[i], N * K * es);
    if (cfg->round_major) {
      // Round g holds K blocks [k0, k0+bc) as [panel][bc][bk][bm or bn].
      for (long g = 0; g < KL * cfg->k_rounds; g++) {
        const long k0 = cfg->rnd_k0[g], bc = cfg->rnd_bc[g];
        if (bc <= 0) continue;
        add_panels(a, k0 * M * bk * es, Mb, bc * bk * bm * es, ownA);
        add_panels(bb, k0 * N * bk * es, Nb, bc * bk * bn * es, ownB);
      }
    } else {
      add_panels(a, 0, Mb, K * bm * es, ownA);
      add_panels(bb, 0, Nb, K * bn * es, ownB);
    }
    bind_buf(a);
    bind_buf(bb);
  }
  if (cfg->c_sfc) {
    CType **scr = (CType **)cfg->gemm_scratch;
    const size_t tile = bm * bn * sizeof(CType), c_len = M * N * sizeof(CType);
    for (long i = 0; i < n_layers; i++) {
      Buf c = new_buf(C[i], c_len);
      for (long d = 0; d < D; d++) add(c, (d * MbNb / D) * tile, ((d + 1) * MbNb / D - d * MbNb / D) * tile, d);
      bind_buf(c);
    }
    if (KL > 1 && scr[0] != NULL) {
      Buf s = new_buf(scr[0], (KL - 1) * c_len);  // the K-layer partials are one contiguous allocation
      for (long l = 1; l < KL; l++)
        for (long d = 0; d < D; d++) add(s, (l - 1) * c_len + (d * MbNb / D) * tile, ((d + 1) * MbNb / D - d * MbNb / D) * tile, d);
      bind_buf(s);
    }
  }
  printf("Domains: bound A/B panels%s to the teams' NUMA nodes in 2 MiB chunks (%.2f GB, %ld failures)%s\n",
         cfg->c_sfc ? " and C tiles" : "", moved / 1e9, failed, cfg->c_sfc ? "" : "; C not bound (needs SFC_CA_GEMM_C_SFC=1)");
}
