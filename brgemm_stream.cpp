/* brgemm_stream: the sfc_ca_gemm BRGEMM (32x32x32 BF16, stride batch-reduce) with controlled data movement.
 * Each thread loops: for r in rounds: for c in C tiles: C[c] (+)= sum_br A[j] * B[j], j = next A/B panel pair.
 * Dials: per-thread A/B pool (panel pairs, private or shared by all threads), number of C tiles revisited per
 * round (1 = hot C), rounds (round 0 zeroes C, later rounds read it). Cycles per thread via perf_event.
 * Run: ./brgemm_stream brcount rounds ab_pairs c_tiles shared calls_per_thread [warmup_calls]
 * Env: STREAM_NO_C_READ=1 -> beta=0 every call, no zeroing (C is only stored).
 *      STREAM_COLD_PAIRS=P STREAM_COLD_EVERY=k -> every k-th call uses the next pair of a P-pair cold pool instead
 *      (cold pool shared by all threads if shared=1, else private; the ab_pairs pool is then always private/hot).
 */
#include <libxsmm.h>
#include <linux/perf_event.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <vector>

static int open_cycles_counter() {
  struct perf_event_attr pe = {};
  pe.type = PERF_TYPE_HARDWARE;
  pe.size = sizeof(pe);
  pe.config = PERF_COUNT_HW_CPU_CYCLES;
  pe.disabled = 1;
  pe.exclude_kernel = 1;
  pe.exclude_hv = 1;
  return (int)syscall(__NR_perf_event_open, &pe, 0, -1, -1, 0);
}

int main(int argc, char **argv) {
  const long bm = 32, bn = 32, bk = 32;
  if (argc < 7) {
    fprintf(stderr, "Usage: %s brcount rounds ab_pairs c_tiles shared calls_per_thread [warmup_calls]\n", argv[0]);
    return 1;
  }
  const long brcount = atol(argv[1]), rounds = atol(argv[2]), ab_pairs = atol(argv[3]), c_tiles = atol(argv[4]);
  const int shared = atoi(argv[5]);
  const long calls = atol(argv[6]), warmup = argc > 7 ? atol(argv[7]) : calls / 10;
  const bool no_c_read = getenv("STREAM_NO_C_READ") && atoi(getenv("STREAM_NO_C_READ")) > 0;
  const long cold_pairs = getenv("STREAM_COLD_PAIRS") ? atol(getenv("STREAM_COLD_PAIRS")) : 0;
  const long cold_every = getenv("STREAM_COLD_EVERY") ? std::max(1L, atol(getenv("STREAM_COLD_EVERY"))) : 1;
  const bool cold = cold_pairs > 0;
  const bool b_fixed = getenv("STREAM_B_FIXED") && atoi(getenv("STREAM_B_FIXED")) > 0;
  const int T = omp_get_max_threads();
  const long panel = brcount * bk * bm;  // elements of one A (or B) panel
  const long per_sweep = rounds * c_tiles;
  const long sweeps = std::max(1L, calls / per_sweep), wsweeps = std::max(1L, warmup / per_sweep);

  libxsmm_init();
  auto dt = LIBXSMM_DATATYPE_BF16;
  auto l_flags = LIBXSMM_GEMM_VNNI_FLAGS('N', 'N', 'V', 'N') | LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG |
                 LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG;
  if (no_c_read) l_flags |= LIBXSMM_GEMM_FLAG_BETA_0;
  auto l_tc_flags = LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG | LIBXSMM_GEMM_VNNI_FLAGS('N', 'N', 'V', 'N');
  auto l_tr_flags = LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG | LIBXSMM_GEMM_VNNI_FLAGS('N', 'N', 'V', 'N');
  auto l_shape = libxsmm_create_gemm_shape(bm, bn, bk, bm, bk, bm, dt, dt, dt, LIBXSMM_DATATYPE_F32);
  auto l_br = libxsmm_create_gemm_batch_reduce_config(LIBXSMM_GEMM_BATCH_REDUCE_STRIDE, bm * bk * sizeof(libxsmm_bfloat16),
                                                      bk * bn * sizeof(libxsmm_bfloat16), brcount);
  libxsmm_gemmfunction brgemm = libxsmm_dispatch_brgemm(l_shape, l_flags, LIBXSMM_GEMM_PREFETCH_NONE, l_br);
  libxsmm_tilecfgfunction tilecfg = libxsmm_dispatch_tilecfg_gemm(l_shape, l_tc_flags);
  libxsmm_tilecfgfunction tilerel = libxsmm_dispatch_tilecfg_gemm(l_shape, l_tr_flags);
  if (!brgemm) { fprintf(stderr, "BRGEMM dispatch failed\n"); return 1; }

  // Shared pool: one copy, first-touched in parallel; private pools: each thread touches its own.
  libxsmm_bfloat16 *shared_ab = NULL;
  const long shared_pairs = cold ? cold_pairs : ab_pairs;
  if (shared) {
    shared_ab = (libxsmm_bfloat16 *)libxsmm_aligned_malloc(2 * shared_pairs * panel * sizeof(libxsmm_bfloat16), 2097152);
#pragma omp parallel for
    for (long i = 0; i < 2 * shared_pairs * panel; i++) shared_ab[i] = (libxsmm_bfloat16)(0x3f80 ^ (i & 0x7f));
  }
  std::vector<double> t_core(T), cyc_core(T);
#pragma omp parallel
  {
    const int tid = omp_get_thread_num();
    auto alloc_pool = [&](long pairs) {
      libxsmm_bfloat16 *p = (libxsmm_bfloat16 *)libxsmm_aligned_malloc(2 * pairs * panel * sizeof(libxsmm_bfloat16), 2097152);
      for (long i = 0; i < 2 * pairs * panel; i++) p[i] = (libxsmm_bfloat16)(0x3f80 ^ (i & 0x7f));
      return p;
    };
    libxsmm_bfloat16 *ab = (shared && !cold) ? shared_ab : alloc_pool(ab_pairs);
    libxsmm_bfloat16 *cp = cold ? (shared ? shared_ab : alloc_pool(cold_pairs)) : NULL;
    libxsmm_bfloat16 *C = (libxsmm_bfloat16 *)libxsmm_aligned_malloc(c_tiles * bm * bn * sizeof(libxsmm_bfloat16), 2097152);
    memset(C, 0, c_tiles * bm * bn * sizeof(libxsmm_bfloat16));
    long j = (shared && !cold) ? (long)tid * ab_pairs / T : 0;  // stagger threads over a shared pool
    long jc = shared ? (long)tid * cold_pairs / std::max(1, T) : 0, n_call = 0;
    libxsmm_gemm_param p;
    long brc = brcount;
    p.op.tertiary = &brc;
    auto sweep = [&]() {
      for (long r = 0; r < rounds; r++) {
        for (long c = 0; c < c_tiles; c++) {
          libxsmm_bfloat16 *ct = C + c * bm * bn;
          if (r == 0 && !no_c_read) memset(ct, 0, bm * bn * sizeof(libxsmm_bfloat16));
          if (cold && (n_call++ % cold_every) == 0) {
            p.a.primary = cp + (2 * jc) * panel;
            p.b.primary = cp + (2 * jc + 1) * panel;
            if (++jc == cold_pairs) jc = 0;
          } else {
            p.a.primary = ab + (2 * j) * panel;
            p.b.primary = ab + (b_fixed ? 1 : 2 * j + 1) * panel;
            if (++j == ab_pairs) j = 0;
          }
          p.c.primary = ct;
          brgemm(&p);
        }
      }
    };
    int fd = open_cycles_counter();
    if (tilecfg) tilecfg(NULL);
    for (long s = 0; s < wsweeps; s++) sweep();
#pragma omp barrier
    if (fd >= 0) { ioctl(fd, PERF_EVENT_IOC_RESET, 0); ioctl(fd, PERF_EVENT_IOC_ENABLE, 0); }
    double t0 = omp_get_wtime();
    for (long s = 0; s < sweeps; s++) sweep();
    double t1 = omp_get_wtime();
    if (fd >= 0) ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);
    if (tilerel) tilerel(NULL);
    uint64_t cyc = 0;
    if (fd >= 0 && read(fd, &cyc, sizeof(cyc)) != sizeof(cyc)) cyc = 0;
    if (fd >= 0) close(fd);
    t_core[tid] = t1 - t0;
    cyc_core[tid] = (double)cyc;
    if (!(shared && !cold)) libxsmm_free(ab);
    if (cold && !shared) libxsmm_free(cp);
    libxsmm_free(C);
  }
  const double n_calls = (double)sweeps * per_sweep;
  const double flops_call = 2.0 * bm * bn * bk * brcount;
  double fpc = 0, ghz = 0, tmax = 0;
  for (int t = 0; t < T; t++) {
    fpc += cyc_core[t] > 0 ? flops_call * n_calls / cyc_core[t] : 0;
    ghz += cyc_core[t] / t_core[t] / 1e9;
    tmax = std::max(tmax, t_core[t]);
  }
  printf("RESULT threads=%d brcount=%ld rounds=%ld ab_pool_KB=%ld c_KB=%ld shared=%d no_c_read=%d cold_pool_MB=%ld cold_every=%ld calls/thr=%.0f "
         "F/c=%.1f cyc/call=%.0f GHz=%.3f GFLOPS=%.0f\n",
         T, brcount, rounds, ab_pairs * 2 * panel * 2 / 1024, c_tiles * bm * bn * 2 / 1024, shared, no_c_read ? 1 : 0,
         cold_pairs * 2 * panel * 2 / 1048576, cold ? cold_every : 0,
         n_calls, fpc / T, flops_call / (fpc / T), ghz / T, flops_call * n_calls * T / tmax / 1e9);
  if (shared) libxsmm_free(shared_ab);
  return 0;
}
