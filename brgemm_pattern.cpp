/* brgemm_pattern: the sfc_ca_gemm BRGEMM (32x32x32 BF16, stride batch-reduce, beta=1 on one hot C tile per thread)
 * driven with a GEMM-like A/B miss pattern, to measure how much A/B transfer time is hidden behind compute.
 * Call j of a thread reads A slice a(j) and B slice b(j) (slice = brcount 32x32 blocks, like one K-round panel slice):
 *   KA/PA: the A slice changes every KA calls at phase PA (KA=0: one L2-hot slice); KB/PB likewise for B.
 *   SA:    threads form groups of SA consecutive threads (shifted by SHIFT_A; SHIFT_A=1 straddles the L2 pairs
 *          0-1, 2-3, ...) that read the same A slice sequence; SB/SHIFT_B likewise for B.
 *   ADJ=1: a group's consecutive slices are adjacent in memory (round-major layout); ADJ=0: random order.
 *   STAGGER=1: each group's switch phase is offset by its group index, so groups do not all miss in the same call.
 * Each group walks its own region of the pool, so every new slice is a miss in L2; the pool size picks the source
 * (pool > LLC: DRAM, L2 total < pool < LLC: LLC).
 * Build:  icpx -qopenmp -xHost -O2 -std=c++17 -Ilibxsmm/include brgemm_pattern.cpp -Llibxsmm/lib -Wl,-rpath,./libxsmm/lib -lxsmm -o brgemm_pattern
 * Run:    ./brgemm_pattern brcount calls_per_thread pool_A_MB pool_B_MB   (env KA PA KB PB SA SB SHIFT_A SHIFT_B ADJ)
 * Output: cycles/call averaged over threads (and of the slowest thread), new A/B bytes per call.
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
#include <numeric>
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

static long env_l(const char *n, long d) { const char *v = getenv(n); return v ? atol(v) : d; }

// Slice sequence of one operand for one thread: group region [g*L, g*L+L) of the pool, walked in order or permuted.
struct Walk {
  long k = 0, phase = 0, region = 0, len = 1, pos = 0;
  const std::vector<long> *perm = nullptr;
  long slice(long j) const {
    if (k <= 0) return region;  // hot: always the first slice of the region
    const long n = (j + phase) / k;  // number of switches so far
    const long i = region + (pos + n) % len;
    return perm ? (*perm)[i] : i;
  }
};

int main(int argc, char **argv) {
  const long bm = 32, bn = 32, bk = 32;
  if (argc < 5) {
    fprintf(stderr, "Usage: %s brcount calls_per_thread pool_A_MB pool_B_MB  (env KA PA KB PB SA SB SHIFT_A SHIFT_B ADJ)\n", argv[0]);
    return 1;
  }
  const long brcount = atol(argv[1]), calls = atol(argv[2]);
  const double poolA_mb = atof(argv[3]), poolB_mb = atof(argv[4]);
  const long KA = env_l("KA", 1), PA = env_l("PA", 0), KB = env_l("KB", 0), PB = env_l("PB", 0);
  const long SA = std::max(1L, env_l("SA", 1)), SB = std::max(1L, env_l("SB", 1));
  const long SHA = env_l("SHIFT_A", 0), SHB = env_l("SHIFT_B", 0);
  const bool adj = env_l("ADJ", 1) > 0;
  const bool stagger = env_l("STAGGER", 0) > 0;
  const long warmup = env_l("WARMUP", calls / 4);
  const int T = omp_get_max_threads();
  const long slice_el = brcount * bk * bm;  // elements of one slice (A and B slices have the same size)
  const double slice_b = (double)slice_el * sizeof(libxsmm_bfloat16);
  const long nA = std::max(1L, (long)(poolA_mb * 1048576.0 / slice_b)), nB = std::max(1L, (long)(poolB_mb * 1048576.0 / slice_b));
  const long gA = (T + SHA + SA - 1) / SA + 1, gB = (T + SHB + SB - 1) / SB + 1;  // groups incl. partial ones
  const long LA = std::max(1L, nA / gA), LB = std::max(1L, nB / gB);

  libxsmm_init();
  auto dt = LIBXSMM_DATATYPE_BF16;
  auto l_flags = LIBXSMM_GEMM_VNNI_FLAGS('N', 'N', 'V', 'N') | LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG |
                 LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG;
  auto l_tc_flags = LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG | LIBXSMM_GEMM_VNNI_FLAGS('N', 'N', 'V', 'N');
  auto l_tr_flags = LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG | LIBXSMM_GEMM_VNNI_FLAGS('N', 'N', 'V', 'N');
  auto l_shape = libxsmm_create_gemm_shape(bm, bn, bk, bm, bk, bm, dt, dt, dt, LIBXSMM_DATATYPE_F32);
  auto l_br = libxsmm_create_gemm_batch_reduce_config(LIBXSMM_GEMM_BATCH_REDUCE_STRIDE, bm * bk * sizeof(libxsmm_bfloat16),
                                                      bk * bn * sizeof(libxsmm_bfloat16), brcount);
  libxsmm_gemmfunction brgemm = libxsmm_dispatch_brgemm(l_shape, l_flags, LIBXSMM_GEMM_PREFETCH_NONE, l_br);
  libxsmm_tilecfgfunction tilecfg = libxsmm_dispatch_tilecfg_gemm(l_shape, l_tc_flags);
  libxsmm_tilecfgfunction tilerel = libxsmm_dispatch_tilecfg_gemm(l_shape, l_tr_flags);
  if (!brgemm) { fprintf(stderr, "BRGEMM dispatch failed\n"); return 1; }

  auto alloc = [&](long n) {
    auto *p = (libxsmm_bfloat16 *)libxsmm_aligned_malloc((size_t)n * slice_el * sizeof(libxsmm_bfloat16), 2097152);
#pragma omp parallel for
    for (long i = 0; i < n * slice_el; i++) p[i] = (libxsmm_bfloat16)(0x3f80 ^ (i & 0x7f));
    return p;
  };
  libxsmm_bfloat16 *A = alloc(nA), *B = alloc(nB);
  std::vector<long> permA(nA), permB(nB);
  std::iota(permA.begin(), permA.end(), 0);
  std::iota(permB.begin(), permB.end(), 0);
  uint64_t rs = 12345;
  auto shuffle = [&rs](std::vector<long> &v) {
    for (long i = (long)v.size() - 1; i > 0; i--) {
      rs = rs * 6364136223846793005ULL + 1442695040888963407ULL;
      std::swap(v[i], v[(long)((rs >> 33) % (uint64_t)(i + 1))]);
    }
  };
  shuffle(permA);
  shuffle(permB);

  std::vector<double> cyc(T, 0.0);
#pragma omp parallel
  {
    const int tid = omp_get_thread_num();
    Walk wa, wb;
    wa.k = KA; wa.phase = PA; wa.len = LA; wa.region = ((tid + SHA) / SA) * LA; wa.perm = adj ? nullptr : &permA;
    wb.k = KB; wb.phase = PB; wb.len = LB; wb.region = ((tid + SHB) / SB) * LB; wb.perm = adj ? nullptr : &permB;
    if (stagger && KA > 0) wa.phase += ((tid + SHA) / SA) % KA;
    if (stagger && KB > 0) wb.phase += ((tid + SHB) / SB) % KB;
    auto *C = (libxsmm_bfloat16 *)libxsmm_aligned_malloc(bm * bn * sizeof(libxsmm_bfloat16), 4096);
    memset(C, 0, bm * bn * sizeof(libxsmm_bfloat16));
    libxsmm_gemm_param p;
    long brc = brcount;
    p.op.tertiary = &brc;
    p.c.primary = C;
    auto run = [&](long j0, long j1) {
      for (long j = j0; j < j1; j++) {
        p.a.primary = A + wa.slice(j) * slice_el;
        p.b.primary = B + wb.slice(j) * slice_el;
        brgemm(&p);
      }
    };
    int fd = open_cycles_counter();
    if (tilecfg) tilecfg(NULL);
    run(0, warmup);
    // Continue the walk after the warmup so the timed calls see new slices; restart aligned with the group.
    wa.pos = wa.k > 0 ? (warmup + wa.phase) / wa.k : 0;
    wb.pos = wb.k > 0 ? (warmup + wb.phase) / wb.k : 0;
#pragma omp barrier
    if (fd >= 0) { ioctl(fd, PERF_EVENT_IOC_RESET, 0); ioctl(fd, PERF_EVENT_IOC_ENABLE, 0); }
    run(0, calls);
    if (fd >= 0) ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);
    if (tilerel) tilerel(NULL);
    uint64_t c = 0;
    if (fd >= 0 && read(fd, &c, sizeof(c)) != sizeof(c)) c = 0;
    if (fd >= 0) close(fd);
    cyc[tid] = (double)c;
    libxsmm_free(C);
  }
  double avg = 0, mx = 0;
  for (int t = 0; t < T; t++) { avg += cyc[t]; mx = std::max(mx, cyc[t]); }
  avg /= T;
  const double newA = KA > 0 ? slice_b / KA : 0, newB = KB > 0 ? slice_b / KB : 0;
  printf("RESULT T=%d br=%ld KA=%ld PA=%ld KB=%ld PB=%ld SA=%ld SB=%ld SHIFT_A=%ld SHIFT_B=%ld ADJ=%d STAGGER=%d poolA_MB=%.0f poolB_MB=%.0f "
         "regionA_MB=%.2f regionB_MB=%.2f newA_B/call=%.0f newB_B/call=%.0f cyc/call=%.1f max_cyc/call=%.1f F/c=%.1f\n",
         T, brcount, KA, PA, KB, PB, SA, SB, SHA, SHB, adj ? 1 : 0, stagger ? 1 : 0, poolA_mb, poolB_mb, LA * slice_b / 1048576.0,
         LB * slice_b / 1048576.0, newA, newB, avg / calls, mx / calls, 2.0 * bm * bn * bk * brcount * calls / avg);
  libxsmm_free(A);
  libxsmm_free(B);
  return 0;
}
