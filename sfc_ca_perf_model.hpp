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

/*
 * Sharer-aware analytical performance model for SFC-CA GEMM.
 *
 * Extends the BRGEMM-granular roofline of the paper (Sec. III-B,
 * t_i = max(G*gamma, beta*S_i)) and of roofline_predictor.c as follows:
 *  - The exact thread decomposition is obtained by replaying the production
 *    schedule: the (coarsened) Gilbert SFC map of sfc_ca_gemm.hpp and the
 *    OpenMP static block partition of the Mb*Nb*K_layers task space.
 *  - For every A/B panel the number of threads that read it (its sharers) is
 *    counted; the panel load uses the per-core bandwidth beta(sharers).
 *  - A/B/C reuse is tracked by a per-core LRU cache (or infinite cache).
 *  - Compute rate = MACs/cycle/core * efficiency (optionally a function of the BRGEMM brcount).
 */

#ifndef SFC_CA_PERF_MODEL_HPP
#define SFC_CA_PERF_MODEL_HPP

#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <limits>
#include <list>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "sfc_utils.h"

namespace sfc_model {

enum class OmpSched { Balanced /* libgomp */, Greedy /* libomp/icx */ };

// Log2-linear interpolation between the given points, clamped at the ends.
inline double interp_log2d(const std::map<long, double> &m, double x) {
  if (x < 1) x = 1;
  auto hi = m.lower_bound((long)std::ceil(x));
  if (hi == m.end()) return std::prev(hi)->second;
  if ((double)hi->first == x || hi == m.begin()) return hi->second;
  auto lo = std::prev(hi);
  double f = (std::log2(x) - std::log2((double)lo->first)) /
             (std::log2((double)hi->first) - std::log2((double)lo->first));
  return lo->second + f * (hi->second - lo->second);
}
inline double interp_log2(const std::map<long, double> &m, long x) { return interp_log2d(m, (double)x); }

struct Platform {
  long threads = 64;
  // Per-core B/cycle for loading a panel concurrently read by s cores.
  std::map<long, double> bw_by_sharers;
  double c_bw = 0.0;                 // per-core B/cycle for C traffic, <=0 -> bw(1)
  bool overlap_c_writes = false;     // final C write-backs hidden behind compute (evictions/reduction still counted)
  // >= 0: per core time = max(compute + overlap_mem * memory, memory) over A/B loads and C re-reads
  // (0 = memory fully hidden across BRGEMMs, 1 = serialized); < 0: per-BRGEMM max(compute, memory).
  double overlap_mem = -1.0;
  double macs_per_cycle = 1024.0;    // per core (BF16)
  double efficiency = 1.0;           // achieved fraction of MAC peak in BRGEMM
  std::map<long, double> eff_by_brcount;  // fraction of MAC peak per BRGEMM call size; overrides efficiency
  double freq_ghz = 0.0;             // only for reporting
  double l2_bytes = 2.0 * 1024 * 1024; // <=0 -> infinite fast memory
  // Shared LLC (0 = not modeled): L2 re-misses within a K round and C re-reads hit it when the
  // group's per-round working set (C + A/B round slices) fits.
  double llc_bytes = 0.0;
  double llc_bw = 0.0;               // per-core B/cycle for LLC hits
  // First-touch sourcing (needs the LLC): per (C group, K round) only the core(s) reading a panel slice first
  // (task index within the round <= earliest + first_touch_window) load it from memory, at bw(number of such
  // cores); later readers hit the LLC at llc_bw_sh(sharers). < 0: every core loads its slices at bw(sharers).
  long first_touch_window = -1;
  std::map<long, double> llc_bw_by_sharers;  // per-core B/cycle of LLC-sourced first loads; empty -> llc_bw
  double overlap_llc = -1.0;         // overlap_mem alpha for LLC-sourced loads; < 0 -> overlap_mem
  // Concurrency-aware memory loads (with overlap_mem >= 0): a core's memory-sourced bytes stream at mem_bw_conc(n)
  // and cost mem_exp_conc(n) exposed B/cycle, n = cores loading from memory at that time (time-binned simulation).
  std::map<long, double> mem_bw_by_conc, mem_exp_by_conc;
  OmpSched sched = OmpSched::Balanced;

  double bw(long s) const { return interp_log2(bw_by_sharers, s); }
  double llcbw(long s) const { return llc_bw_by_sharers.empty() ? llc_bw : interp_log2(llc_bw_by_sharers, s); }
  double alpha_llc() const { return overlap_llc >= 0 ? overlap_llc : overlap_mem; }
  bool conc() const { return !mem_bw_by_conc.empty() && !mem_exp_by_conc.empty() && overlap_mem >= 0; }
  double eff(long brc) const { return eff_by_brcount.empty() ? efficiency : interp_log2(eff_by_brcount, brc); }
  double cbw() const { return (c_bw > 0.0) ? c_bw : bw(1); }
  double peak_flops_per_cycle() const { return 2.0 * macs_per_cycle * (double)threads; }
};

struct Problem {
  long M, N, K, bm, bn, bk;
  double in_bytes = 2.0;   // BF16 A/B
  double out_bytes = 2.0;  // BF16 C
};

struct Config {
  long K_layers = 1, m_step = 1, n_step = 1, kbf = 1, c_group = 0;
};

struct Result {
  Config cfg;
  bool valid = false;
  std::string reason;
  long brcount = 0, k_rounds = 0;
  double threads_per_layer = 0;

  double total_cycles = 0, gemm_cycles = 0, red_cycles = 0;
  double flops_per_cycle = 0, pct_peak = 0;

  // Topology of the decomposition (copied from the Footprint)
  std::string patches, grid;
  double a_sh_avg = 0, b_sh_avg = 0;
  long a_sh_min = 0, a_sh_max = 0, b_sh_min = 0, b_sh_max = 0;
  long tasks_min = 0, tasks_max = 0;

  // Critical (slowest GEMM-phase) thread breakdown
  long crit_thread = -1;
  double crit_compute = 0, crit_stall = 0, crit_c = 0;
  double crit_a_bytes = 0, crit_b_bytes = 0, crit_a_bw = 0, crit_b_bw = 0;
};

// Fine SFC index -> (im, in), identical to sfc_ca_gemm_fill_sfc_index_map().
inline std::vector<uint32_t> build_sfc_map(long Mb, long Nb, long m_step, long n_step) {
  long Mbc = Mb / m_step, Nbc = Nb / n_step;
  std::vector<uint32_t> map(2 * (size_t)Mb * (size_t)Nb, 0);
  for (long i = 0; i < Mbc * Nbc; i++) {
    int m_id, n_id;
    gilbert_d2xy(&m_id, &n_id, (int)i, (int)Mbc, (int)Nbc);
    for (long ms = 0; ms < m_step; ms++) {
      for (long ns = 0; ns < n_step; ns++) {
        size_t fi = (size_t)(i * m_step * n_step + ms * n_step + ns);
        map[2 * fi + 0] = (uint32_t)(m_id * m_step + ms);
        map[2 * fi + 1] = (uint32_t)(n_id * n_step + ns);
      }
    }
  }
  return map;
}

// Iteration range [lo, hi) of thread t under "#pragma omp for schedule(static)".
inline void static_chunk(long n, long T, long t, OmpSched s, long &lo, long &hi) {
  if (s == OmpSched::Balanced) {
    long q = n / T, r = n % T;
    lo = (t < r) ? t * (q + 1) : r * (q + 1) + (t - r) * q;
    hi = lo + ((t < r) ? q + 1 : q);
  } else if (n < T) {
    lo = std::min(t, n);
    hi = (t < n) ? t + 1 : n;
  } else {
    long ch = (n + T - 1) / T;
    lo = std::min(n, t * ch);
    hi = std::min(n, lo + ch);
  }
}

class LruCache {
 public:
  explicit LruCache(double cap) : cap_(cap > 0 ? cap : std::numeric_limits<double>::infinity()) {}
  void clear() { lst_.clear(); idx_.clear(); used_ = 0; }
  // Returns true on hit; on miss inserts the object as MRU and evicts LRU objects.
  bool access(uint64_t key, double sz) {
    auto it = idx_.find(key);
    if (it != idx_.end()) {
      lst_.splice(lst_.begin(), lst_, it->second);
      return true;
    }
    lst_.emplace_front(key, sz);
    idx_[key] = lst_.begin();
    used_ += sz;
    while (used_ > cap_ && lst_.size() > 1) {
      used_ -= lst_.back().second;
      idx_.erase(lst_.back().first);
      lst_.pop_back();
    }
    return false;
  }
 private:
  double cap_, used_ = 0;
  std::list<std::pair<uint64_t, double>> lst_;
  std::unordered_map<uint64_t, std::list<std::pair<uint64_t, double>>::iterator> idx_;
};

// Key layout: type(2) | round(10) | layer(12) | im(20) | in(20)
inline uint64_t cache_key(uint64_t type, uint64_t round, uint64_t layer, uint64_t im, uint64_t in) {
  return (type << 62) | (round << 52) | (layer << 40) | (im << 20) | in;
}

// One BRGEMM task of a core: C tile (layer, im, in) and the sharer counts of its A/B panels.
struct Task {
  uint32_t layer, im, in;
  uint32_t sh_a, sh_b;
};

// Exact A/B/C partition owned by one core.
struct CorePartition {
  long lo = 0, hi = 0;           // SFC task range [lo, hi) of the GEMM loop
  std::vector<Task> tasks;       // C partition, in execution order
  long n_a = 0, n_b = 0;         // distinct A panels (layer, im) / B panels (layer, in)
  long layer_lo = 0, layer_hi = -1;
  long im_lo = 0, im_hi = -1, in_lo = 0, in_hi = -1;  // bounding box of the C tiles
  bool rect = false;             // owns a full contiguous n_a x n_b rectangle within one layer
  long red_lo = 0, red_hi = 0;   // tile range [red_lo, red_hi) of the C reduction loop
  std::vector<long> seg_end;     // end index into tasks of each C group (one segment without grouping)
};

// SFC footprint of a (K_layers, m_step, n_step, c_group) decomposition; independent of kbf.
struct Footprint {
  long K_layers = 1, m_step = 1, n_step = 1, Mb = 0, Nb = 0, c_group = 0;
  std::vector<CorePartition> cores;
  std::vector<uint32_t> sh_a, sh_b;  // sharers of A panel (layer*Mb+im) / B panel (layer*Nb+in)
  std::vector<long> g_tiles, g_na, g_nb;  // per C group: tasks and distinct A/B panels
  std::map<std::pair<long, long>, long> shapes;  // (rows, cols) -> number of cores
  bool all_rect = true;
  long tasks_min = 0, tasks_max = 0;
  std::string patches, grid;
};

inline Footprint build_footprint(long Mb, long Nb, long K_layers, long m_step, long n_step,
                                 const Platform &hw, const std::vector<uint32_t> &sfc_map, long c_group = 0,
                                 long domains = 1) {
  Footprint fp;
  fp.K_layers = K_layers; fp.m_step = m_step; fp.n_step = n_step; fp.Mb = Mb; fp.Nb = Nb; fp.c_group = c_group;
  const long T = hw.threads, tiles = Mb * Nb, n_tasks = tiles * K_layers;
  const long G = (c_group > 0) ? c_group : n_tasks;
  fp.cores.resize(T);
  fp.sh_a.assign((size_t)K_layers * Mb, 0);
  fp.sh_b.assign((size_t)K_layers * Nb, 0);
  std::vector<int> lastA(fp.sh_a.size(), -1), lastB(fp.sh_b.size(), -1);
  // Per-group sharers (cores reading a panel within the same group) set the concurrent-load bandwidth.
  std::vector<uint32_t> gshA(fp.sh_a.size(), 0), gshB(fp.sh_b.size(), 0);
  std::vector<long> gA(fp.sh_a.size(), -1), gB(fp.sh_b.size(), -1);
  std::vector<int> gLastA(fp.sh_a.size(), -1), gLastB(fp.sh_b.size(), -1);
  fp.tasks_min = std::numeric_limits<long>::max();

  for (long t = 0; t < T; t++) {
    CorePartition &cp = fp.cores[t];
    static_chunk(tiles, T, t, hw.sched, cp.red_lo, cp.red_hi);
    cp.im_lo = cp.in_lo = std::numeric_limits<long>::max();
    cp.layer_lo = std::numeric_limits<long>::max();
    if (c_group <= 0) static_chunk(n_tasks, T, t, hw.sched, cp.lo, cp.hi);
  }
  for (long g0 = 0, gi = 0; g0 < n_tasks; g0 += G, gi++) {
    const long g1 = std::min(g0 + G, n_tasks);
    long na = 0, nb = 0;
    for (long t = 0; t < T; t++) {
      CorePartition &cp = fp.cores[t];
      long lo, hi;
      static_chunk(g1 - g0, T, t, hw.sched, lo, hi);
      // SFC_CA_GEMM_DOMAINS: team d of threads computes SFC band d for all layers, [layer][tile], balanced split.
      long b_lo = 0, b_len = tiles;
      if (domains > 1 && c_group <= 0) {
        const long D = domains, d = t * D / T, t_lo = (d * T + D - 1) / D, t_hi = ((d + 1) * T + D - 1) / D;
        b_lo = d * tiles / D;
        b_len = (d + 1) * tiles / D - b_lo;
        const long n = b_len * K_layers, nt = t_hi - t_lo, lt = t - t_lo, q = n / nt, r = n % nt;
        lo = lt * q + std::min(lt, r);
        hi = lo + q + (lt < r ? 1 : 0);
      }
      for (long ii = g0 + lo; ii < g0 + hi; ii++) {
        const long i = (domains > 1 && c_group <= 0) ? (ii / b_len) * tiles + b_lo + ii % b_len : ii;
        long l = i / tiles, f = i % tiles;
        uint32_t im = sfc_map[2 * f], in = sfc_map[2 * f + 1];
        size_t ka = (size_t)(l * Mb + im), kb = (size_t)(l * Nb + in);
        if (lastA[ka] != t) { lastA[ka] = (int)t; fp.sh_a[ka]++; cp.n_a++; }
        if (lastB[kb] != t) { lastB[kb] = (int)t; fp.sh_b[kb]++; cp.n_b++; }
        if (gA[ka] != gi) { gA[ka] = gi; gshA[ka] = 0; gLastA[ka] = -1; na++; }
        if (gB[kb] != gi) { gB[kb] = gi; gshB[kb] = 0; gLastB[kb] = -1; nb++; }
        if (gLastA[ka] != t) { gLastA[ka] = (int)t; gshA[ka]++; }
        if (gLastB[kb] != t) { gLastB[kb] = (int)t; gshB[kb]++; }
        cp.tasks.push_back(Task{(uint32_t)l, im, in, 0, 0});
        cp.im_lo = std::min(cp.im_lo, (long)im); cp.im_hi = std::max(cp.im_hi, (long)im);
        cp.in_lo = std::min(cp.in_lo, (long)in); cp.in_hi = std::max(cp.in_hi, (long)in);
        cp.layer_lo = std::min(cp.layer_lo, l); cp.layer_hi = std::max(cp.layer_hi, l);
      }
      cp.seg_end.push_back((long)cp.tasks.size());
    }
    // Group sharer counts are final only after all cores of the group were visited.
    for (long t = 0; t < T; t++) {
      CorePartition &cp = fp.cores[t];
      const long s0 = cp.seg_end.size() > 1 ? cp.seg_end[cp.seg_end.size() - 2] : 0;
      for (long k = s0; k < cp.seg_end.back(); k++) {
        Task &tk = cp.tasks[k];
        tk.sh_a = gshA[(size_t)tk.layer * Mb + tk.im];
        tk.sh_b = gshB[(size_t)tk.layer * Nb + tk.in];
      }
    }
    fp.g_tiles.push_back(g1 - g0);
    fp.g_na.push_back(na);
    fp.g_nb.push_back(nb);
  }
  for (long t = 0; t < T; t++) {
    CorePartition &cp = fp.cores[t];
    const long nt = (long)cp.tasks.size();
    fp.tasks_min = std::min(fp.tasks_min, nt);
    fp.tasks_max = std::max(fp.tasks_max, nt);
    if (nt <= 0) continue;
    cp.rect = c_group <= 0 && cp.layer_lo == cp.layer_hi && cp.n_a * cp.n_b == nt &&
              cp.im_hi - cp.im_lo + 1 == cp.n_a && cp.in_hi - cp.in_lo + 1 == cp.n_b;
    fp.all_rect = fp.all_rect && cp.rect;
    fp.shapes[{cp.n_a, cp.n_b}]++;
  }

  std::vector<std::pair<long, std::pair<long, long>>> by_count;
  for (auto &kv : fp.shapes) by_count.push_back({kv.second, kv.first});
  std::sort(by_count.rbegin(), by_count.rend());
  for (size_t i = 0; i < by_count.size() && i < 2; i++) {
    fp.patches += (i ? "/" : "") + std::to_string(by_count[i].second.first) + "x" +
                  std::to_string(by_count[i].second.second);
  }
  if (by_count.size() > 2) fp.patches += "/..";
  if (!fp.all_rect) fp.patches += "*";
  if (fp.all_rect && fp.shapes.size() == 1) {
    fp.grid = std::to_string(K_layers) + "x" + std::to_string(Mb / by_count[0].second.first) + "x" +
              std::to_string(Nb / by_count[0].second.second);
  } else {
    fp.grid = fp.all_rect ? "rect-mixed" : "irregular";
  }
  return fp;
}

inline Result evaluate(const Problem &p, const Platform &hw, const Footprint &fp, long kbf) {
  Result r;
  r.cfg = Config{fp.K_layers, fp.m_step, fp.n_step, kbf, fp.c_group};
  const long Kb = p.K / p.bk, c = fp.K_layers;

  if (c < 1 || c > Kb) { r.reason = "invalid K_layers"; return r; }
  const long Kb_per_layer = (Kb + c - 1) / c;
  const long Kb_last_layer = Kb - (c - 1) * Kb_per_layer;
  if (Kb_last_layer <= 0) { r.reason = "empty last K-layer"; return r; }
  // kbf > Kb_per_layer is legal in the code and behaves like kbf == Kb_per_layer (brcount = 1).
  if (kbf < 1) { r.reason = "invalid kbf"; return r; }

  const long brcount = (Kb_per_layer + kbf - 1) / kbf;
  const long rounds = (Kb_per_layer + brcount - 1) / brcount;
  if (rounds >= (1L << 10)) { r.reason = "too many K rounds for cache keys"; return r; }
  if (fp.c_group > 0 && rounds == 1) { r.reason = "C grouping needs more than one K round"; return r; }
  r.brcount = brcount;
  r.k_rounds = rounds;
  r.threads_per_layer = (double)hw.threads / (double)c;

  r.patches = fp.patches;
  r.grid = fp.grid;
  r.tasks_min = fp.tasks_min;
  r.tasks_max = fp.tasks_max;
  auto sh_stats = [](const std::vector<uint32_t> &v, double &avg, long &mn, long &mx) {
    double s = 0; long n = 0; mn = std::numeric_limits<long>::max(); mx = 0;
    for (uint32_t x : v) if (x > 0) { s += x; n++; mn = std::min(mn, (long)x); mx = std::max(mx, (long)x); }
    avg = n ? s / n : 0;
    if (!n) mn = 0;
  };
  sh_stats(fp.sh_a, r.a_sh_avg, r.a_sh_min, r.a_sh_max);
  sh_stats(fp.sh_b, r.b_sh_avg, r.b_sh_min, r.b_sh_max);

  const double a_unit_bytes = (double)p.bm * p.bk * p.in_bytes;   // per K-block of an A panel
  const double b_unit_bytes = (double)p.bn * p.bk * p.in_bytes;
  const double c_tile_bytes = (double)p.bm * p.bn * p.out_bytes;
  // Per-K-block compute cycles of a BRGEMM call with brc blocks.
  std::vector<double> unit_compute_of(brcount + 1);
  for (long b = 1; b <= brcount; b++)
    unit_compute_of[b] = (double)p.bm * p.bn * p.bk / (hw.macs_per_cycle * hw.eff(b));
  const double cbw = hw.cbw();

  // Per-core bandwidth lookup by sharer count, cached for the sharer values that occur.
  long max_sh = 1;
  for (uint32_t x : fp.sh_a) max_sh = std::max(max_sh, (long)x);
  for (uint32_t x : fp.sh_b) max_sh = std::max(max_sh, (long)x);
  std::vector<double> bw_of(max_sh + 1);
  for (long s = 0; s <= max_sh; s++) bw_of[s] = hw.bw(s);

  LruCache cache(hw.l2_bytes);
  const bool llc = hw.llc_bytes > 0 && hw.llc_bw > 0;
  // A group's per-round working set: its C tiles plus the current round slices of its A/B panels.
  std::vector<char> g_fits(fp.g_tiles.size(), 0);
  std::vector<double> g_hit(fp.g_tiles.size(), 0.0);  // LLC hit fraction of later readers (first touch)
  for (size_t g = 0; g < fp.g_tiles.size(); g++) {
    const double ws = (double)fp.g_tiles[g] * c_tile_bytes +
                      (double)brcount * (fp.g_na[g] * a_unit_bytes + fp.g_nb[g] * b_unit_bytes);
    g_fits[g] = llc && ws <= hw.llc_bytes;
    g_hit[g] = llc ? std::min(1.0, hw.llc_bytes / ws) : 0.0;
  }
  std::vector<long> stampA((size_t)c * fp.Mb), stampB((size_t)c * fp.Nb);

  // First touch: per group, the earliest task index (within the group segment) at which any core reads each
  // A/B panel, and how many cores read it within first_touch_window tasks of that.
  const bool ft = hw.first_touch_window >= 0 && llc;
  const size_t n_grp = fp.g_tiles.size();
  std::vector<std::vector<long>> ftA, ftB;
  std::vector<std::vector<uint32_t>> ftA_n, ftB_n;
  if (ft) {
    const long none = std::numeric_limits<long>::max();
    ftA.assign(n_grp, std::vector<long>((size_t)c * fp.Mb, none));
    ftB.assign(n_grp, std::vector<long>((size_t)c * fp.Nb, none));
    ftA_n.assign(n_grp, std::vector<uint32_t>((size_t)c * fp.Mb, 0));
    ftB_n.assign(n_grp, std::vector<uint32_t>((size_t)c * fp.Nb, 0));
    std::vector<long> seenA((size_t)c * fp.Mb, -1), seenB((size_t)c * fp.Nb, -1);
    for (int pass = 0; pass < 2; pass++) {
      std::fill(seenA.begin(), seenA.end(), -1);
      std::fill(seenB.begin(), seenB.end(), -1);
      for (long t = 0; t < (long)fp.cores.size(); t++) {
        const CorePartition &cp = fp.cores[t];
        long s0 = 0;
        for (size_t g = 0; g < cp.seg_end.size(); s0 = cp.seg_end[g], g++) {
          const long key = t * (long)n_grp + (long)g;
          for (long k = s0; k < cp.seg_end[g]; k++) {
            const Task &tk = cp.tasks[k];
            const size_t pa = (size_t)tk.layer * fp.Mb + tk.im, pb = (size_t)tk.layer * fp.Nb + tk.in;
            const long j = k - s0;
            if (seenA[pa] != key) {
              seenA[pa] = key;
              if (pass == 0) ftA[g][pa] = std::min(ftA[g][pa], j);
              else if (j <= ftA[g][pa] + hw.first_touch_window) ftA_n[g][pa]++;
            }
            if (seenB[pb] != key) {
              seenB[pb] = key;
              if (pass == 0) ftB[g][pb] = std::min(ftB[g][pb], j);
              else if (j <= ftB[g][pb] + hw.first_touch_window) ftB_n[g][pb]++;
            }
          }
        }
      }
    }
  }
  double gemm_max = -1;
  // Concurrency mode: per core, the sequence of (compute, memory-sourced bytes, LLC-sourced cycles) per BRGEMM.
  struct Step { float comp, mem_b, llc_cyc; };
  const bool conc = hw.conc();
  const size_t P = fp.cores.size();
  std::vector<std::vector<Step>> steps(conc ? P : 0);
  std::vector<double> c_mem_cyc(conc ? P : 0), c_llc_cyc(conc ? P : 0), core_a_b(conc ? P : 0), core_b_b(conc ? P : 0);
  for (long t = 0; t < (long)fp.cores.size(); t++) {
    const CorePartition &cp = fp.cores[t];
    const long nt = (long)cp.tasks.size();
    if (nt == 0) continue;

    // Replay the core's tasks in execution order (groups, then K rounds) through its private cache.
    // An L2 miss on a panel slice this core already loaded in the same (group, round) phase is an LLC
    // hit if the group fits; the first load of the phase comes from memory at the sharer bandwidth.
    cache.clear();
    std::fill(stampA.begin(), stampA.end(), -1);
    std::fill(stampB.begin(), stampB.end(), -1);
    double comp = 0, stall = 0, cyc = 0, mem_sum = 0, mem_llc = 0, a_bytes = 0, b_bytes = 0, a_cyc = 0, b_cyc = 0;
    long c_rereads = 0, c_rereads_llc = 0;
    long s0 = 0;
    for (size_t g = 0; g < cp.seg_end.size(); s0 = cp.seg_end[g], g++) {
      const long s1 = cp.seg_end[g];
      const bool fits = g_fits[g];
      for (long rd = 0; rd < rounds; rd++) {
        const long i_k = rd * brcount, phase = (long)g * rounds + rd;
        for (long k = s0; k < s1; k++) {
          const Task &tk = cp.tasks[k];
          long kb_l = ((long)tk.layer == c - 1) ? Kb_last_layer : Kb_per_layer;
          long brc = std::max(0L, std::min(brcount, kb_l - i_k));
          if (brc == 0) continue;
          const double unit_compute = unit_compute_of[brc];
          const size_t pa = (size_t)tk.layer * fp.Mb + tk.im, pb = (size_t)tk.layer * fp.Nb + tk.in;
          bool missA = !cache.access(cache_key(0, rd, tk.layer, tk.im, 0), a_unit_bytes * brc);
          bool missB = !cache.access(cache_key(1, rd, tk.layer, 0, tk.in), b_unit_bytes * brc);
          bool missC = !cache.access(cache_key(2, 0, tk.layer, tk.im, tk.in), c_tile_bytes);
          double ua = 0.0, ub = 0.0, ul = 0.0, mb = 0.0;
          // Source of a slice load: the core's own re-miss within the phase or a later reader (first touch) -> LLC.
          auto load = [&](double bytes, bool again, long j, long first, uint32_t n_first, uint32_t sh) {
            double u;
            if (again) u = bytes / hw.llc_bw;
            else if (ft && j > first + hw.first_touch_window) {
              const double h = g_hit[g];  // later reader: LLC hit, else (evicted) memory
              u = h * bytes / hw.llcbw(sh);
              if (h < 1.0) {
                ul += u;
                if (conc) { mb += (1.0 - h) * bytes; return u; }
                return u + (1.0 - h) * bytes / bw_of[sh];
              }
            }
            else if (conc) { mb += bytes; return 0.0; }
            else return bytes / (ft && fits ? hw.bw(std::max<uint32_t>(1, n_first)) : bw_of[sh]);
            ul += u;
            return u;
          };
          if (missA) {
            ua = load(a_unit_bytes, fits && stampA[pa] == phase, k - s0, ft ? ftA[g][pa] : 0, ft ? ftA_n[g][pa] : 0, tk.sh_a);
            stampA[pa] = phase;
          }
          if (missB) {
            ub = load(b_unit_bytes, fits && stampB[pb] == phase, k - s0, ft ? ftB[g][pb] : 0, ft ? ftB_n[g][pb] : 0, tk.sh_b);
            stampB[pb] = phase;
          }
          double mem = ua + ub;
          if (conc) steps[t].push_back(Step{(float)(brc * unit_compute), (float)(brc * mb), (float)(brc * ul)});
          mem_sum += brc * mem;
          mem_llc += brc * ul;
          cyc += brc * std::max(unit_compute, mem);
          comp += brc * unit_compute;
          stall += brc * std::max(0.0, mem - unit_compute);
          if (missA) { a_bytes += brc * a_unit_bytes; a_cyc += brc * ua; }
          if (missB) { b_bytes += brc * b_unit_bytes; b_cyc += brc * ub; }
          // Round 0 allocates C (zero/BETA_0); a later miss means the partial C was evicted.
          if (rd > 0 && missC) (fits ? c_rereads_llc : c_rereads)++;
        }
      }
    }
    // Final C write-back plus read+write for every C tile evicted between K rounds.
    double c_xfers = (hw.overlap_c_writes ? 0.0 : (double)nt) + 2.0 * c_rereads;
    double c_cyc = c_xfers * c_tile_bytes / cbw + (llc ? 2.0 * c_rereads_llc * c_tile_bytes / hw.llc_bw : 0.0);
    if (conc) {
      c_mem_cyc[t] = c_xfers * c_tile_bytes / cbw;
      c_llc_cyc[t] = llc ? 2.0 * c_rereads_llc * c_tile_bytes / hw.llc_bw : 0.0;
      core_a_b[t] = a_bytes;
      core_b_b[t] = b_bytes;
      continue;
    }
    if (hw.overlap_mem >= 0) {
      const double c_llc = llc ? 2.0 * c_rereads_llc * c_tile_bytes / hw.llc_bw : 0.0;
      const double llc_all = mem_llc + c_llc, mem_all = mem_sum + c_cyc;
      cyc = std::max(comp + hw.overlap_mem * (mem_all - llc_all) + hw.alpha_llc() * llc_all, mem_all);
      stall = cyc - comp;
      c_cyc = 0;
    }
    cyc += c_cyc;
    if (cyc > gemm_max) {
      gemm_max = cyc;
      r.crit_thread = t;
      r.crit_compute = comp;
      r.crit_stall = stall;
      r.crit_c = c_cyc;
      r.crit_a_bytes = a_bytes;
      r.crit_b_bytes = b_bytes;
      r.crit_a_bw = a_cyc > 0 ? a_bytes / a_cyc : 0;
      r.crit_b_bw = b_cyc > 0 ? b_bytes / b_cyc : 0;
    }
  }

  if (conc) {
    // Fixed point over a time-binned count of cores loading from memory: a step's memory bytes stream from its
    // start at mem_bw_conc(n) (n = cores loading in that bin in the previous iteration) and expose
    // bytes / mem_exp_conc(n) cycles; LLC-sourced cycles are exposed with alpha_llc.
    const int NB = 512, ITERS = 10;
    std::vector<double> occ(NB, 1.0), nocc(NB);
    double T_est = 0;
    for (size_t t = 0; t < P; t++) {
      double s = 0;
      for (const Step &st : steps[t]) s += st.comp;
      T_est = std::max(T_est, s);
    }
    std::vector<double> cyc_of(P), comp_of(P), mem_of(P), memb_of(P);
    for (int it = 0; it < ITERS && T_est > 0; it++) {
      std::fill(nocc.begin(), nocc.end(), 0.0);
      const double wbin = T_est / NB;
      double T_new = 0;
      for (size_t t = 0; t < P; t++) {
        double tm = 0, pipe = 0, C = 0, Md = 0, Ml = c_llc_cyc[t], E = 0, B = 0;
        for (const Step &st : steps[t]) {
          if (st.mem_b > 0) {
            // A core's loads stream one after another, so it counts at most once in the concurrency.
            const double ts = std::max(tm, pipe);
            const double n = std::max(1.0, occ[std::min(NB - 1, (int)(ts / wbin))]);
            const double md = st.mem_b / interp_log2d(hw.mem_bw_by_conc, n);
            const double e = st.mem_b / interp_log2d(hw.mem_exp_by_conc, n);
            const int b0 = std::min(NB - 1, (int)(ts / wbin)), b1 = std::min(NB - 1, (int)((ts + md) / wbin));
            for (int b = b0; b <= b1; b++) {
              const double lo = std::max(ts, b * wbin), hi = (b == NB - 1) ? ts + md : std::min(ts + md, (b + 1) * wbin);
              if (hi > lo) nocc[b] += hi - lo;
            }
            pipe = ts + md;
            Md += md; E += e; B += st.mem_b;
            tm += e;
          }
          C += st.comp;
          Ml += st.llc_cyc;
          tm += st.comp + hw.alpha_llc() * st.llc_cyc;
        }
        Md += c_mem_cyc[t];
        const double cyc = std::max(C + E + hw.overlap_mem * c_mem_cyc[t] + hw.alpha_llc() * Ml, Md + Ml);
        cyc_of[t] = cyc; comp_of[t] = C; mem_of[t] = Md; memb_of[t] = B;
        T_new = std::max(T_new, cyc);
      }
      for (int b = 0; b < NB; b++) {
        const double n = nocc[b] / wbin;
        occ[b] = it == 0 ? n : 0.5 * (occ[b] + n);
      }
      T_est = T_new;
    }
    for (size_t t = 0; t < P; t++) {
      if (steps[t].empty() || cyc_of[t] <= gemm_max) continue;
      gemm_max = cyc_of[t];
      r.crit_thread = (long)t;
      r.crit_compute = comp_of[t];
      r.crit_stall = cyc_of[t] - comp_of[t];
      r.crit_c = 0;
      r.crit_a_bytes = core_a_b[t];
      r.crit_b_bytes = core_b_b[t];
      r.crit_a_bw = r.crit_b_bw = mem_of[t] > 0 ? memb_of[t] / mem_of[t] : 0;  // memory-sourced B/cyc
    }
  }

  // Reduction of the K_layers C copies: c reads + 1 write per tile; from/to the LLC when all copies fit.
  double red_max = 0;
  if (c > 1) {
    const bool red_llc = llc && (double)c * p.M * p.N * p.out_bytes <= hw.llc_bytes;
    for (const CorePartition &cp : fp.cores)
      red_max = std::max(red_max, (double)(cp.red_hi - cp.red_lo) * (c + 1) * c_tile_bytes / (red_llc ? hw.llc_bw : cbw));
  }

  r.gemm_cycles = gemm_max;
  r.red_cycles = red_max;
  r.total_cycles = gemm_max + red_max;
  r.flops_per_cycle = 2.0 * (double)p.M * p.N * p.K / r.total_cycles;
  r.pct_peak = 100.0 * r.flops_per_cycle / hw.peak_flops_per_cycle();
  r.valid = true;
  return r;
}

struct SearchSpace {
  long kl_max = 16;
  long step_max = 4;
  long kbf_max = 8;
};

}  // namespace sfc_model

#endif  // SFC_CA_PERF_MODEL_HPP
