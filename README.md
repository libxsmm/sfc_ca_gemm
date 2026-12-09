# SFC Communication-Avoiding GEMM

A minimal, standalone implementation of space-filling curve (SFC) based communication-avoiding (CA) GEMM. For more details, refer to the associated [paper](https://arxiv.org/abs/2601.16294).

## Dependencies

- **LIBXSMM** (https://github.com/libxsmm/libxsmm)
- OpenMP (for parallel execution)
- C++14 compatible compiler (gcc, clang, icc, or icx)

## Quick Start (Recommended)

Use the provided script to automatically download and build LIBXSMM:

```bash
# Download and build LIBXSMM (one-time setup)
./prepare_libxsmm.sh

# Build the benchmark
make

# Run a test
./sfc_ca_gemm
```

## Building with Different Compilers

The Makefile supports multiple compilers via the `SFC_CA_GEMM_COMPILER` environment variable:

### GCC (default)
```bash
make
# or explicitly:
SFC_CA_GEMM_COMPILER=gcc make
```

### Clang
```bash
SFC_CA_GEMM_COMPILER=clang make
```

### Intel oneAPI Compiler (icx)
```bash
SFC_CA_GEMM_COMPILER=icx make
```

## Manual Build (if LIBXSMM is already installed)

If you have LIBXSMM installed elsewhere:

```bash
# Set LIBXSMM_ROOT to your installation
export LIBXSMM_ROOT=/path/to/libxsmm
make
```

## Usage

```bash
./sfc_ca_gemm <M> <N> <K> <bm> <bn> <bk> [kbf] [K_layers] [n_layers] [n_iters] [check] [dtype]
```

### Parameters

- `M, N, K`: Matrix dimensions (C = A × B, where A is M×K, B is K×N, C is M×N)
- `bm, bn, bk`: Block sizes for A/B/C tiling
- `kbf`: (optional) K-blocking factor
- `K_layers`: (optional) Replication factor for 2.5D and 3D GEMM configs (default: 1)
- `n_layers`: (optional) Number of GEMM layers to execute (default: 1, use -1 for auto-sizing to ~5GB)
- `n_iters`: (optional) Number of benchmark iterations (default: 1)
- `check`: (optional) Enable correctness checking (0=off, 1=on, default: 0)
- `dtype`: (optional) Data type - "BF16" (default), "BF8", or "FP32"

## Output
The benchmark reports:
- **GFLOPS achieved** - Floating point operations per second
- **Execution time** - Time per iteration in milliseconds
- **Memory footprint** - Effective model size and total GEMM size in GB
- **Bandwidth utilization** - Effective memory bandwidth for matrix A in GB/s
- **MEASURE line** - Summary with all configuration parameters for easy parsing

## BKM: round-major layout + C grouping (large C)

Extended argument list: `... [dtype] [m_step] [n_step] [unblocked_bc] [use_nts]`.

`./bkm_sfc_ca_gemm.sh M N K [n_iters] [cores]` applies the rules below (BF16, K_layers=1): it picks kbf and
enables C grouping from the LLC size (`getconf LEVEL3_CACHE_SIZE`, or `LLC_MB`). `KBF` / `C_GROUP` override.

### Run setup

```bash
SFC_CA_GEMM_COMPILER=icx make sfc_ca_gemm
export OMP_NUM_THREADS=<cores> KMP_AFFINITY=granularity=fine,compact,1,0
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
export SFC_CA_GEMM_ROUND_MAJOR=1   # A/B stored per K round; needs brcount | Kb/K_layers (power-of-2 kbf)
export SFC_CA_GEMM_PF_C=1          # prefetch the next task's C tile; larger distances are slower
export SFC_CA_GEMM_FLOPS_PER_CYCLE=<peak FLOPs/cycle/core>   # % of peak uses the measured core clock
numactl --interleave=<nodes of the cores> -C 0-<cores-1> ./sfc_ca_gemm M N K 32 32 32 <kbf> <K_layers> -1 <iters> 0 BF16 1 1
```

With SNC, interleave over all NUMA nodes of the used cores (GNR SNC3 socket 0: `--interleave=0,1,2`);
`-m 0` binds to one SNC domain and costs ~30% at 8k^3.

Compare against the steady-state frequency: run the GEMM for a few minutes and use the `Measured freq` line.

### Choosing kbf / K_layers

- Pick kbf so that brcount = K/32/(K_layers*kbf) is about 32-64 (BRGEMM efficiency drops below 16).
- K <= 2048: kbf=1 (a single K round, C is never re-read).
- K_layers=1 is usually best. The extra C copies and the final reduction cost more than 2.5D saves when the
  GEMM phase is already near compute-bound.
- m_step/n_step have little effect (within ~0.5%).

### C grouping (`SFC_CA_GEMM_C_GROUP`)

With kbf > 1, vanilla SFC-CA walks every thread's whole C patch in each K round. If C does not fit the LLC,
each C tile is read back from DRAM in every round, and C prefetching cannot hide that traffic.
`SFC_CA_GEMM_C_GROUP=G` runs all K rounds on G consecutive SFC tasks with all threads, then a barrier, then
the next group. Each group is an aligned SFC sub-square, partitioned among the threads as in vanilla SFC-CA.

- Enable when `M*N*sizeof(C)*K_layers > ~0.7 * LLC` and there is more than one K round.
- G: choose so that `G*bm*bn*sizeof(C)` is about LLC/4 (e.g. 32768-65536 tiles of 32x32 BF16).
  Much smaller groups (16384) are slower.
- With grouping the best kbf is often 2x the vanilla one.
- Keep the barrier (`SFC_CA_GEMM_C_GROUP_BARRIER=0` is for experiments only).
  Without it threads drift across groups, and performance falls below vanilla.
- K_layers > 1: correct, but layers are processed one after another. `SFC_CA_GEMM_C_GROUP_LAYERED=1` takes
  G/K_layers tiles from every layer per group, so the thread teams still split K; it did not beat
  K_layers=1 in our runs.
- Applies to `run_gemm` only; the lock-based reduction (`SFC_CA_GEMM_REDUCTION=locks`) ignores it.
- Trade-off: each group re-reads its A/B panels, so A/B traffic grows by about sqrt(#groups). This only
  pays off when C would otherwise round-trip DRAM every K round.
- Expected effect: no change while C fits the LLC; once C exceeds it, grouping recovers the throughput
  that vanilla loses to C round trips (close to a run that skips the C read-back entirely).

## Thread domains (`SFC_CA_GEMM_DOMAINS`, `SFC_CA_GEMM_BIND_DOMAINS`)

By default the `Mb*Nb*K_layers` task space is ordered layer-major and split statically over all threads, so with
K_layers > 1 whole K-layers land on contiguous thread ranges. `SFC_CA_GEMM_DOMAINS=D` partitions hierarchically:

- The threads are split into D contiguous teams (team d = threads `[ceil(d*T/D), ceil((d+1)*T/D))`). With compact
  pinning (`KMP_AFFINITY=granularity=fine,compact,1,0`) a team occupies a contiguous core range, e.g. one NUMA node.
- The SFC tile order is split into D contiguous bands. Team d computes band d for **all** K-layers: its tasks are
  ordered `[layer][tile]` and split statically among the team's threads, so K_layers splits K inside each team.
- The K-layer reduction is unchanged. The default and `vec` reductions split C tiles statically, so each team
  reduces its own band; `owner`/`tree` stay correct but reduce by the flat task ranges.
- Not combined with `SFC_CA_GEMM_REDUCTION=locks`, `SFC_CA_GEMM_C_GROUP` or `SFC_CA_GEMM_THREAD_CHUNK` (disabled
  with a message). `D=1` (default) is the flat schedule.

`SFC_CA_GEMM_BIND_DOMAINS=1` (with D > 1) moves the data to the NUMA node of the team that uses it, once, before
the timed loop (`mbind`, `MPOL_BIND` + move):

- A/B: every A panel (row of tiles) and B panel (column) belongs to the team that reads most of its tiles; ties
  are spread round-robin over the tied teams. Works for the default and the round-major layout.
- C: each band's C tiles and its K-layer partials go to the band's team. Needs `SFC_CA_GEMM_C_SFC=1` (bands are
  contiguous in SFC order); otherwise C is left in place.
- Ownership is resolved per 2 MiB chunk (majority of bytes), so transparent huge pages are not split.
- A team's node is the node of its first thread (`getcpu`). Blocked A/B/C only (`unblocked_bc=0`).

Example (4 teams, K split in 4 inside each team):

```bash
export OMP_NUM_THREADS=<cores> KMP_AFFINITY=granularity=fine,compact,1,0
export SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1
export SFC_CA_GEMM_DOMAINS=4 SFC_CA_GEMM_BIND_DOMAINS=1
./sfc_ca_gemm 8192 1024 8192 32 32 32 1 4 -1 100 0 BF16 1 1
```

The run prints `Domains: D teams ...` and, with binding, the moved volume. Use the perf model's `--domains D` to
evaluate the same schedule.

### What each team computes

For a problem `M x N x K` with `Mb = M/bm`, `Nb = N/bn` tiles and D teams of `T/D` threads:

- Team d owns the SFC tiles `[d*Mb*Nb/D, (d+1)*Mb*Nb/D)`. The SFC walks the longer side of C first, so for a tall C
  the bands are row bands: e.g. 8192x1024 C (256x32 tiles) with D=4 gives team d the rows `[2048d, 2048d+2048)` and
  all columns, i.e. a `2048 x 1024 x K` problem (all of B, its own rows of A and C). For square C the bands are
  compact 2D regions of the curve.
- K_layers applies inside the team: the team's `bandtiles x K_layers` tasks are split evenly over its threads, so
  each thread works on about `K_layers * Mb*Nb / T` tasks with K/K_layers each. More K-layers give each thread a
  larger C patch (more reuse of its A/B panels) at the cost of the reduction.
- `kbf` splits each K-layer into K rounds as usual (brcount = `K / bk / (K_layers * kbf)`).
- The perf model shows the exact per-core partitions: `./sfc_ca_perf_model M N K ... --domains D --eval KL,ms,ns,kbf --dump-cores`.

### Running on a multi-node system

1. **Check the topology.** Teams are contiguous OpenMP thread ranges, so the cores of each node must be contiguous
   in the order the threads are pinned:
   ```bash
   numactl -H                          # nodes, their CPUs and memory
   lscpu -p=CPU,CORE,NODE | grep -v '#' # CPU -> core -> node
   ```
   Use one thread per physical core. With `KMP_AFFINITY=granularity=fine,compact,1,0`, thread i runs on the i-th
   physical core; if the node's cores are not numbered contiguously, give the core list explicitly, node by node
   (`KMP_AFFINITY=granularity=fine,proclist=[...],explicit` or `OMP_PLACES` with `OMP_PROC_BIND=close`).
2. **Pick D and the thread count.** D = number of nodes used; `OMP_NUM_THREADS` = cores used, a multiple of D so all
   teams have the same size.
3. **Allocate anywhere, then bind.** The buffers are allocated and initialized before the binding step, which moves
   them to the teams' nodes. Run under `numactl --interleave=<all used nodes>` (or no policy) and the CPU list of
   the used cores; do not use `numactl -m <node>` with D > 1. Check the binding line:
   `Domains: bound A/B panels and C tiles to the teams' NUMA nodes in 2 MiB chunks (X GB, 0 failures)`.
4. **Base settings** (same as the BKM above): `SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1`, the LIBXSMM AMX
   settings, `SFC_CA_GEMM_FLOPS_PER_CYCLE`.
5. **Validate once** with the check enabled (argument 11 = 1) on a smaller problem; `Check-norm` should be below 0.01:
   ```bash
   SFC_CA_GEMM_DOMAINS=4 SFC_CA_GEMM_BIND_DOMAINS=1 ./sfc_ca_gemm 2048 1024 4096 32 32 32 1 4 1 2 1 BF16 1 1
   ```
6. **Sweep and compare.** For each candidate `(K_layers, m_step, n_step, kbf)` run D=1 (flat schedule) and D=nodes,
   with and without binding. The model ranks candidates: `./sfc_ca_perf_model M N K <platform options> --domains D --top 10`.

Template for a 4-node run (adjust the CPU list, node list and peak):

```bash
export OMP_NUM_THREADS=<cores> KMP_AFFINITY=granularity=fine,compact,1,0
export SFC_CA_GEMM_FLOPS_PER_CYCLE=<peak FLOPs/cycle/core>
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0
export SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1 SFC_CA_GEMM_PF_C=0
export LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT_SPAN=8 SFC_CA_GEMM_FIRST_BETA0=1
export SFC_CA_GEMM_DOMAINS=4 SFC_CA_GEMM_BIND_DOMAINS=1
for kl in 1 2 4; do
  numactl --interleave=0-3 -C 0-$((OMP_NUM_THREADS - 1)) \
    ./sfc_ca_gemm 8192 1024 8192 32 32 32 1 $kl -1 100 0 BF16 1 1 | grep -E "^Domains|^Time is|^Measured"
done
```

### Notes

- `K_layers = 1` with D teams is the flat SFC schedule restricted to bands; it differs from D=1 only in how the
  tiles are split at team boundaries.
- Team sizes and band sizes may differ by one when `T` or `Mb*Nb` is not a multiple of D; check `Domains: D teams of ~X threads`.
- B is read by every team whose band touches its columns (for row bands: all teams). With `SFC_CA_GEMM_BIND_DOMAINS`
  its panels are spread round-robin over those teams' nodes.
- `SFC_CA_GEMM_EXP_BIND_C` / `SFC_CA_GEMM_EXP_BIND_KLAYERS` bind by the flat schedule; do not combine them with
  `SFC_CA_GEMM_DOMAINS`.

## License

BSD-3-Clause (see file headers)
