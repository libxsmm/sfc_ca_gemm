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

## License

BSD-3-Clause (see file headers)
