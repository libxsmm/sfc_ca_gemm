# SFC-CA GEMM sharer-aware performance model

`sfc_ca_perf_model` is a standalone analytical model (no LIBXSMM/OpenMP needed) that
predicts the runtime of SFC-CA GEMM for a given problem and platform, searches all
decompositions, and reports the best ones. It extends the BRGEMM-granular roofline of the
paper (Sec. III-B, `t_i = max(G*gamma, beta*S_i)`) and of `roofline_predictor.c`.

## What it models

1. **Exact decomposition.** For every `(K_layers, m_step, n_step)` it replays the production
   schedule of `run_gemm`: the coarsened Gilbert SFC map (`sfc_ca_gemm_fill_sfc_index_map`)
   and the OpenMP static block partition of the `Mb*Nb*K_layers` task loop (libgomp
   "balanced" or libomp "greedy"). This yields, per core, its exact C partition (tasks in
   execution order) and the A/B panels it reads. Threads may straddle K-layers, exactly as
   in the kernel. The footprint is computed once and reused for every `kbf`.
2. **Panel sharers.** For every A panel `(layer, im)` and B panel `(layer, in)` it counts the
   distinct cores that read it. A panel load uses the per-core bandwidth `beta(sharers)`
   from the user-provided table (log2-interpolated between points, clamped at the ends).
3. **Per-core cache.** Each core replays all K rounds of its tasks through a private,
   fully associative, byte-granular LRU cache (`--l2-kb`, 0 = infinite). This classifies
   every BRGEMM as BRGEMM0..3 (A/B from memory or fast memory) and detects C tiles evicted
   between K rounds.
4. **Cost.**
   - BRGEMM: `brc * max(bm*bn*bk / (MACs/cycle * eff), missA*S_A/beta(sA) + missB*S_B/beta(sB))`
   - C: final write-back per tile, plus write-back + re-read per C tile evicted between rounds
     (`--overlap-c`: the final write-backs are hidden behind compute; evicted tiles still pay
     write-back + re-read)
   - Reduction (`K_layers > 1`): `(K_layers + 1)` C tile transfers per reduced tile, split
     over cores as in the kernel's reduction loop
   - Total = slowest core's GEMM phase + slowest core's reduction phase
5. **Search.** `K_layers <= --kl-max`, `m_step, n_step <= --step-max` (dividing Mb/Nb),
   `kbf <= --kbf-max` (kbf values yielding the same brcount evaluated once). Reports the
   top-N by predicted time, with topology, sharer statistics and a run command for
   `sfc_ca_gemm`.

## Build

```
make sfc_ca_perf_model            # or: make sfc_ca_perf_model CXX=clang++
```

## Usage

```
./sfc_ca_perf_model M N K [options]
```

| Option | Meaning |
|---|---|
| `--threads T` | number of cores (default 64) |
| `--bw "s:B,..."` | per-core Bytes/cycle when a panel has `s` sharers, e.g. `"1:4.8,2:8.8,4:9.6,8:13.2,16:15.9,32:16.7"` |
| `--bw-flat B` | per-core Bytes/cycle regardless of sharers (instead of `--bw`) |
| `--c-bw B` | per-core Bytes/cycle for C writes/reduction (default `beta(1)`) |
| `--overlap-c` | exclude the final C write-backs from the critical path (C tiles evicted between K rounds and the reduction still counted) |
| `--macs X` | BF16 MACs/cycle/core (1 MAC = 2 flops) |
| `--eff P` | achieved % of MAC peak inside BRGEMM |
| `--eff-br "br:P,..."` | achieved % of MAC peak per BRGEMM brcount (overrides `--eff`), e.g. `"8:70,16:80,32:90,64:95"` |
| `--freq GHz` | only to report TFLOP/s |
| `--l2-kb KiB` | per-core fast memory, 0 = infinite (default 2048) |
| `--bm/--bn/--bk` | tile sizes (default 32) |
| `--kl-max`, `--step-max`, `--kbf-max` | search limits (default 16, 4, 8); `--step-max 1` forces `m_step = n_step = 1` |
| `--sched balanced\|greedy` | OpenMP static partition of libgomp (gcc) / libomp (clang, icx) |
| `--top N` | number of decompositions to report (default 5) |
| `--eval KL,ms,ns,kbf[,G]` | evaluate a single configuration (`G`: C group size, default 0) |
| `--dump-cores` | with `--eval`: per-core A/B/C partitions |
| `--dump-map FILE` | map of the `--eval` (else rank-1) configuration: `*.svg` colored SVG, `-` ASCII to stdout, otherwise ASCII file |
| `--llc-mb MiB`, `--llc-bw B` | shared LLC: re-misses within a K round and C re-reads hit the LLC (at `--llc-bw`) when the per-round working set fits; also lets the K-layer reduction run at `--llc-bw` when all C copies fit |
| `--llc-bw-sh "s:B,..."` | per-core Bytes/cycle of LLC-sourced first loads by sharer count (first-touch mode; default `--llc-bw`) |
| `--overlap-mem a[,b]` | per core `time = max(compute + a*memory + b*LLC-sourced memory, memory)`; `b` defaults to `a`. Without it: per-BRGEMM `max(compute, memory)` |
| `--first-touch W` | (with the LLC) per K round only the core(s) reading a panel slice first (task index within `W` of the earliest) load it from memory; later readers are LLC-sourced, with hit probability `min(1, LLC / working set)` |
| `--mem-bw-conc "n:B,..."`, `--mem-exp-conc "n:B,..."` | (with `--overlap-mem`) concurrency-aware memory loads: a time-binned simulation counts the cores loading from memory at each point in time; memory-sourced bytes stream at `mem-bw-conc(n)` and cost `bytes / mem-exp-conc(n)` exposed cycles |
| `--c-group G` | also search `SFC_CA_GEMM_C_GROUP=G` next to the vanilla schedule |
| `--domains D` | replay `SFC_CA_GEMM_DOMAINS=D` (D thread teams, each computing its own SFC band for all K-layers) |
| `--jobs N` | host threads used by the search (default all) |

Bandwidths are **per core in Bytes/cycle**; e.g. 700 GB/s at 3.2 GHz over 64 cores is
`700e9 / 3.2e9 / 64 = 3.42`.

### Examples

```
# 64 cores, 13 B/cycle flat, 512 flops/cycle/core
./sfc_ca_perf_model 4096 4096 4096 --threads 64 --bw-flat 13 --macs 256 --eff 100

# Sharer-dependent bandwidth, C bandwidth override, SVG of the best decomposition
./sfc_ca_perf_model 8192 8192 2048 --threads 64 \
  --bw "1:4.8,2:8.8,4:9.6,8:13.2,16:15.9,32:16.7" \
  --macs 256 --eff 95 --c-bw 3 --dump-map best.svg

# Single configuration with per-core partitions and ASCII map
./sfc_ca_perf_model 2048 2048 8192 --threads 64 --bw-flat 6 --macs 1024 \
  --eval 4,1,1,2 --dump-cores --dump-map -
```

## Output

- `patch`: per-core C partition shapes (A panels x B panels), most common first; `*` means
  some core does not own one contiguous rectangle in a single layer.
- `grid`: `K_layers x core-rows x core-cols` when all patches are equal rectangles
  (e.g. `4x4x4`), else `rect-mixed` / `irregular`.
- `A-sh` / `B-sh`: cores sharing an A/B panel (avg / min-max); `BW A/B`: effective
  Bytes/cycle of the critical core.
- Critical-core breakdown: compute, memory stall, C I/O and reduction cycles.
- SVG map: C ownership per core; A (left) and B (top) panels colored by the set of cores
  reading them and labeled with `#sharers {cores}`; dashed lines mark kbf K-rounds.

## Memory overlap modes

The compute side is the same in every mode: `brc * bm*bn*bk / (MACs/cycle * eff(brc))` per BRGEMM. The modes differ
in where each A/B panel slice comes from and how much of its transfer time is exposed.

| Mode | Options | Memory cost per core |
|---|---|---|
| per-BRGEMM roofline | (none) | `sum over BRGEMMs of max(compute, memory)` |
| global overlap | `--overlap-mem a` | `max(C + a*M, M)` over the core's whole task list |
| first-touch | `--llc-mb --llc-bw --llc-bw-sh --overlap-mem a,b --first-touch W` | as above, `M` split into memory-sourced bytes (first readers, `--bw`) with factor `a` and LLC-sourced bytes (later readers, `--llc-bw-sh`) with factor `b` |
| concurrency | first-touch options + `--mem-bw-conc --mem-exp-conc` | memory-sourced bytes priced by the number of cores loading from memory at that time (fixed point over a binned timeline; a core's loads are serialized, so it counts once) |

### Per-BRGEMM roofline (default)

Every BRGEMM costs `max(compute, missA*S_A/bw(sA) + missB*S_B/bw(sB))`: memory overlaps only with the BRGEMM that
needs it. This is a lower bound on overlap; it is pessimistic whenever hardware prefetching or other cores bring
panels in ahead of time.

### Global overlap (`--overlap-mem a`)

Per core, `C` = sum of compute cycles and `M` = sum of transfer cycles of all L2 misses (A/B slices at
`bw(sharers)`, re-misses within a K round at `--llc-bw` when the round's working set fits `--llc-mb`, C re-reads).
The core takes `max(C + a*M, M)`: `a = 0` is a roofline over the whole task list, `a = 1` serializes compute and
memory. `a` is the fraction of transfer time that is not hidden.

### First-touch (`--first-touch W`, needs `--llc-mb/--llc-bw`)

A panel slice that several cores read in the same K round is fetched from memory once; the other readers find it
in the LLC. For each (C group, K round) and panel, the model takes the earliest task index (within the round) at
which any core reads it:

- Cores whose first read is within `W` tasks of the earliest are the first readers: they load the slice from
  memory at `bw(number of first readers)` and are charged with factor `a`.
- Later readers load it from the LLC at `--llc-bw-sh(sharers)` (or `--llc-bw`), charged with factor `b`. If the
  round's working set exceeds `--llc-mb`, only the fraction `min(1, LLC / working set)` hits; the rest is a
  memory load.
- A core's own re-miss of a slice within the same round is an LLC hit at `--llc-bw`.

`W = 0` (only exact ties are concurrent first readers) is the usual choice; results change little up to `W = 2`.

### Concurrency (`--mem-bw-conc`, `--mem-exp-conc`, with first-touch)

The per-core rate of memory-sourced loads depends on how many cores load from memory at the same time. The model
runs a fixed point over a timeline of 512 bins (10 iterations):

1. Each core walks its BRGEMMs in execution order. A BRGEMM with memory-sourced bytes starts its transfer at
   `max(current time, end of the core's previous transfer)` (a core counts as one loader at a time).
2. `n` = number of cores loading from memory in that bin (from the previous iteration, initially 1). The transfer
   takes `bytes / mem-bw-conc(n)` and adds `bytes / mem-exp-conc(n)` exposed cycles to the core's timeline.
3. LLC-sourced bytes add `b *` their transfer time; compute adds its cycles.
4. The bins are refilled from all cores' transfer intervals and averaged with the previous iteration.

The core's time is `max(C + E + a*C_traffic + b*M_llc, M_mem + M_llc)` with `E` the exposed cycles. Both tables are
per core in Bytes/cycle and are log2-interpolated in `n`.

### K-layer reduction and C groups

- With `--llc-mb`, the reduction reads and writes its `(K_layers + 1)` tile transfers at `--llc-bw` when all
  `K_layers` copies of C fit the LLC, otherwise at `--c-bw`.
- `--c-group G` evaluates `SFC_CA_GEMM_C_GROUP=G` next to vanilla: the group's per-round working set decides LLC
  hits, and sharers are counted within the group.
- `--domains D` replays `SFC_CA_GEMM_DOMAINS=D` (see README.md): team `d` gets SFC band `d` for all K-layers, so
  panel sharers, first readers and the reduction split follow the team layout.

### Example commands

```
P="--threads <T> --macs <MACs/cycle> --sched greedy --overlap-c --l2-kb <KiB> --c-bw <B> --freq <GHz>
   --eff-br <table> --bw <memory sharer table> --llc-mb <MiB> --llc-bw <B>"

# Global overlap, single configuration
./sfc_ca_perf_model M N K $P --overlap-mem 0.25 --eval 1,1,1,4

# First-touch with separate factors for memory- and LLC-sourced loads, full search
./sfc_ca_perf_model M N K $P --llc-bw-sh <LLC sharer table> --overlap-mem <a>,<b> --first-touch 0

# Concurrency-aware memory loads
./sfc_ca_perf_model M N K $P --llc-bw-sh <LLC sharer table> --overlap-mem <a>,<b> --first-touch 0 \
  --mem-bw-conc "1:<B>,2:<B>,...,<T>:<B>" --mem-exp-conc "1:<B>,...,<T>:<B>"

# Same schedule as SFC_CA_GEMM_DOMAINS=4
./sfc_ca_perf_model M N K $P --overlap-mem <a>,<b> --first-touch 0 --llc-bw-sh <table> --domains 4
```

The header line lists the active modes (`LLC=...`, `alpha=a,b(LLC)`, `first-touch(W=...)`,
`mem-concurrency-sim`, `domains=D`). In concurrency mode `BW A/B` of the critical core is its effective
memory-sourced Bytes/cycle.

### Choosing a mode

- Start with first-touch: its two factors are measured with `brgemm_pattern` (below), not fitted to GEMM runs.
- Use concurrency mode to study how a schedule's memory traffic is spread over time. It assumes misses spread
  evenly; schedules where most cores fetch new slices at the same moment (e.g. coarse `m_step/n_step` at each
  K-round start) come out pessimistic.
- Re-measure all bandwidth tables and factors after a change of core clock or memory configuration.

## Calibration

All inputs are per core and in Bytes/cycle at the clock the GEMM runs at; re-measure them when the clock
changes (turbo on/off). Build the microbenchmarks with the same compiler as the GEMM, e.g.:

```
icx -O3 -qopenmp -xHost bw_test.c -o bw_test
icx -O3 -qopenmp -xHost bw_sharers.c -o bw_sharers
icpx -qopenmp -xHost -O2 -std=c++17 -Ilibxsmm/include brgemm_l2.cpp -Llibxsmm/lib -Wl,-rpath,./libxsmm/lib -lxsmm -o brgemm_l2
icpx -qopenmp -xHost -O2 -std=c++17 -Ilibxsmm/include brgemm_pattern.cpp -Llibxsmm/lib -Wl,-rpath,./libxsmm/lib -lxsmm -o brgemm_pattern
```

| Input | How |
|---|---|
| `--bw` | `OMP_NUM_THREADS=T OMP_PROC_BIND=close OMP_PLACES=cores ./bw_sharers <GHz> 32` (buffer much larger than the LLC); tests every divisor of T as sharer count and prints the `--bw` list |
| `--llc-bw-sh` | same with a buffer that fits the LLC but not the L2s (e.g. `0.1875` GiB), >= 50 reps |
| `--c-bw`, `--llc-bw` | `./bw_test <GiB> <reps>`: write bandwidth with a large buffer; read bandwidth with an LLC-sized buffer |
| `--eff-br` | `./brgemm_l2 8192 <brcount> <iters> <warmup> <peak FLOPs/cycle> <GHz>` for brcount 1..256 (L2-resident BRGEMM, cycles counted per thread) |
| `--overlap-mem a,b` | `brgemm_pattern` with GEMM-like interleaved A/B misses (e.g. `KA=6 KB=6 PB=3 SA=3 SB=20`), pools beyond the LLC (a) or within it (b): `alpha = (T - C) / (new bytes per call / bw(sharers))`, `C` = time with all data L2-hot (`KA=0 KB=0`) |
| `--mem-bw-conc` | `brgemm_pattern` with `KA=1 KB=1 SA=1 SB=1` and n threads (cores `0..n-1`), large pools: `2*slice / cycles per call` |
| `--mem-exp-conc` | `brgemm_pattern` with all T threads, `KA=KB=k PB=k/2 SA=1 SB=1 STAGGER=1`, k = 2..64, large pools: exposed `(T_call - C)` per new slice vs the concurrency `n = T * min(1, transfer time / call time)`, solved with `--mem-bw-conc` |

`brgemm_pattern brcount calls pool_A_MB pool_B_MB` runs the GEMM's BRGEMM (BF16, stride batch-reduce, one hot
C tile per thread) with a controlled miss pattern: `KA`/`KB` new A/B slice every K calls (0 = L2-hot), `PA`/`PB`
phase, `SA`/`SB` threads sharing a slice sequence, `SHIFT_A`/`SHIFT_B` group offset (1 = groups straddle core
pairs), `ADJ` adjacent (1) or random (0) slice order, `STAGGER=1` offsets the groups' phases. It prints cycles per
call averaged over threads. Use the same `LIBXSMM_X86_AMX_*` settings as the GEMM run.

## Known simplifications

- Fully associative LRU L2, byte-granular objects; the LLC is a capacity check, not a cache simulation.
- One overlap factor per data source (or a concurrency table) instead of a prefetch/latency model.
- No write-allocate (RFO) on C stores, no NT-store, B-packing (`unblocked_bc=2`) or
  dequantization modeling; flat and blocked layouts are treated alike.
- No platform topology beyond `--domains`: bandwidth depends on the sharer count (and, optionally, on the number of
  cores loading from memory concurrently), not on which node holds the data.
