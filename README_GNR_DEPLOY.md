# SFC-CA BF16 GEMM on GNR: deployment guide and tuning record

This guide covers how to build, validate and run the fastest known configuration of `sfc_ca_gemm` on Granite
Rapids (Xeon 6980P, 128 cores per socket, SNC3). It also records what was measured, what helped and what did not,
so the investigation does not have to be repeated. All numbers are for one socket (socket 0), BF16 in/out, FP32
accumulation, 32x32x32 blocks.

## TL;DR

```bash
deploy/gnr/build.sh                                   # patched LIBXSMM + sfc_ca_gemm + brgemm_stream (icx)
srun -p <partition> -N1 -n1 -c512 --cpu-bind=none --exclusive deploy/gnr/validate.sh          # 11 correctness checks
srun -p <partition> -N1 -n1 -c512 --cpu-bind=none --exclusive deploy/gnr/run_best.sh kl3 8192 8192 8192
```

| 8192^3, socket 0 | TFLOPS (turbo) | TFLOPS (turbo off, 1.99 GHz) | % of peak (turbo off) |
|---|---|---|---|
| Paper build (KL=4 kbf=1 m_step=2) | 99.7 (rerun 99-101) | - | - |
| Best before this work (KL=2 kbf=8, 128 cores) | 110-112 | 113.5 | 43.5% |
| **Best: `run_best.sh kl3` (KL=3, one K-layer per SNC)** | **117.2** | **118.8** | **46.3%** |
| Upper bound: 3 independent 8k^3 problems, one per SNC (`run_best.sh snc`) | 3 x 46.4 = 139 | 3 x 46.2 = 138.6 | 54.0% |

Peak = 1024 BF16 FLOPs/cycle/core (AMX). Percent of peak is always taken at the measured core clock.

## 1. Machine and Slurm

- 2 x Xeon 6980P, 128 cores per socket, HT on (512 CPUs). Replace `<partition>` below with your Slurm partition.
- SNC3 per socket. Socket 0 = NUMA nodes 0/1/2 = cores 0-41 / 42-84 / 85-127. LLC 504 MB per socket (~168 MB per SNC),
  L2 2 MB per core, L1D 48 KB.
- **Always** `srun -p <partition> -N1 -n1 -c512 --cpu-bind=none --exclusive ...`. Without `-n1 -c512`, Slurm starts several
  copies or gives the step a single CPU.
- For A/B comparisons, run with turbo and deep C-states disabled (on Slurm usually a node feature/constraint). The core
  clock is then fixed at ~1.99 GHz and run-to-run noise is ~0.2%. Turbo gives only ~2.1-2.15 GHz under AMX load and no
  more TFLOPS: the bottleneck is the data supply, not the core clock.
- Inside `srun bash -c '...'`, source oneAPI first (`source "$ONEAPI_VARS" --force`, default
  `/opt/intel/oneapi/setvars.sh`) or libiomp5 is not found. The deploy scripts do this themselves.
- `/tmp` is node-local: put scripts and outputs on a shared file system. Network file systems may lag a few seconds
  behind newly created files (`until [[ -s f ]]; do sleep 2; done`).
- sbatch copies the batch script at submission: later edits do not reach queued jobs.

## 2. Build (`deploy/gnr/build.sh`)

1. Clones LIBXSMM (or reuses `./libxsmm`), checks out `aecc19604` and applies **`libxsmm_sfc_amx.patch`**:
   - `A_MPANEL`: VNNI-A with `lda < m` is read as 16-row M panels, so every AMX A tile is one contiguous 1 KB load
     (used by `SFC_CA_GEMM_A_MPANEL=1`).
   - `LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=1`: for BF16 C with beta=1 (32x32 C, stride-BRGEMM), the accumulators start
     with `tilezero`. The old BF16 C is converted to FP32 into the kernel scratch a few columns at a time between BR
     iterations (`_SPAN`, `_START` place it), and is added with `vaddps` in the paired tile store. This replaces the
     convert-to-scratch + `tileloadd` prologue. A JIT dump with comments is in `gnr_8k/jit/`.
   - `LIBXSMM_X86_AMX_GEMM_PAIRED_C_LOAD=1`: line-wise C loads (measured slower, off).
2. Builds LIBXSMM with `make CC=icx CXX=icpx FC= -j32`. A line `150000<=: syntax error` in the log is harmless.
3. Builds `sfc_ca_gemm` (`SFC_CA_GEMM_COMPILER=icx make -B sfc_ca_gemm`) and the microbenchmark `brgemm_stream`.

The binaries find LIBXSMM through the relative rpath `./libxsmm/lib`: **run them from the repository root** (the
deploy scripts `cd` there). Use `-DALIGNMENT_SIZE=64` in `CXXFLAGS` for 64 B instead of 2 MB buffer alignment.
This matters for small or skinny shapes, but not at 8k (measured).

## 3. Validate (`deploy/gnr/validate.sh`)

Runs 11 checks against the naive reference GEMM. They cover fused and non-fused C conversion, uneven K splits
(86/85/85 blocks and KL=5), FIRST_BETA0, K-layer/C binding, and all reduction variants. PASS means Check-norm < 0.01;
typical values are 0.003-0.005. `tree` and `locks` round intermediate sums to BF16 and land slightly higher.
Last run: `gnr_8k/deploy_validate.txt`.

## 4. Run (`deploy/gnr/run_best.sh MODE M N K [kbf]`)

| Mode | What | Cores / memory | When |
|---|---|---|---|
| `kl3` | one GEMM, K split into 3 layers, one per SNC, owner reduction | 126 (42 per SNC), A/B/C of layer l bound to node l | **default for one large GEMM** |
| `kl2` | one GEMM, 2 K-layers | 128, interleaved 0,1,2 | if K is too small for 3 layers |
| `snc` | 3 independent GEMMs, one per SNC | 3 x 42, SNC-local | batched / independent work: best per-core efficiency |
| `snc0` | one GEMM on SNC0 | 42, node 0 | single-die studies |

`kbf` (K rounds per layer) is chosen so that each BRGEMM call reduces about 16 K blocks. For 8192^3: kl3 -> 5
(rounds of 17/18 blocks), kl2 -> 8, snc -> 16. Env: `ITERS`, `CHECK=1`, `EXTRA_ENV="VAR=val ..."` (for example,
`EXTRA_ENV=SFC_CA_GEMM_FIRST_BETA0=0` to switch a setting off), `BIN`.

CLI of the binary: `./sfc_ca_gemm M N K bm bn bk kbf K_layers n_layers(-1: auto ~5 GB) iters check BF16 m_step n_step [flat] [nts]`.

## 5. Settings used by `run_best.sh` and their measured effect

Measured on 8192^3 unless noted; `noturbo` = turbo off.

| Setting | Value | Effect |
|---|---|---|
| `numactl --interleave=<nodes of the used cores>` | always | `-m 0` with cores on 3 SNCs: -30% |
| `LIBXSMM_X86_AMX_GEMM_STREAMING_A` / `_B` | 1 / 0 | B tiles are reused by SFC neighbours; streaming B=0: +3-4% |
| `SFC_CA_GEMM_ROUND_MAJOR` | 1 | A/B of one K round contiguous across panels |
| `SFC_CA_GEMM_C_SFC` | 1 | C tiles stored in SFC order: +1-4% |
| `SFC_CA_GEMM_A_MPANEL` | 1 | contiguous AMX A tiles (patch): +2% |
| `SFC_CA_GEMM_PF_C` | 0 | C prefetch hurts once the conversion is fused |
| `LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT` (+ `_SPAN=8`) | 1 | microbench beta=1: 1637 -> 1585 cycles per BRGEMM call (1024 = peak); SNC0 546 -> 563.5 F/c; all conversion bunched into one iteration (`_SPAN=1`) is worse than off |
| `SFC_CA_GEMM_FIRST_BETA0` | 1 | BETA_0 BRGEMM in K round 0 instead of zeroing C: +2-3% (kl3 noturbo 116.1 -> 118.8 TF) |
| `m_step` (CLI) | 2 for kl3/snc, 1 for kl2 | +4.6% when each die owns its tiles; -20% for one problem shared across dies |
| K_layers=3 + `SFC_CA_GEMM_EXP_BIND_KLAYERS=1 SFC_CA_GEMM_EXP_BIND_C=1` | kl3 | each die reads only its own K slice: +2-4% over interleaved |
| `SFC_CA_GEMM_REDUCTION=owner`, `SFC_CA_GEMM_RED_GRAIN=128` | kl3/kl2 | reduction 8.1 -> 6.0 ms per 14 layers (each thread reduces 128-tile groups of its own range, newest first, own partial first) |
| uneven K split (automatic) | - | layers differ by at most 1 K block (8192 -> 86/85/85), rounds by at most 1 block; one BRGEMM JIT per round size, so the unrolled, fused path is always used |

## 6. Where the remaining time goes (validated, noturbo)

- **Kernel ceiling:** a 32x32 2x2-tile BRGEMM needs 64 B/cycle of A/B; L2 delivers ~44 B/cycle -> 68% even with
  everything in L2. With A and B in L1: 81%.
- **Single die (SNC0, 8k, KL=1):** 1024 cycles per BRGEMM call ideal; 1500 with L2-resident A/B; +103 for the C
  beta=1 path; +105-207 for C traffic; +276-378 for A/B refills (these are compulsory: the per-thread perimeter of
  the communication-avoiding schedule). Final: ~1870 cycles per call (55%).
- **Cross-die:** one problem shared by 128 cores across 3 dies loses ~27% to remote-core forwards of A/B
  (`snc_cache.hit_with_fwd`). KL=3 with one K-layer per die avoids it.
- **kl3 at 8192^3:** the reduction is ~6% of the time (two cross-die reads per tile). The GEMM phase alone runs at
  ~491 F/c vs 527 F/c at K=12288, because each die has only ~2730 of K.

## 7. Tried and rejected (do not repeat)

| Idea | Result | Data |
|---|---|---|
| Lock-based reduction (`SFC_CA_GEMM_REDUCTION=locks`) | 2x slower (FP32 partial + lock every round) | `red_variants.txt` |
| Fine-grained in-loop reduction (`=fine`, last layer to finish a tile reduces it) | neutral at KL=3 (all dies finish together); +6% before on 16k x 16k x 4k KL=2 | `red_variants.txt` |
| Hierarchical / tree reduction (`=tree`) | +3% slower (more traffic for 3 layers) | `red_variants.txt` |
| Owner reduction with grain 1 tile | slower than default; use grain 64-128 | `red_grain.txt` |
| SW prefetch in the reduction (`SFC_CA_GEMM_RED_PF`, `_HINT`, `_ALL`) | +1-1.5 ms | `red_pf_nt.txt` |
| Streaming stores for the reduced C (`SFC_CA_GEMM_RED_NT=1`) | neutral | `red_pf_nt.txt` |
| CLDEMOTE of C tiles (`SFC_CA_GEMM_CLDEMOTE_C=1/2`) | +7% / +36% time (~26 cycles per line) | `cldemote_red.txt` |
| DSA for the reduction | no BF16 add operation; no work queues configured (needs root) | - |
| Any SW prefetch of A/B (`SFC_CA_GEMM_PF_AB*`, LIBXSMM `*_PF_INPUTS_DIST`) | -15..40% | `pf_sweep_8k`, `pf_locate2.txt` |
| Paired (line-wise) C loads | -0.8..3% | paired C load runs |
| C grouping (`SFC_CA_GEMM_C_GROUP`) at 8k | slower (C fits the LLC) | README |
| Per-thread C chunks (`SFC_CA_GEMM_THREAD_CHUNK`) | worse with all layers | `chunk_8k.txt` |
| bm/bn = 64/128, brcount 8, m_step >= 4 | all slower | `l1reuse*_noturbo.txt` |
| 64 B vs 2 MB buffer alignment at 8k | no difference | `turbo_paper_cmp.txt` |

## 8. Experiment switches (all opt-in)

| Env | Meaning |
|---|---|
| `SFC_CA_GEMM_REDUCTION=locks\|vec\|owner\|fine\|tree`, `SFC_CA_GEMM_RED_GRAIN`, `_RED_PF`, `_RED_PF_HINT`, `_RED_PF_ALL`, `_RED_NT` | C reduction variants (blocked BF16 C) |
| `SFC_CA_GEMM_FIRST_BETA0` | BETA_0 kernel in K round 0 |
| `SFC_CA_GEMM_EXP_BIND_KLAYERS`, `SFC_CA_GEMM_EXP_BIND_C` | mbind K-layer l's A/B slice to node l; each thread's C range to its node |
| `SFC_CA_GEMM_SKIP_REDUCTION=1` | time the GEMM phase only (C incomplete) |
| `SFC_CA_GEMM_EXP_C_SINK`, `SFC_CA_GEMM_EXP_AB_SINK`, `SFC_CA_GEMM_FORCE_BETA0` | isolation experiments (results invalid) |
| `SFC_CA_GEMM_CLDEMOTE_C=1\|2` | CLDEMOTE C tiles after the last / every round |
| `SFC_CA_GEMM_PF_AB`, `_HINT`, `_ALL`, `_MODE`, `_N`; `SFC_CA_GEMM_PF_C`, `_PF_C_HINT` | SW prefetch experiments |
| `SFC_CA_GEMM_THREAD_CHUNK`, `SFC_CA_GEMM_ROUND_BARRIER`, `SFC_CA_GEMM_C_GROUP*` | scheduling experiments |
| `SFC_CA_GEMM_LAYER_TIMES`, `SFC_CA_GEMM_PRINT_BUFS`, `PERF_CTL_FIFO`/`PERF_ACK_FIFO` | per-thread timing, buffer addresses, perf counts of the timed loop only (`perf stat --control fifo:ctl,ack -D -1`) |
| `LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT`, `_SPAN`, `_START`, `LIBXSMM_X86_AMX_GEMM_PAIRED_C_LOAD` | LIBXSMM patch switches |

`brgemm_stream brcount rounds ab_pairs c_tiles shared calls [warmup]` (env `STREAM_NO_C_READ`, `STREAM_COLD_PAIRS`,
`STREAM_COLD_EVERY`, `STREAM_B_FIXED`) replicates the GEMM's BRGEMM stream with controllable A/B/C sources.

## 9. Performance counters on GNR

- `perf` works unprivileged (paranoid=0); uncore CHA (126 per socket), IMC and B2CMI are available, there is no named
  UPI PMU. Use the FIFO hook so that only the timed loop is counted.
- More than 4 CHA events, or more than ~8 core events with `-a`, multiplex and perturb the run (e.g. 690 -> 512 F/c).
  Always cross-check F/c without perf.
- PEBS (`mem_load_retired.*`, `mem-loads`) does not see AMX tile loads; `l1d_pend_miss.*` does.
- No MSR/root access: the HW prefetchers cannot be toggled.

## 10. Experiment scripts and results

All scripts are in `gnr_8k/scripts/`, all results in `gnr_8k/`. Each script changes to the repository root itself, so it
can be started from anywhere (`sbatch_perf_8k.sh`: submit from the repository root). Scripts that say "Run with turbo and
deep C-states disabled" expect a fixed core clock (see section 1).

| Topic | Scripts | Results |
|---|---|---|
| Fused C conversion | `check_fused_ccvt.sh`, `dump_fused_ccvt.sh`, `fused_ccvt_noturbo.sh`, `fused_ccvt_place.sh` | `check_fused_ccvt.txt`, `fused_ccvt_*.txt`, `jit/` |
| Uneven K split, KL=3 | `check_uneven_k.sh`, `kl3_micro.sh`, `kl3_8k_uneven.sh`, `kl3_red_split.sh`, `turbo_kl3.sh` | `check_uneven_k.txt`, `kl3_*.txt`, `turbo_kl3.txt` |
| Reductions | `red_variants.sh`, `red_grain.sh`, `red_pf_nt.sh`, `cldemote_red.sh` | `red_*.txt`, `cldemote_red.txt` |
| FIRST_BETA0, alignment, paper comparison | `noturbo_fb0.sh`, `turbo_paper_cmp.sh` | `noturbo_fb0.txt`, `turbo_paper_cmp.txt` |
| Per-SNC vs shared | `three_snc.sh`, `three_snc_micro.sh`, `die_share.sh`, `bindc.sh`, `snc_kl3*.sh`, `snoop_kl3.sh` | `three_snc_micro.txt`, ... |
| Single-die loss breakdown | `die_analysis.sh`, `die_demand.sh`, `fb_study.sh`, `missmap.sh` (+ `miss_map.py`), `pf_locate.sh`, `wset.sh`, `snc0_*.sh`, `ladder_noturbo.sh` | `die_*.txt`, `fb_study.txt`, `missmap.txt`, `wset.txt`, `snc0_*.txt` |
| Kernel ceiling (L1/L2) | `l1_vs_l2.sh`, `b_in_l1.sh`, `br_sweep_l2.sh`, `cf32_l2.sh`, `breuse_gemm.sh`, `l1reuse*.sh`, `noc_ceiling.sh` | `l1_vs_l2.txt`, `breuse_gemm_noturbo*.txt`, `l1reuse*.txt` |
| Prefetching / sinks / counters | `pf_sweep_8k.sh`, `sink_8k.sh`, `attrib_8k.sh`, `sbatch_perf_8k.sh`, `perf_smoke.sh`, `chunk_8k.sh` | `perf_4224*/`, `attrib_8k.txt`, `chunk_8k.txt` |
