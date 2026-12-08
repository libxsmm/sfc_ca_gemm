#!/bin/bash
# BKM launcher for sfc_ca_gemm (BF16, K_layers=1, round-major layout, C grouping when C exceeds the LLC).
# Usage: ./bkm_sfc_ca_gemm.sh M N K [n_iters] [cores]
# Optional env: SFC_CA_GEMM_FLOPS_PER_CYCLE (peak per core), LLC_MB (override LLC size), KBF / C_GROUP (override picks),
#               NUMA_NODES (interleave list, default: nodes of cores 0..cores-1)
set -e
M=$1; N=$2; K=$3; ITERS=${4:-10}; CORES=${5:-$(nproc)}
[[ -z $K ]] && { echo "Usage: $0 M N K [n_iters] [cores]"; exit 1; }

Kb=$((K / 32))
# brcount ~32: kbf = Kb/32; K <= 2048 runs a single K round.
KBF=${KBF:-$(( K <= 2048 ? 1 : Kb / 32 ))}

LLC_BYTES=$(( ${LLC_MB:-0} * 1048576 ))
(( LLC_BYTES == 0 )) && LLC_BYTES=$(getconf LEVEL3_CACHE_SIZE 2>/dev/null || echo 0)
C_BYTES=$((M * N * 2))
if [[ -z $C_GROUP ]]; then
  C_GROUP=0
  # Group only when C (>0.7 x LLC) would round-trip DRAM every K round; G*2 KiB tile ~ LLC/4.
  if (( KBF > 1 && LLC_BYTES > 0 && C_BYTES * 10 > LLC_BYTES * 7 )); then
    C_GROUP=1
    while (( C_GROUP * 2 * 2048 <= LLC_BYTES / 4 )); do C_GROUP=$((C_GROUP * 2)); done
  fi
fi

export OMP_NUM_THREADS=$CORES KMP_AFFINITY=granularity=fine,compact,1,0
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
export SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_PF_C=1 SFC_CA_GEMM_C_GROUP=$C_GROUP
# Interleave over all NUMA nodes of the used cores (SNC: e.g. GNR SNC3 socket 0 -> 0,1,2).
NODES=${NUMA_NODES:-$(lscpu -p=CPU,NODE | grep -v '^#' | awk -F, -v c=$CORES '$1 < c {print $2}' | sort -un | paste -sd,)}
echo "BKM: kbf=$KBF C_GROUP=$C_GROUP (C $((C_BYTES >> 20)) MiB, LLC $((LLC_BYTES >> 20)) MiB), $CORES cores, interleave $NODES"
numactl --interleave=$NODES -C 0-$((CORES - 1)) ./sfc_ca_gemm $M $N $K 32 32 32 $KBF 1 -1 $ITERS 0 BF16 1 1
