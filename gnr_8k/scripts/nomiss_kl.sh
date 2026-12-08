#!/bin/bash
# Both sinks (no L2 misses), no reduction: does the KL / core layout alone lose throughput?
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
export SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1 SFC_CA_GEMM_EXP_AB_SINK=1 SFC_CA_GEMM_SKIP_REDUCTION=1
fpc() { sed -n 's/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p' | tail -1; }
r() { printf "%-34s %6s\n" "$1" "$(env OMP_NUM_THREADS=$2 numactl --interleave=0,1,2 -C $3 ./sfc_ca_gemm 8192 8192 $4 32 32 32 8 $5 1 $6 0 BF16 1 1 2>&1 | fpc)"; }
r "128thr K=8192  KL=2" 128 0-127 8192 2 200
r "128thr K=8192  KL=1" 128 0-127 8192 1 200
r "126thr K=12288 KL=3" 126 0-41,42-83,85-126 12288 3 100
r "126thr K=12288 KL=1" 126 0-41,42-83,85-126 12288 1 100
r "126thr K=12288 KL=2" 126 0-41,42-83,85-126 12288 2 100
r "128thr K=12288 KL=1" 128 0-127 12288 1 100
r "126thr K=8192  KL=2" 126 0-41,42-83,85-126 8192 2 200
r "126thr K=12288 KL=3 iters=400" 126 0-41,42-83,85-126 12288 3 400
