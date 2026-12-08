#!/bin/bash
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export OMP_NUM_THREADS=126 KMP_AFFINITY=granularity=fine,compact,1,0
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
CPUS="0-41,42-83,85-126"
fpc() { sed -n 's/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p' | tail -1; }
SINK="SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1 SFC_CA_GEMM_SKIP_REDUCTION=1"
BIND="SFC_CA_GEMM_EXP_BIND_KLAYERS=1"
v() { printf "%-30s %6s\n" "$1" "$(env $2 numactl --interleave=0,1,2 -C ${CPUS} ./sfc_ca_gemm 8192 8192 12288 32 32 32 8 3 1 200 0 BF16 1 1 2>&1 | fpc)"; }
for rep in 1 2; do
v "C sink, A/B interleaved"      "${SINK}"
v "C sink, A/B SNC-local"        "${SINK} ${BIND}"
v "C sink, A/B sink (no misses)" "${SINK} ${BIND} SFC_CA_GEMM_EXP_AB_SINK=1"
v "real C, A/B SNC-local, no red" "SFC_CA_GEMM_PF_C=1 SFC_CA_GEMM_SKIP_REDUCTION=1 ${BIND}"
done
