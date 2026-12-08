#!/bin/bash
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 OMP_NUM_THREADS=42 LIBXSMM_X86_AMX_GEMM_STREAMING_A=1
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
r() { printf "%-36s" "$1"; for i in 1 2; do printf " %6s" "$(env $2 numactl --membind=0 -C 0-41 ./sfc_ca_gemm 8192 8192 8192 32 32 32 16 1 -1 2 0 BF16 $3 1 2>&1 | sed -n 's/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p')"; done; echo; }
r "sB1 PF_C=1 m1 (baseline)"  "LIBXSMM_X86_AMX_GEMM_STREAMING_B=1 SFC_CA_GEMM_PF_C=1" 1
r "sB0 PF_C=1 m1"             "LIBXSMM_X86_AMX_GEMM_STREAMING_B=0 SFC_CA_GEMM_PF_C=1" 1
r "sB0 PF_C=0 m1"             "LIBXSMM_X86_AMX_GEMM_STREAMING_B=0 SFC_CA_GEMM_PF_C=0" 1
r "sB0 PF_C=1 m2"             "LIBXSMM_X86_AMX_GEMM_STREAMING_B=0 SFC_CA_GEMM_PF_C=1" 2
r "sB0 PF_C=0 m2"             "LIBXSMM_X86_AMX_GEMM_STREAMING_B=0 SFC_CA_GEMM_PF_C=0" 2
