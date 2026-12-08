#!/bin/bash
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 OMP_NUM_THREADS=42
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_PF_C=1 SFC_CA_GEMM_A_MPANEL=1
s() { printf "%-34s" "$1"; for r in 1 2; do printf " %6s" "$(env LIBXSMM_X86_AMX_GEMM_STREAMING_A=$2 LIBXSMM_X86_AMX_GEMM_STREAMING_B=$3 numactl --membind=0 -C 0-41 ./sfc_ca_gemm 4096 4096 4096 32 32 32 8 1 1 400 0 BF16 $4 $5 2>&1 | sed -n 's/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p')"; done; echo; }
echo "### SNC0 4096^3 KL=1 kbf=8 (brcount 16), F/c x2"
s "sA1 sB1 m1 n1 (old default)" 1 1 1 1
s "sA1 sB0 m1 n1"               1 0 1 1
s "sA0 sB1 m1 n1"               0 1 1 1
s "sA0 sB0 m1 n1"               0 0 1 1
s "sA1 sB0 m2 n1"               1 0 2 1
s "sA0 sB1 m1 n2"               0 1 1 2
s "sA0 sB1 m1 n4"               0 1 1 4
