#!/bin/bash
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export OMP_NUM_THREADS=128 KMP_AFFINITY=granularity=fine,compact,1,0 LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
export SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_PF_C=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
CTL=/tmp/pc$$; ACK=/tmp/pa$$; mkfifo $CTL $ACK
perf stat -a --per-socket --control fifo:$CTL,$ACK -D -1 -e cycles,exe.amx_busy,unc_cha_clockticks,unc_m_cas_count_sch0.rd -M tma_amx_busy,tma_info_system_uncore_frequency -- env PERF_CTL_FIFO=$CTL PERF_ACK_FIFO=$ACK numactl --interleave=0,1,2 -C 0-127 ./sfc_ca_gemm 4096 4096 4096 32 32 32 4 1 -1 20 0 BF16 1 1 2>&1 | grep -vE "^\s*$" | grep -E "MEASURE|S0|S1|elapsed|Events|rror|not supported" | head -30
rm -f $CTL $ACK
