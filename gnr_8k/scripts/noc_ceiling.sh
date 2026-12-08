#!/bin/bash
# No C reads (beta=0 every call, no zeroing) and C stores into a hot sink: GEMM vs the matching L2-resident BRGEMM.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
export SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1 SFC_CA_GEMM_SKIP_REDUCTION=1 SFC_CA_GEMM_FORCE_BETA0=1
fpc() { sed -n 's/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p' | tail -1; }
S="0-41,42-83,85-126"
g() { printf "%-46s %6s\n" "$1" "$(env $2 numactl --interleave=0,1,2 -C $3 ./sfc_ca_gemm 8192 8192 $4 32 32 32 8 $5 1 200 0 BF16 1 1 2>&1 | fpc)"; }
for rep in 1 2; do
  echo -n "L2-ref beta0 brcount=16 (1 round, K=512), 126 thr: "; OMP_NUM_THREADS=126 numactl --interleave=0,1,2 -C $S ./brgemm_l2 512 16 300000 30000 1024 2>&1 | grep FLOPs/cycle | cut -c24-34
  echo -n "L2-ref beta0 brcount=16 (1 round, K=512), 128 thr: "; OMP_NUM_THREADS=128 numactl --interleave=0,1,2 -C 0-127 ./brgemm_l2 512 16 300000 30000 1024 2>&1 | grep FLOPs/cycle | cut -c24-34
  OMP_NUM_THREADS=126 g "KL3/SNC: no C, A/B SNC-local"  "SFC_CA_GEMM_EXP_BIND_KLAYERS=1" $S 12288 3
  OMP_NUM_THREADS=126 g "KL3/SNC: no C, A/B interleaved" "" $S 12288 3
  OMP_NUM_THREADS=126 g "KL3/SNC: no C, no A/B misses"  "SFC_CA_GEMM_EXP_AB_SINK=1" $S 12288 3
  OMP_NUM_THREADS=128 g "8k KL2 128thr: no C"            "" 0-127 8192 2
  OMP_NUM_THREADS=128 g "8k KL2 128thr: no C, no A/B misses" "SFC_CA_GEMM_EXP_AB_SINK=1" 0-127 8192 2
done
