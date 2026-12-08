#!/bin/bash
# KL=3, one K-layer team per SNC die (42 cores each), no C traffic, no reduction: A/B bound per die vs interleaved.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export OMP_NUM_THREADS=126 KMP_AFFINITY=granularity=fine,compact,1,0
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
CPUS="0-41,42-83,85-126"
fpc() { sed -n 's/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p' | tail -1; }
OUT=gnr_8k/snc_kl3
mkdir -p ${OUT}
CTL=/tmp/pc$$; ACK=/tmp/pa$$; rm -f $CTL $ACK; mkfifo $CTL $ACK
SNP="cycles,ocr.reads_to_core.l3_hit,ocr.reads_to_core.l3_miss,ocr.reads_to_core.l3_miss_local,ocr.reads_to_core.snc_cache.hitm,ocr.reads_to_core.snc_cache.hit_with_fwd,l2_lines_in.all,l2_lines_out.non_silent,l2_rqsts.references,l2_rqsts.miss"
# v TAG LAYERS ITERS "ENV" [perf]
v() {
  local r
  if [[ -n $5 ]]; then
    r=$(perf stat -a --per-socket --control fifo:$CTL,$ACK -D -1 -e ${SNP} -o ${OUT}/$1.txt -- \
        env PERF_CTL_FIFO=$CTL PERF_ACK_FIFO=$ACK $4 numactl --interleave=0,1,2 -C ${CPUS} ./sfc_ca_gemm 8192 8192 12288 32 32 32 8 3 $2 $3 0 BF16 1 1 2>&1)
  else
    r=$(env $4 numactl --interleave=0,1,2 -C ${CPUS} ./sfc_ca_gemm 8192 8192 12288 32 32 32 8 3 $2 $3 0 BF16 1 1 2>&1)
  fi
  printf "%-26s layers=%-3s F/c %6s  %s\n" "$1" "$2" "$(echo "$r" | fpc)" "$(echo "$r" | grep -o 'Experiment: A/B slice.*')"
}
SINK="SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1 SFC_CA_GEMM_SKIP_REDUCTION=1"
BIND="SFC_CA_GEMM_EXP_BIND_KLAYERS=1"
echo "### 8192x8192x12288, KL=3 kbf=8 (brcount 16), 126 threads = 3 x 42 per SNC; F/c/core of 1024"
v csink_interleave   1 100 "${SINK}" perf
v csink_bound        1 100 "${SINK} ${BIND}" perf
v csink_bound_absink 1 100 "${SINK} ${BIND} SFC_CA_GEMM_EXP_AB_SINK=1" perf
v csink_interleave   -1 10 "${SINK}"
v csink_bound        -1 10 "${SINK} ${BIND}"
v real_bound_noRed   1 100 "SFC_CA_GEMM_PF_C=1 SFC_CA_GEMM_SKIP_REDUCTION=1 ${BIND}"
v real_bound_full    -1 10 "SFC_CA_GEMM_PF_C=1 ${BIND}"
echo -n "L2-resident ref (126 thr): "; numactl --interleave=0,1,2 -C ${CPUS} ./brgemm_l2 4096 16 30000 3000 1024 2>&1 | grep "FLOPs/cycle" | cut -c24-34
rm -f $CTL $ACK
for f in csink_interleave csink_bound csink_bound_absink; do echo "## $f"; grep -E "^S0" ${OUT}/$f.txt | awk '{print $3, $4}'; done
