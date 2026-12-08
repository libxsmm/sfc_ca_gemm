#!/bin/bash
# Run with turbo and deep C-states disabled (fixed core clock). Full socket 8192^3: C tiles on the owner's NUMA node vs interleaved; counters per call.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 OMP_NUM_THREADS=128
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1 SFC_CA_GEMM_PF_C=1
CTL=/tmp/pc$$; ACK=/tmp/pa$$; rm -f $CTL $ACK; mkfifo $CTL $ACK
EV="-e cycles,l2_lines_in.all,ocr.reads_to_core.l3_hit,ocr.reads_to_core.snc_cache.hitm,ocr.reads_to_core.snc_cache.hit_with_fwd,ocr.reads_to_core.l3_miss_local"
fpc() { sed -n 's/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p' | tail -1; }
run() {  # run TAG KL KBF [env]
  local tag=$1 kl=$2 kbf=$3 envs=$4
  local cmd="numactl --interleave=0,1,2 -C 0-127 ./sfc_ca_gemm 8192 8192 8192 32 32 32 $kbf $kl -1 5 0 BF16 1 1"
  local out; out=$(env $envs $cmd 2>&1)
  local nl; nl=$(echo "$out" | sed -n 's/Autocalculated \([0-9]*\) layers.*/\1/p')
  local calls=$(( 256 * 256 * 256 / 16 * nl * 5 ))
  perf stat -a --per-socket --control fifo:$CTL,$ACK -D -1 ${EV} -x, -o /tmp/a_$$.csv -- env PERF_CTL_FIFO=$CTL PERF_ACK_FIFO=$ACK $envs $cmd > /dev/null 2>&1
  awk -F, -v t="$tag" -v n="$calls" -v f="$(echo "$out" | fpc)" -v g="$(echo "$out" | sed -n 's/^MEASURE \([0-9.]*\).*/\1/p')" -v b="$(echo "$out" | grep -o 'bound to the owning.*')" '$1=="S0"{v[$5]=$3} END{
    printf "%-26s F/c %6s (%6.1f TF) | per call: L2in %5.1f = own-SNC LLC %5.1f + other-SNC %5.1f (hitm %5.1f fwd %5.1f) + DRAM %4.1f  %s\n",
      t, f, g/1000, v["l2_lines_in.all"]/n, v["ocr.reads_to_core.l3_hit"]/n, (v["ocr.reads_to_core.snc_cache.hitm"]+v["ocr.reads_to_core.snc_cache.hit_with_fwd"])/n,
      v["ocr.reads_to_core.snc_cache.hitm"]/n, v["ocr.reads_to_core.snc_cache.hit_with_fwd"]/n, v["ocr.reads_to_core.l3_miss_local"]/n, b}' /tmp/a_$$.csv
  rm -f /tmp/a_$$.csv
}
for rep in 1 2; do
  run "KL1 kbf16"            1 16
  run "KL1 kbf16 bindC"      1 16 "SFC_CA_GEMM_EXP_BIND_C=1"
  run "KL2 kbf8"             2 8
  run "KL2 kbf8 bindC"       2 8 "SFC_CA_GEMM_EXP_BIND_C=1"
done
rm -f $CTL $ACK
echo "### correctness 2048^3 with bindC"
for kl in 1 2; do env SFC_CA_GEMM_EXP_BIND_C=1 numactl --interleave=0,1,2 -C 0-127 ./sfc_ca_gemm 2048 2048 2048 32 32 32 2 $kl 1 1 1 BF16 1 1 2>&1 | grep -E "Check-norm|bound to"; done
