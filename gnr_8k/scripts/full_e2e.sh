#!/bin/bash
# Run with turbo and deep C-states disabled (fixed core clock). Full-socket end-to-end accounting (cores 0-127, memory interleaved over nodes 0-2).
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 OMP_NUM_THREADS=128
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1 SFC_CA_GEMM_PF_C=1
CTL=/tmp/pc$$; ACK=/tmp/pa$$; rm -f $CTL $ACK; mkfifo $CTL $ACK
EV1="-e cycles,l2_lines_in.all,l2_lines_out.non_silent,ocr.reads_to_core.l3_hit,ocr.reads_to_core.l3_miss -e unc_m_cas_count_sch0.rd,unc_m_cas_count_sch1.rd,unc_m_cas_count_sch0.wr,unc_m_cas_count_sch1.wr"
EV2="-e cycles,ocr.reads_to_core.snc_cache.hitm,ocr.reads_to_core.snc_cache.hit_with_fwd,ocr.reads_to_core.l3_miss_local"
fpc() { sed -n 's/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p' | tail -1; }
run() {  # run TAG KL KBF [env]
  local tag=$1 kl=$2 kbf=$3 envs=$4
  local cmd="numactl --interleave=0,1,2 -C 0-127 ./sfc_ca_gemm 8192 8192 8192 32 32 32 $kbf $kl -1 5 0 BF16 1 1"
  local out; out=$(env $envs $cmd 2>&1)
  local nl; nl=$(echo "$out" | sed -n 's/Autocalculated \([0-9]*\) layers.*/\1/p')
  local calls=$(( 256 * 256 * 256 / 16 * nl * 5 ))
  local ms; ms=$(echo "$out" | sed -n 's/^Time is \([0-9.]*\) ms.*/\1/p')
  perf stat -a --per-socket --control fifo:$CTL,$ACK -D -1 ${EV1} -x, -o /tmp/a_$$.csv -- env PERF_CTL_FIFO=$CTL PERF_ACK_FIFO=$ACK $envs $cmd > /dev/null 2>&1
  perf stat -a --per-socket --control fifo:$CTL,$ACK -D -1 ${EV2} -x, -o /tmp/b_$$.csv -- env PERF_CTL_FIFO=$CTL PERF_ACK_FIFO=$ACK $envs $cmd > /dev/null 2>&1
  cat /tmp/a_$$.csv /tmp/b_$$.csv | awk -F, -v t="$tag" -v n="$calls" -v f="$(echo "$out" | fpc)" -v sec="$(echo "$ms * 5 / 1000" | bc -l)" '$1=="S0"{v[$5]=$3} END{
    rd=(v["unc_m_cas_count_sch0.rd"]+v["unc_m_cas_count_sch1.rd"])*64; wr=(v["unc_m_cas_count_sch0.wr"]+v["unc_m_cas_count_sch1.wr"])*64;
    printf "%-22s F/c %6s | per call: L2in %5.1f = own-SNC LLC %5.1f + other-SNC LLC %5.1f (hitm %5.1f fwd %5.1f) + DRAM %5.1f | dirtyout %5.1f | DRAM rd %5.1f wr %5.1f GB/s\n",
      t, f, v["l2_lines_in.all"]/n, v["ocr.reads_to_core.l3_hit"]/n, (v["ocr.reads_to_core.snc_cache.hitm"]+v["ocr.reads_to_core.snc_cache.hit_with_fwd"])/n,
      v["ocr.reads_to_core.snc_cache.hitm"]/n, v["ocr.reads_to_core.snc_cache.hit_with_fwd"]/n, v["ocr.reads_to_core.l3_miss_local"]/n, v["l2_lines_out.non_silent"]/n, rd/sec/1e9, wr/sec/1e9}'
  rm -f /tmp/a_$$.csv /tmp/b_$$.csv
}
echo "### full socket 8192^3, all layers, F/c of 1024 (no perf); counters per BRGEMM call (brcount 16)"
run "KL1 kbf16" 1 16
run "KL2 kbf8" 2 8
run "KL2 kbf8 no-red" 2 8 "SFC_CA_GEMM_SKIP_REDUCTION=1"
rm -f $CTL $ACK
echo "### per-thread layer timing"
for cfg in "1 16" "2 8"; do read -r kl kbf <<< "$cfg"
  echo -n "KL=$kl kbf=$kbf: "; env SFC_CA_GEMM_LAYER_TIMES=1 numactl --interleave=0,1,2 -C 0-127 ./sfc_ca_gemm 8192 8192 8192 32 32 32 $kbf $kl -1 5 0 BF16 1 1 2>&1 | grep -E "^Avg layer"
done
