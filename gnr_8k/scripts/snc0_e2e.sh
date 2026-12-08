#!/bin/bash
# Run with turbo and deep C-states disabled (fixed core clock). Single-SNC end-to-end accounting: SNC0 (cores 0-41, memory node 0 only).
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 OMP_NUM_THREADS=42
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1 SFC_CA_GEMM_PF_C=1
CTL=/tmp/pc$$; ACK=/tmp/pa$$; rm -f $CTL $ACK; mkfifo $CTL $ACK
EV="-e cycles,l2_lines_in.all,l2_lines_out.non_silent,ocr.reads_to_core.l3_hit,ocr.reads_to_core.l3_miss -e unc_m_cas_count_sch0.rd,unc_m_cas_count_sch1.rd,unc_m_cas_count_sch0.wr,unc_m_cas_count_sch1.wr -e unc_cha_llc_victims.all"
fpc() { sed -n 's/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p' | tail -1; }
# run TAG SIZE KL KBF LAYERS ITERS [env]
run() {
  local tag=$1 S=$2 kl=$3 kbf=$4 L=$5 it=$6 envs=$7
  local cmd="numactl --membind=0 -C 0-41 ./sfc_ca_gemm $S $S $S 32 32 32 $kbf $kl $L $it 0 BF16 1 1"
  local out; out=$(env $envs $cmd 2>&1)
  local nl; nl=$(echo "$out" | sed -n 's/Autocalculated \([0-9]*\) layers.*/\1/p'); nl=${nl:-1}
  local calls=$(( (S / 32) * (S / 32) * (S / 32) / 16 * nl * it ))
  local f1 ghz ms; f1=$(echo "$out" | fpc); ghz=$(echo "$out" | sed -n 's/.*Measured freq \([0-9.]*\) GHz.*/\1/p')
  ms=$(echo "$out" | sed -n 's/^Time is \([0-9.]*\) ms.*/\1/p')
  perf stat -a --per-socket --control fifo:$CTL,$ACK -D -1 ${EV} -x, -o /tmp/s_$$.csv -- env PERF_CTL_FIFO=$CTL PERF_ACK_FIFO=$ACK $envs $cmd > /tmp/o_$$.txt 2>&1
  local f2; f2=$(fpc < /tmp/o_$$.txt); local ms2; ms2=$(sed -n 's/^Time is \([0-9.]*\) ms.*/\1/p' /tmp/o_$$.txt)
  awk -F, -v t="$tag" -v n="$calls" -v f1="$f1" -v f2="$f2" -v g="$ghz" -v nl="$nl" -v sec="$(echo "$ms2 * $it / 1000" | bc -l)" '$1=="S0"{v[$5]=$3} END{
    rd=(v["unc_m_cas_count_sch0.rd"]+v["unc_m_cas_count_sch1.rd"])*64; wr=(v["unc_m_cas_count_sch0.wr"]+v["unc_m_cas_count_sch1.wr"])*64;
    printf "%-30s layers=%-3s F/c %6s (perf %6s) @%s | per call: L2in %5.1f (LLC %5.1f DRAM %5.1f) dirtyout %5.1f LLCvict %5.1f | DRAM rd %5.1f wr %5.1f GB/s\n",
      t, nl, f1, f2, g, v["l2_lines_in.all"]/n, v["ocr.reads_to_core.l3_hit"]/n, v["ocr.reads_to_core.l3_miss"]/n, v["l2_lines_out.non_silent"]/n, v["unc_cha_llc_victims.all"]/n, rd/sec/1e9, wr/sec/1e9}' /tmp/s_$$.csv
  rm -f /tmp/s_$$.csv /tmp/o_$$.txt
}
echo "### F/c of 1024; counters per BRGEMM call (brcount 16); DRAM GB/s on socket 0 (only node 0 used)"
run "4k KL1 kbf8"           4096 1 8 1 400
run "4k KL1 kbf8"           4096 1 8 -1 10
run "4k KL2 kbf4"           4096 2 4 1 400
run "4k KL2 kbf4"           4096 2 4 -1 10
run "4k KL2 kbf4 no-red"    4096 2 4 -1 10 "SFC_CA_GEMM_SKIP_REDUCTION=1"
run "8k KL1 kbf16"          8192 1 16 1 20
run "8k KL1 kbf16"          8192 1 16 -1 3
run "8k KL2 kbf8"           8192 2 8 1 20
run "8k KL2 kbf8"           8192 2 8 -1 3
run "8k KL2 kbf8 no-red"    8192 2 8 -1 3 "SFC_CA_GEMM_SKIP_REDUCTION=1"
rm -f $CTL $ACK
echo "### per-thread layer timing (imbalance / barrier wait)"
for cfg in "4096 1 8 -1 10" "4096 2 4 -1 10" "8192 2 8 -1 3"; do read -r S kl kbf L it <<< "$cfg"
  echo "-- ${S}^3 KL=$kl kbf=$kbf"
  env SFC_CA_GEMM_LAYER_TIMES=1 numactl --membind=0 -C 0-41 ./sfc_ca_gemm $S $S $S 32 32 32 $kbf $kl $L $it 0 BF16 1 1 2>&1 | grep -E "^Avg layer|Measured freq"
done
