#!/bin/bash
# Single-SNC study v2 (SNC0: cores 0-41, memory node 0): calibrated A/B fill-rate dial vs. data source, then map the real GEMM.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
CALLS=${CALLS:-200000}
EV="-e cycles,l2_lines_in.all,l2_lines_out.non_silent,ocr.reads_to_core.l3_hit,ocr.reads_to_core.l3_miss -e uncore_cha/event=0x33,umask=0x41,name=snp1/,uncore_cha/event=0x33,umask=0x82,name=snpevict/,unc_cha_llc_victims.all"
pc() {  # pc TAG NCALLS cmd... : run under perf, print counters per BRGEMM call
  local tag=$1 n=$2; shift 2
  perf stat -a --per-socket ${EV} -x, -o /tmp/c_$$.csv -- "$@" > /dev/null 2>&1
  awk -F, -v t="$tag" -v n="$n" '$1=="S0"{v[$5]=$3} END{printf "   CNT %-26s /call: L2in %6.1f (LLC %6.1f DRAM %6.1f) dirtyout %5.1f snp1 %5.2f snpEvict %5.2f LLCvict %5.2f\n", t,
    v["l2_lines_in.all"]/n, v["ocr.reads_to_core.l3_hit"]/n, v["ocr.reads_to_core.l3_miss"]/n, v["l2_lines_out.non_silent"]/n, v["snp1"]/n, v["snpevict"]/n, v["unc_cha_llc_victims.all"]/n}' /tmp/c_$$.csv
  rm -f /tmp/c_$$.csv
}
# dial THREADS COLD_PAIRS SHARED EVERY TAG
dial() {
  local thr=$1 cp=$2 sh=$3 k=$4 tag=$5 cpus
  cpus=$([[ $thr == 1 ]] && echo 0 || echo 0-41)
  local cmd="env OMP_NUM_THREADS=$thr STREAM_NO_C_READ=1 STREAM_COLD_PAIRS=$cp STREAM_COLD_EVERY=$k numactl --membind=0 -C $cpus ./brgemm_stream 16 1 4 1 $sh ${CALLS} $((CALLS / 20))"
  local r; r=$($cmd 2>&1 | grep RESULT)
  printf "%-22s T=%-2s fills/call(nominal)=%-5s F/c %6s cyc/call %6s\n" "$tag" $thr $((1024 / k)) \
    "$(echo "$r" | sed -n 's/.*F\/c=\([0-9.]*\).*/\1/p')" "$(echo "$r" | sed -n 's/.*cyc\/call=\([0-9]*\).*/\1/p')"
  [[ -n $COUNT ]] && pc "$tag k=$k" $(( (CALLS + CALLS / 20) * thr )) $cmd
}
echo "##### Calibrated dial: hot A/B (256 KB) + hot C (beta=0); every k-th call takes a cold A/B pair"
echo "##### cold sources: privDRAM = 64 MB/thread (2.7 GB total), privLLC = 2.5 MB/thread (105 MB total), sharedLLC = 96 MB shared"
for k in 64 32 16 8 4 2 1; do
  COUNT=1 dial 42 1024 0 $k privDRAM
  COUNT=1 dial 42 40   0 $k privLLC
  COUNT=1 dial 42 1536 1 $k sharedLLC
  dial 1 1024 0 $k privDRAM_1core
  dial 1 40   0 $k privLLC_1core
done

echo "##### Real GEMM 4096^3 on SNC0 (A,B,C = 32 MB each), KL=1 kbf=8 (brcount 16, 8 rounds), 1 layer, 400 iters"
export OMP_NUM_THREADS=42 SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
GEMM="numactl --membind=0 -C 0-41 ./sfc_ca_gemm 4096 4096 4096 32 32 32 8 1 1 400 0 BF16 1 1"
NCALLS=$((128 * 128 * 8 * 400))
CTL=/tmp/pc$$; ACK=/tmp/pa$$; rm -f $CTL $ACK; mkfifo $CTL $ACK
for v in "real|SFC_CA_GEMM_PF_C=1" "csink_beta0|SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1 SFC_CA_GEMM_FORCE_BETA0=1" "absink|SFC_CA_GEMM_PF_C=1 SFC_CA_GEMM_EXP_AB_SINK=1" "both_sinks_beta0|SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1 SFC_CA_GEMM_EXP_AB_SINK=1 SFC_CA_GEMM_FORCE_BETA0=1"; do
  tag=${v%%|*}; envs=${v#*|}
  printf "GEMM %-18s F/c %6s\n" $tag "$(env $envs $GEMM 2>&1 | sed -n 's/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p' | tail -1)"
  perf stat -a --per-socket --control fifo:$CTL,$ACK -D -1 ${EV} -x, -o /tmp/g_$$.csv -- env PERF_CTL_FIFO=$CTL PERF_ACK_FIFO=$ACK $envs $GEMM > /dev/null 2>&1
  awk -F, -v t="GEMM $tag" -v n="$NCALLS" '$1=="S0"{v[$5]=$3} END{printf "   CNT %-26s /call: L2in %6.1f (LLC %6.1f DRAM %6.1f) dirtyout %5.1f snp1 %5.2f snpEvict %5.2f LLCvict %5.2f\n", t,
    v["l2_lines_in.all"]/n, v["ocr.reads_to_core.l3_hit"]/n, v["ocr.reads_to_core.l3_miss"]/n, v["l2_lines_out.non_silent"]/n, v["snp1"]/n, v["snpevict"]/n, v["unc_cha_llc_victims.all"]/n}' /tmp/g_$$.csv
done
rm -f $CTL $ACK /tmp/g_$$.csv
