#!/bin/bash
# Conclusive single-SNC study (SNC0: cores 0-41, memory node 0). See brgemm_stream.cpp for the dials.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
CALLS=${CALLS:-300000}
st() {  # st THREADS brcount rounds ab_pairs c_tiles shared [env]
  local thr=$1; shift
  local cpus=$([[ $thr == 1 ]] && echo 0 || echo 0-41)
  env OMP_NUM_THREADS=$thr $6 numactl --membind=0 -C $cpus ./brgemm_stream $1 $2 $3 $4 $5 ${CALLS} $((CALLS / 20)) 2>&1 | grep RESULT | sed 's/RESULT //'
}
# Counters per BRGEMM call (socket 0; CHA 0x33/0x41 = snoop to one core, 0x33/0x82 = eviction snoop to >1 core)
EV="-e cycles,l2_lines_in.all,l2_lines_out.non_silent,l2_lines_out.silent -e uncore_cha/event=0x33,umask=0x41/,uncore_cha/event=0x33,umask=0x82/,unc_cha_llc_victims.all"
cnt() {  # cnt TAG TOTAL_CALLS cmd...
  local tag=$1 calls=$2; shift 2
  perf stat -a --per-socket ${EV} -x, -o /tmp/cnt_$$.csv -- "$@" > /dev/null 2>&1
  awk -F, -v t="$tag" -v n="$calls" '$1=="S0"{v[$4]=$3} END{printf "CNT %-34s per call: L2 in %6.1f  dirty out %6.1f  clean out %6.1f  snp1 %5.2f  snpEvict %5.2f  LLCvict %5.2f\n", t,
    v["l2_lines_in.all"]/n, v["l2_lines_out.non_silent"]/n, v["l2_lines_out.silent"]/n, v["uncore_cha/event=0x33,umask=0x41/"]/n, v["uncore_cha/event=0x33,umask=0x82/"]/n, v["unc_cha_llc_victims.all"]/n}' /tmp/cnt_$$.csv
  rm -f /tmp/cnt_$$.csv
}
stc() {  # counters for brgemm_stream: stc TAG THREADS args... [env]
  local tag=$1 thr=$2; shift 2
  local cpus=$([[ $thr == 1 ]] && echo 0 || echo 0-41)
  cnt "$tag" $(( (CALLS + CALLS / 20) * thr )) env OMP_NUM_THREADS=$thr $6 numactl --membind=0 -C $cpus ./brgemm_stream $1 $2 $3 $4 $5 ${CALLS} $((CALLS / 20))
}

echo "##### A) A/B dial: every call a new A/B panel pair from the pool, C hot, beta=0 (no C read)"
for pairs in 1 4 8 16 24 32 48 64 128; do
  st 42 16 1 $pairs 1 0 STREAM_NO_C_READ=1
  st 1  16 1 $pairs 1 0 STREAM_NO_C_READ=1
  st 42 16 1 $pairs 1 1 STREAM_NO_C_READ=1
done
echo "##### B) C dial: A/B pool 256 KB (L2-hot), 8 K rounds, c_tiles C tiles revisited per round"
for ct in 1 64 128 256 512 1024 2048; do
  st 42 16 8 4 $ct 0
  st 1  16 8 4 $ct 0
done
echo "##### C) GEMM-like: A/B pool + C round trips together"
for cfg in "32 512" "64 512" "64 1024" "128 1024"; do read -r pairs ct <<< "$cfg"
  st 42 16 8 $pairs $ct 0
  st 42 16 8 $pairs $ct 1
done
echo "##### Counters (separate runs)"
stc "A pairs=1   private 42"   42 16 1 1   1 0 STREAM_NO_C_READ=1
stc "A pairs=16  private 42"   42 16 1 16  1 0 STREAM_NO_C_READ=1
stc "A pairs=64  private 42"   42 16 1 64  1 0 STREAM_NO_C_READ=1
stc "A pairs=64  shared  42"   42 16 1 64  1 1 STREAM_NO_C_READ=1
stc "A pairs=128 private 42"   42 16 1 128 1 0 STREAM_NO_C_READ=1
stc "B ctiles=1024 private 42" 42 16 8 4 1024 0
stc "C 64/1024 private 42"     42 16 8 64 1024 0
stc "C 64/1024 shared 42"      42 16 8 64 1024 1

echo "##### D) real GEMM 4096^3 on SNC0 (fits its LLC), KL=1 kbf=8 (brcount 16, 8 rounds), 1 layer"
export OMP_NUM_THREADS=42 SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
GEMM="numactl --membind=0 -C 0-41 ./sfc_ca_gemm 4096 4096 4096 32 32 32 8 1 1 400 0 BF16 1 1"
fpc() { sed -n 's/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p' | tail -1; }
NCALLS=$((128 * 128 * 8 * 400))
CTL=/tmp/pc$$; ACK=/tmp/pa$$; rm -f $CTL $ACK; mkfifo $CTL $ACK
for v in "real|SFC_CA_GEMM_PF_C=1" "real_noPFC|SFC_CA_GEMM_PF_C=0" "csink_beta0|SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1 SFC_CA_GEMM_FORCE_BETA0=1" "absink|SFC_CA_GEMM_PF_C=1 SFC_CA_GEMM_EXP_AB_SINK=1" "both_sinks_beta0|SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1 SFC_CA_GEMM_EXP_AB_SINK=1 SFC_CA_GEMM_FORCE_BETA0=1"; do
  tag=${v%%|*}; envs=${v#*|}
  printf "GEMM %-18s F/c %6s\n" $tag "$(env $envs $GEMM 2>&1 | fpc)"
  perf stat -a --per-socket --control fifo:$CTL,$ACK -D -1 ${EV} -x, -o /tmp/g_$$.csv -- env PERF_CTL_FIFO=$CTL PERF_ACK_FIFO=$ACK $envs $GEMM > /dev/null 2>&1
  awk -F, -v t="GEMM $tag" -v n="$NCALLS" '$1=="S0"{v[$4]=$3} END{printf "CNT %-34s per call: L2 in %6.1f  dirty out %6.1f  clean out %6.1f  snp1 %5.2f  snpEvict %5.2f  LLCvict %5.2f\n", t,
    v["l2_lines_in.all"]/n, v["l2_lines_out.non_silent"]/n, v["l2_lines_out.silent"]/n, v["uncore_cha/event=0x33,umask=0x41/"]/n, v["uncore_cha/event=0x33,umask=0x82/"]/n, v["unc_cha_llc_victims.all"]/n}' /tmp/g_$$.csv
done
rm -f $CTL $ACK /tmp/g_$$.csv
