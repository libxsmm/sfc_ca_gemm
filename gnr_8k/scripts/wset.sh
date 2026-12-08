#!/bin/bash
# Run with turbo and deep C-states disabled (fixed core clock). Does shrinking the per-thread per-round L2 working set remove the A/B refills?
# SNC0, 8192^3 KL=1, all layers; counters normalized per 1 MFLOP (= one brcount-16 call).
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 OMP_NUM_THREADS=42
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
ITERS=2
CTL=/tmp/pc$$; ACK=/tmp/pa$$; rm -f $CTL $ACK; mkfifo $CTL $ACK
EV="-e cycles,l2_rqsts.references,l2_lines_in.all,l2_lines_out.non_silent,l2_rqsts.all_hwpf,ocr.reads_to_core.l3_miss"
FPC='s/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p'
t() {  # t TAG KBF "env"
  local tag=$1 kbf=$2 envs=$3
  local G="numactl --membind=0 -C 0-41 ./sfc_ca_gemm 8192 8192 8192 32 32 32 $kbf 1 -1 ${ITERS} 0 BF16 1 1"
  local s="" o
  for r in 1 2; do o=$(env $envs $G 2>&1); s="$s $(echo "$o" | sed -n "$FPC" | tail -1)"; done
  local nl; nl=$(echo "$o" | sed -n 's/Autocalculated \([0-9]*\) layers.*/\1/p')
  local mflop=$(( 256 * 256 * 256 * nl * ITERS / 16 ))   # number of 1,048,576-FLOP units
  perf stat -a --per-socket --control fifo:$CTL,$ACK -D -1 ${EV} -x, -o /tmp/a_$$.csv -- env PERF_CTL_FIFO=$CTL PERF_ACK_FIFO=$ACK $envs $G > /dev/null 2>&1
  awk -F, -v t="$tag" -v n="$mflop" -v s="$s" '$1=="S0"{v[$5]=$3} END{k=split(s,a," "); f=0; for(i=1;i<=k;i++) f+=a[i]; f/=k;
    printf "%-34s F/c%s -> %5.0f cyc/MFLOP | per MFLOP: L2 refs %5.0f  L2 fills %5.1f (DRAM %4.1f)  dirty-out %5.1f  HWPF req %5.1f\n",
      t, s, 1048576/f, v["l2_rqsts.references"]/n, v["l2_lines_in.all"]/n, v["ocr.reads_to_core.l3_miss"]/n, v["l2_lines_out.non_silent"]/n, v["l2_rqsts.all_hwpf"]/n}' /tmp/a_$$.csv
  rm -f /tmp/a_$$.csv
}
echo "### brcount (per-round A/B panels per thread: ~2.5 MB at brcount 16)"
t "kbf=8  (brcount 32)"            8  "SFC_CA_GEMM_PF_C=1"
t "kbf=16 (brcount 16)"            16 "SFC_CA_GEMM_PF_C=1"
t "kbf=32 (brcount 8)"             32 "SFC_CA_GEMM_PF_C=1"
t "kbf=64 (brcount 4)"             64 "SFC_CA_GEMM_PF_C=1"
echo "### same, C sink + beta=0 (A/B traffic only)"
t "kbf=16 csink b0"                16 "SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1 SFC_CA_GEMM_FORCE_BETA0=1"
t "kbf=32 csink b0"                32 "SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1 SFC_CA_GEMM_FORCE_BETA0=1"
t "kbf=64 csink b0"                64 "SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1 SFC_CA_GEMM_FORCE_BETA0=1"
echo "### per-thread chunks (all K rounds per chunk of G tiles), brcount 16"
for g in 64 128 256 512; do t "kbf=16 chunk $g" 16 "SFC_CA_GEMM_PF_C=1 SFC_CA_GEMM_THREAD_CHUNK=$g"; done
for g in 64 128 256; do t "kbf=16 chunk $g csink b0" 16 "SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1 SFC_CA_GEMM_FORCE_BETA0=1 SFC_CA_GEMM_THREAD_CHUNK=$g"; done
rm -f $CTL $ACK
