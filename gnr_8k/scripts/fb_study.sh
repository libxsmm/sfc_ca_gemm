#!/bin/bash
# Run with turbo and deep C-states disabled (fixed core clock). L1D fill-buffer occupancy / FB-full / L2-stall per rung (SNC0, 8192^3 KL=1 kbf=16) + microbench.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 OMP_NUM_THREADS=42
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
GEMM="numactl --membind=0 -C 0-41 ./sfc_ca_gemm 8192 8192 8192 32 32 32 16 1 -1 2 0 BF16 1 1"
MB="numactl --membind=0 -C 0-41 ./brgemm_stream"
CTL=/tmp/pc$$; ACK=/tmp/pa$$; rm -f $CTL $ACK; mkfifo $CTL $ACK
EV="-e cycles,l1d_pend_miss.pending,l1d_pend_miss.pending_cycles,l1d_pend_miss.fb_full,l1d_pend_miss.l2_stalls,memory_activity.stalls_l1d_miss,l1d.replacement,exe.amx_busy"
rep() {  # rep TAG CSV
  awk -F, -v t="$1" '$1=="S0"{v[$5]=$3} END{c=v["cycles"];
    printf "%-44s avg outstanding L1D misses %5.1f | cycles: >=1 pending %4.1f%%  FB full %4.1f%%  L2 stall %4.1f%%  stall-on-L1D-miss %4.1f%%  AMX busy %4.1f%% | L1D repl/kcyc %5.1f\n",
      t, v["l1d_pend_miss.pending"]/c, 100*v["l1d_pend_miss.pending_cycles"]/c, 100*v["l1d_pend_miss.fb_full"]/c, 100*v["l1d_pend_miss.l2_stalls"]/c,
      100*v["memory_activity.stalls_l1d_miss"]/c, 100*v["exe.amx_busy"]/c, 1000*v["l1d.replacement"]/c}' $2
}
g() { perf stat -a --per-socket --control fifo:$CTL,$ACK -D -1 ${EV} -x, -o /tmp/g_$$.csv -- env PERF_CTL_FIFO=$CTL PERF_ACK_FIFO=$ACK $2 $GEMM > /dev/null 2>&1; rep "$1" /tmp/g_$$.csv; }
m() { local tag=$1 envs=$2; shift 2; perf stat -a --per-socket ${EV} -x, -o /tmp/m_$$.csv -- env $envs $MB "$@" > /dev/null 2>&1; rep "$tag" /tmp/m_$$.csv; }
echo "### microbench (whole run incl. short init)"
m "MB A+B in L1 (brcount 10, no streaming)"        "STREAM_NO_C_READ=1 LIBXSMM_X86_AMX_GEMM_STREAMING_A=0 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0" 10 1 1 1 0 2000000 200000
m "MB A/B in L2, C hot, beta=0 (68% ref)"          "STREAM_NO_C_READ=1" 16 1 4 1 0 1000000 100000
m "MB + 16 rounds zero+beta=1"                     "" 16 16 4 1 0 1000000 100000
m "MB A/B 43 LLC fills/call, beta=0"               "STREAM_NO_C_READ=1 STREAM_COLD_PAIRS=1536 STREAM_COLD_EVERY=24" 16 1 4 1 1 1000000 100000
echo "### GEMM ladder (timed loop only)"
g "G0 A/B sink, C sink, beta=0"     "SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_AB_SINK=1 SFC_CA_GEMM_EXP_C_SINK=1 SFC_CA_GEMM_FORCE_BETA0=1"
g "G1 A/B sink, C sink, beta=1"     "SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_AB_SINK=1 SFC_CA_GEMM_EXP_C_SINK=1"
g "G2 A/B sink, real C"             "SFC_CA_GEMM_PF_C=1 SFC_CA_GEMM_EXP_AB_SINK=1"
g "G3 real A/B, C sink, beta=1"     "SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1"
g "G5 real"                         "SFC_CA_GEMM_PF_C=1"
g "G5 real + whole-panel SW prefetch" "SFC_CA_GEMM_PF_C=1 SFC_CA_GEMM_PF_AB=1"
rm -f $CTL $ACK /tmp/g_$$.csv /tmp/m_$$.csv
