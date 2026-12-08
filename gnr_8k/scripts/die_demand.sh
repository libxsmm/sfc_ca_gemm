#!/bin/bash
# Run with turbo and deep C-states disabled (fixed core clock). Demand vs HW-prefetch L2 misses per BRGEMM call for the die_analysis ladder rungs.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 OMP_NUM_THREADS=42
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
ITERS=3
GEMM="numactl --membind=0 -C 0-41 ./sfc_ca_gemm 8192 8192 8192 32 32 32 16 1 -1 ${ITERS} 0 BF16 1 1"
CTL=/tmp/pc$$; ACK=/tmp/pa$$; rm -f $CTL $ACK; mkfifo $CTL $ACK
EV="-e cycles,l2_rqsts.miss,l2_rqsts.demand_data_rd_miss,l2_rqsts.hwpf_miss,l2_rqsts.swpf_miss,l2_rqsts.rfo_miss,l2_lines_out.useless_hwpf"
EV2="-e cycles,offcore_requests_outstanding.cycles_with_demand_data_rd,offcore_requests_outstanding.demand_data_rd,offcore_requests.demand_data_rd,l2_rqsts.all_hwpf"
cnt() {
  local tag=$1 envs=$2
  local nl; nl=$(env $envs $GEMM 2>&1 | sed -n 's/Autocalculated \([0-9]*\) layers.*/\1/p')
  local calls=$(( 256 * 256 * 16 * nl * ITERS ))
  perf stat -a --per-socket --control fifo:$CTL,$ACK -D -1 ${EV} -x, -o /tmp/a_$$.csv -- env PERF_CTL_FIFO=$CTL PERF_ACK_FIFO=$ACK $envs $GEMM > /dev/null 2>&1
  perf stat -a --per-socket --control fifo:$CTL,$ACK -D -1 ${EV2} -x, -o /tmp/b_$$.csv -- env PERF_CTL_FIFO=$CTL PERF_ACK_FIFO=$ACK $envs $GEMM > /dev/null 2>&1
  cat /tmp/a_$$.csv | awk -F, -v t="$tag" -v n="$calls" '$1=="S0"{v[$5]=$3} END{
    printf "%-34s per call: L2 miss %5.1f = demand-rd %5.1f + HWPF %5.1f + SWPF %5.1f + RFO %5.1f | useless HWPF %4.1f", t,
      v["l2_rqsts.miss"]/n, v["l2_rqsts.demand_data_rd_miss"]/n, v["l2_rqsts.hwpf_miss"]/n, v["l2_rqsts.swpf_miss"]/n, v["l2_rqsts.rfo_miss"]/n, v["l2_lines_out.useless_hwpf"]/n}'
  awk -F, -v n="$calls" '$1=="S0"{v[$5]=$3} END{
    printf " | demand-rd offcore: %5.1f req/call, avg latency %5.0f cyc, %5.1f cyc/call with >=1 outstanding | HWPF req/call %6.1f\n",
      v["offcore_requests.demand_data_rd"]/n, v["offcore_requests_outstanding.demand_data_rd"]/v["offcore_requests.demand_data_rd"],
      v["offcore_requests_outstanding.cycles_with_demand_data_rd"]/n, v["l2_rqsts.all_hwpf"]/n}' /tmp/b_$$.csv
  rm -f /tmp/a_$$.csv /tmp/b_$$.csv
}
cnt "G0 A/B sink, C sink, beta=0"      "SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_AB_SINK=1 SFC_CA_GEMM_EXP_C_SINK=1 SFC_CA_GEMM_FORCE_BETA0=1"
cnt "G1 A/B sink, C sink, beta=1"      "SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_AB_SINK=1 SFC_CA_GEMM_EXP_C_SINK=1"
cnt "G2 A/B sink, real C"              "SFC_CA_GEMM_PF_C=1 SFC_CA_GEMM_EXP_AB_SINK=1"
cnt "G3 real A/B, C sink, beta=1"      "SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1"
cnt "G5 real"                          "SFC_CA_GEMM_PF_C=1"
cnt "G6 real, no PF_C"                 "SFC_CA_GEMM_PF_C=0"
cnt "G7 real, streamB=0"               "SFC_CA_GEMM_PF_C=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0"
rm -f $CTL $ACK
