#!/bin/bash
# Snoop-filter evictions / snoops / L2 evictions per BRGEMM call: no traffic vs A/B only vs A/B + real C (KL=3, 42 cores per SNC).
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export OMP_NUM_THREADS=126 KMP_AFFINITY=granularity=fine,compact,1,0
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1 SFC_CA_GEMM_SKIP_REDUCTION=1
CPUS="0-41,42-83,85-126"
ITERS=100
echo "uncore_cha format:"; ls /sys/bus/event_source/devices/uncore_cha_0/format/ | tr '\n' ' '; echo
for f in event umask umask_ext; do printf "%s=%s " $f "$(cat /sys/bus/event_source/devices/uncore_cha_0/format/$f 2>/dev/null)"; done; echo
OUT=gnr_8k/snoop_kl3; mkdir -p ${OUT}
CTL=/tmp/pc$$; ACK=/tmp/pa$$; rm -f $CTL $ACK; mkfifo $CTL $ACK
CORE="cycles,l2_lines_in.all,l2_lines_out.silent,l2_lines_out.non_silent,l2_rqsts.miss"
declare -A U
U[u1]="uncore_cha/event=0x3d,umask=0x07/,uncore_cha/event=0x51,umask=0x01/,uncore_cha/event=0x5c,umask=0xff/,unc_cha_llc_victims.all"
U[u2]="uncore_cha/event=0x33,umask=0x41/,uncore_cha/event=0x33,umask=0x42/,uncore_cha/event=0x33,umask=0x81/,uncore_cha/event=0x33,umask=0x82/"
U[u3]="uncore_cha/event=0x5c,umask=0x01/,uncore_cha/event=0x5c,umask=0x02/,uncore_cha/event=0x5c,umask=0x04/,uncore_cha/event=0x5c,umask=0x08/"
fpc() { sed -n 's/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p' | tail -1; }
declare -A CFG
CFG[a_none]="SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1 SFC_CA_GEMM_FORCE_BETA0=1 SFC_CA_GEMM_EXP_AB_SINK=1"
CFG[b_ab_only]="SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1 SFC_CA_GEMM_FORCE_BETA0=1 SFC_CA_GEMM_EXP_BIND_KLAYERS=1"
CFG[c_ab_realC]="SFC_CA_GEMM_PF_C=1 SFC_CA_GEMM_EXP_BIND_KLAYERS=1"
RUN="./sfc_ca_gemm 8192 8192 12288 32 32 32 8 3 1 ${ITERS} 0 BF16 1 1"
for c in a_none b_ab_only c_ab_realC; do
  printf "%-12s no-perf F/c %6s\n" $c "$(env ${CFG[$c]} numactl --interleave=0,1,2 -C ${CPUS} ${RUN} 2>&1 | fpc)"
  for u in u1 u2 u3; do
    r=$(perf stat -a --per-socket --control fifo:$CTL,$ACK -D -1 -e ${CORE} -e ${U[$u]} -o ${OUT}/${c}_${u}.txt -- \
        env PERF_CTL_FIFO=$CTL PERF_ACK_FIFO=$ACK ${CFG[$c]} numactl --interleave=0,1,2 -C ${CPUS} ${RUN} 2>&1 | fpc)
    printf "%-12s %s F/c %6s\n" $c $u "$r"
  done
done
rm -f $CTL $ACK
