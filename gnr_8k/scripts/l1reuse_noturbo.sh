#!/bin/bash
# Run with turbo and deep C-states disabled (fixed core clock). L1 reuse of the B panel: multi-M-block calls (bm>32) and m_step tile order; F/c@GHz x2.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 LIBXSMM_X86_AMX_GEMM_STREAMING_A=1
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_PF_C=1
g() { local tag=$1 envs=$2; shift 2; printf "%-48s" "$tag"
  for r in 1 2; do local out; out=$(env $envs "$@" 2>&1)
    printf " %6s@%s" "$(echo "$out" | sed -n 's/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p' | tail -1)" "$(echo "$out" | sed -n 's/.*Measured freq \([0-9.]*\) GHz.*/\1/p' | tail -1)"; done
  echo "  $(echo "$out" | grep -o 'disabled' | head -1)"; }
# s TAG bm bn kbf m_step streamB ampanel
s() { g "$1" "OMP_NUM_THREADS=42 LIBXSMM_X86_AMX_GEMM_STREAMING_B=$6 SFC_CA_GEMM_A_MPANEL=$7" \
        numactl --membind=0 -C 0-41 ./sfc_ca_gemm 4096 4096 4096 $2 $3 32 $4 1 1 400 0 BF16 $5 1; }
echo "### SNC0 4096^3 KL=1, 1 layer (brcount = 128/kbf)"
s "ref bm32 br16 sB1 Ampanel"              32 32  8 1 1 1
s "ref bm32 br16 sB0 Ampanel"              32 32  8 1 0 1
s "ref bm32 br16 sB0 noAmpanel"            32 32  8 1 0 0
for bm in 64 128; do for kbf in 8 16; do for sb in 1 0; do
  s "bm$bm br$((128 / kbf)) sB$sb (B reused in-call)" $bm 32 $kbf 1 $sb 0
done; done; done
for kbf in 13 16; do for ms in 2 4 8; do
  s "bm32 kbf$kbf m_step$ms sB0 Ampanel"   32 32 $kbf $ms 0 1
done; done
echo "### full socket 8192^3 KL=2, 128 thr, interleave, all layers, 20 iters"
f() { g "$1" "OMP_NUM_THREADS=128 LIBXSMM_X86_AMX_GEMM_STREAMING_B=$6 SFC_CA_GEMM_A_MPANEL=$7" \
        numactl --interleave=0,1,2 -C 0-127 ./sfc_ca_gemm 8192 8192 8192 $2 $3 32 $4 2 -1 20 0 BF16 $5 1; }
f "ref bm32 kbf8 sB0 Ampanel"   32 32 8 1 0 1
f "bm64 kbf8 sB0"               64 32 8 1 0 0
f "bm128 kbf8 sB0"             128 32 8 1 0 0
f "bm64 kbf16 sB0"              64 32 16 1 0 0
f "bm128 kbf16 sB0"            128 32 16 1 0 0
