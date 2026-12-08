#!/bin/bash
# Launch SFC-CA BF16 GEMM on one GNR socket (Xeon 6980P, SNC3: nodes 0/1/2 = cores 0-41 / 42-84 / 85-127) with the
# best known settings (gnr_8k/*.txt, README_GNR_DEPLOY.md). Run inside an allocation from the repository root or anywhere:
#   srun -p <partition> -N1 -n1 -c512 --cpu-bind=none --exclusive deploy/gnr/run_best.sh kl3 8192 8192 8192
#   (for stable comparisons, ask for nodes with turbo and deep C-states disabled)
# Modes:
#   kl3  M N K [kbf]  one GEMM on 126 cores, K split into 3 layers, one per SNC (default; best for 8k^3: 117 TF turbo)
#   kl2  M N K [kbf]  one GEMM on 128 cores, 2 K-layers, interleaved memory (previous best, 113 TF)
#   snc  M N K [kbf]  three independent GEMMs, one per SNC (42 cores, SNC-local memory) -> upper bound for kl3
#   snc0 M N K [kbf]  one GEMM on SNC0 only (42 cores, node 0 memory)
# Env: ITERS (default 5), CHECK=1 (correctness check vs reference GEMM; use small sizes), EXTRA_ENV="VAR=val ..." (overrides),
#      BIN (default ./sfc_ca_gemm), ONEAPI_VARS.
set -eo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
# shellcheck disable=SC1090
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
MODE=${1:-kl3}; M=${2:-8192}; N=${3:-8192}; K=${4:-8192}; KBF_IN=${5:-}
ITERS=${ITERS:-5}; CHECK=${CHECK:-0}; BIN=${BIN:-./sfc_ca_gemm}
[[ -x $BIN ]] || { echo "$BIN not found: run deploy/gnr/build.sh first"; exit 1; }

# Settings shared by all modes (each one measured on GNR, see README_GNR_DEPLOY.md):
export KMP_AFFINITY=granularity=fine,compact,1,0
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024                 # AMX BF16 peak per core and cycle (% of peak at measured clock)
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1               # streaming tile loads for A
export LIBXSMM_X86_AMX_GEMM_STREAMING_B=0               # B tiles are reused by SFC neighbours: keep them (+3-4%)
export SFC_CA_GEMM_ROUND_MAJOR=1                        # A/B of one K round contiguous across panels
export SFC_CA_GEMM_C_SFC=1                              # C tiles stored in SFC order
export SFC_CA_GEMM_A_MPANEL=1                           # contiguous 1 KB AMX A tiles (needs the libxsmm patch)
export SFC_CA_GEMM_PF_C=0                               # C prefetch off: conflicts with the fused C conversion
export LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=1               # old BF16 C converted during the BR loop (libxsmm patch)
export LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT_SPAN=8          # spread over 8 BR iterations
export SFC_CA_GEMM_FIRST_BETA0=1                        # K round 0: BETA_0 BRGEMM instead of zeroing C (+2-3%)

Kb=$((K / 32))
pick_kbf() {  # aim at ~16 K blocks (brcount) per BRGEMM call
  local kb_layer=$(( (Kb + $1 - 1) / $1 ))
  local k=$(( (kb_layer + 8) / 16 )); (( k < 1 )) && k=1; echo $k
}
fpc() { awk '/^Uneven/{print "  " $0} /^Time is/{print "  " $0} /^Measured freq/{print "  " $0} /^Check-norm/{print "  " $0}'; }

case $MODE in
  kl3)
    KBF=${KBF_IN:-$(pick_kbf 3)}
    export OMP_NUM_THREADS=126 SFC_CA_GEMM_EXP_BIND_KLAYERS=1 SFC_CA_GEMM_EXP_BIND_C=1 SFC_CA_GEMM_REDUCTION=owner SFC_CA_GEMM_RED_GRAIN=128
    echo "kl3: ${M}x${N}x${K} kbf=$KBF K_layers=3 m_step=2, 126 cores (42 per SNC; cores 84 and 127 idle)"
    env $EXTRA_ENV numactl --interleave=0,1,2 -C 0-41,42-83,85-126 $BIN $M $N $K 32 32 32 $KBF 3 -1 $ITERS $CHECK BF16 2 1 2>&1 | fpc ;;
  kl2)
    KBF=${KBF_IN:-$(pick_kbf 2)}
    export OMP_NUM_THREADS=128 SFC_CA_GEMM_REDUCTION=owner SFC_CA_GEMM_RED_GRAIN=128
    echo "kl2: ${M}x${N}x${K} kbf=$KBF K_layers=2 m_step=1, 128 cores"
    env $EXTRA_ENV numactl --interleave=0,1,2 -C 0-127 $BIN $M $N $K 32 32 32 $KBF 2 -1 $ITERS $CHECK BF16 1 1 2>&1 | fpc ;;
  snc)
    KBF=${KBF_IN:-$(pick_kbf 1)}
    export OMP_NUM_THREADS=42
    echo "snc: three independent ${M}x${N}x${K} GEMMs (kbf=$KBF K_layers=1 m_step=2), one per SNC"
    CPUS=("0-41" "42-83" "85-126"); tmp=$(mktemp -d)
    for n in 0 1 2; do (env $EXTRA_ENV numactl --membind=$n -C ${CPUS[$n]} $BIN $M $N $K 32 32 32 $KBF 1 -1 $ITERS $CHECK BF16 2 1 > "$tmp/$n" 2>&1) & done; wait
    for n in 0 1 2; do echo " SNC$n:"; fpc < "$tmp/$n"; done; rm -rf "$tmp" ;;
  snc0)
    KBF=${KBF_IN:-$(pick_kbf 1)}
    export OMP_NUM_THREADS=42
    echo "snc0: ${M}x${N}x${K} kbf=$KBF K_layers=1 m_step=2 on cores 0-41, memory node 0"
    env $EXTRA_ENV numactl --membind=0 -C 0-41 $BIN $M $N $K 32 32 32 $KBF 1 -1 $ITERS $CHECK BF16 2 1 2>&1 | fpc ;;
  *) sed -n '2,14p' "$0"; exit 1 ;;
esac
