#!/bin/bash
# Portable driver (revision 2026): no machine-specific paths. Results go under $HPPCA_PROJECT_DIR (default: the
# current directory)/sim_results. Set PYTHON, HPPCA_RSCRIPT and HPPCA_R_LIBRARY as needed (LFM needs R + mfaces).
# Small-scale mode: HPPCA_SMALL=1 (n=200, p=20, at most 300 EM iterations, 2 replicates).
# Run one task with SLURM_ARRAY_TASK_ID=<k> bash <this script>, or submit as a Slurm array; --list-grid prints the tasks.
# Paper (revised version): Figure 2(B), Web Figure 5(B), Web Appendix E.8, Web Table 7 panel A (AR(1)).
if [[ "${HPPCA_SMALL:-0}" == 1 ]]; then : "${HPPCA_N:=200}" "${HPPCA_P:=20}" "${HPPCA_ITER:=300}" "${HPPCA_NREP:=2}"; fi
#

# ------------------------------------------------------------------
# Paths and script targets
# ------------------------------------------------------------------
WORK_DIR="${HPPCA_PROJECT_DIR:-$PWD}"
SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/ar_dynamics/simulate_and_fit_lds_diag_comparison.py"
SAVE_DIR="$WORK_DIR/sim_results/sim_0318_LDSdiag_cmp"
LOG_DIR="$WORK_DIR/sim_log/log_0318_LDSdiag_cmp"

mkdir -p "$LOG_DIR"
mkdir -p "$SAVE_DIR"

# ------------------------------------------------------------------
# Simulation grids
# ------------------------------------------------------------------
N_SUBJECTS=${HPPCA_N:-1000}
P_FEATURES=${HPPCA_P:-50}

MAX_ITER=${HPPCA_ITER:-50000}
N_CPUS=3
KERNEL_METHOD="gp_rbf_single_ell"
INIT_METHOD="algo2_cs"
NCOMPS_UNI=5   # mFPCA univariate n_components (keep small-ish)

# --- LDS-diag specific ---
RHO_SLOW_LIST=(0.95)                 # near-static factors (first d1 dims)
STABILITY_LIST=(0.3 0.6 0.95)   # dynamic factors (last d2 dims)
MISSING_RATES=(0.1 0.3 0.5)

# (J, d) pairs (you can edit freely)
J_LIST=(5 10)
D_LIST=(2 4)   # aligns with J_LIST, and we set d1=d2=d
SEEDS=($(seq 1 ${HPPCA_NREP:-100}))   # 100 replicates per cell

# ------------------------------------------------------------------
# Build parameter grid
# ------------------------------------------------------------------
param_grid=()
for idx in "${!J_LIST[@]}"; do
  J_SURVEYS=${J_LIST[$idx]}
  LATENT_D=${D_LIST[$idx]}
  for RHO_SLOW in "${RHO_SLOW_LIST[@]}"; do
    for STAB in "${STABILITY_LIST[@]}"; do
      for RATE in "${MISSING_RATES[@]}"; do
        for SEED in "${SEEDS[@]}"; do
          param_grid+=("J=${J_SURVEYS} d=${LATENT_D} rho_slow=${RHO_SLOW} stab=${STAB} rate=${RATE} seed=${SEED}")
        done
      done
    done
  done
done

if [[ "${1:-}" == --list-grid ]]; then
  printf "task\tparams\n"; for k in "${!param_grid[@]}"; do printf "%s\t%s\n" $((k+1)) "${param_grid[$k]}"; done; exit 0
fi
SLURM_ARRAY_TASK_ID="${SLURM_ARRAY_TASK_ID:?set SLURM_ARRAY_TASK_ID or use --list-grid}"
# Print grid size once per array task (cheap sanity check)
if [[ "$SLURM_ARRAY_TASK_ID" -eq 1 ]]; then
  echo "Total grid size = ${#param_grid[@]}"
fi

TASK_INDEX=$((SLURM_ARRAY_TASK_ID - 1))
if (( TASK_INDEX < 0 || TASK_INDEX >= ${#param_grid[@]} )); then
  echo "Error: SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID out of range (1..${#param_grid[@]})"
  exit 1
fi

SELECTED="${param_grid[$TASK_INDEX]}"
J_SURVEYS=""; LATENT_D=""; RHO_SLOW=""; STAB=""; RATE=""; SEED=""

for kv in $SELECTED; do
  case $kv in
    J=*)        J_SURVEYS="${kv#J=}" ;;
    d=*)        LATENT_D="${kv#d=}" ;;
    rho_slow=*) RHO_SLOW="${kv#rho_slow=}" ;;
    stab=*)     STAB="${kv#stab=}" ;;
    rate=*)     RATE="${kv#rate=}" ;;
    seed=*)     SEED="${kv#seed=}" ;;
  esac
done

if [[ -z "$J_SURVEYS" || -z "$LATENT_D" || -z "$RHO_SLOW" || -z "$STAB" || -z "$RATE" || -z "$SEED" ]]; then
  echo "Failed to parse parameters from: $SELECTED" >&2
  exit 2
fi

# ------------------------------------------------------------------
# Logging (match your python tag style)
# ------------------------------------------------------------------
# python tag in my revised script:
# tag = f"LDS_Rho{stability}_Slow{rho_slow}_n{n}_r{rate}_d1{d1}_d2{d2}"
LOG_FILE="$LOG_DIR/LDSdiag_rho${STAB}_slow${RHO_SLOW}_n${N_SUBJECTS}_J${J_SURVEYS}_p${P_FEATURES}_d${LATENT_D}_rate${RATE}_sd${SEED}_km${KERNEL_METHOD}.log"
exec > "$LOG_FILE" 2>&1

echo "Logging to $LOG_FILE"
echo "Params: n=${N_SUBJECTS}, J=${J_SURVEYS}, p=${P_FEATURES}, d1=d2=${LATENT_D}, rho_slow=${RHO_SLOW}, stability=${STAB}, rate=${RATE}, seed=${SEED}"
echo "Host: $(hostname)"
echo "Start time: $(date)"

# ------------------------------------------------------------------
# Environment setup
# ------------------------------------------------------------------
# (environment activation removed: use your own Python environment)
# (environment activation removed: use your own Python environment)
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/src${PYTHONPATH:+:$PYTHONPATH}"
echo "Python: $(command -v "${PYTHON:-python}")"

# ------------------------------------------------------------------
# Run simulation + fitting script
# ------------------------------------------------------------------
CMD=( "${PYTHON:-python}" "$SCRIPT_PATH" \
  --n "$N_SUBJECTS" \
  --J "$J_SURVEYS" \
  --p "$P_FEATURES" \
  --d1 "$LATENT_D" \
  --d2 "$LATENT_D" \
  --rate "$RATE" \
  --stability "$STAB" \
  --rho_slow "$RHO_SLOW" \
  --seed "$SEED" \
  --iter "$MAX_ITER" \
  --n_cpus "$N_CPUS" \
  --kernel_method "$KERNEL_METHOD" \
  --init_method "$INIT_METHOD" \
  --ncomps_uni "$NCOMPS_UNI" \
  --savepath "$SAVE_DIR" )

echo "Running: ${CMD[*]}"
"${CMD[@]}"
STATUS=$?
echo "Python script finished with status $STATUS"
echo "End time: $(date)"

# ------------------------------------------------------------------
# Cleanup
# ------------------------------------------------------------------
# (environment activation removed: use your own Python environment)
echo "Conda environment deactivated."
echo "Job finished."
