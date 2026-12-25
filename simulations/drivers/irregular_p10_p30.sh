#!/usr/bin/env bash
# Portable driver (revision 2026): no machine-specific paths. Results go under $HPPCA_PROJECT_DIR (default: the
# current directory)/sim_results. Set PYTHON, HPPCA_RSCRIPT and HPPCA_R_LIBRARY as needed (LFM needs R + mfaces).
# Small-scale mode: HPPCA_SMALL=1 (n=200, p=20, at most 300 EM iterations, 2 replicates).
# Run one task with SLURM_ARRAY_TASK_ID=<k> bash <this script>, or submit as a Slurm array; --list-grid prints the tasks.
# Paper (revised version): Web Appendix E.7, Web Table 6, Web Figure 6 (p = 10, 30).
if [[ "${HPPCA_SMALL:-0}" == 1 ]]; then : "${HPPCA_N:=200}" "${HPPCA_P:=20}" "${HPPCA_ITER:=300}" "${HPPCA_NREP:=2}"; fi

# The irregular_p50.sh design with p in {10, 30} instead of p=50.
# Same settings otherwise: 2 p x 3 rates x 2 paired panels x 100 seeds = 1200.
# LFM shared-process count L is capped at floor((p-1)/2) (p=10: L<=4).
# NEW experiment: writes to its own batch folder sim_results/irregular_p10_p30_20261117_section3_2
# (not that of irregular_p50.sh); grid and submission record in its _submission/.
# Each task generates one NEW dataset and runs all five methods sequentially.
# The shared input NPZ/time CSV exist only in node-local temp ($TMPDIR) and are
# removed at task end (also on failure; regenerable from the seed). Metric rows,
# small parameter estimates, seeds, dataset hashes and logs are kept.
# PPCA_iid is a comparator name; there is no IID data-generating scenario.
# No dependency on hppca_regular.sh/lfm_regular.sh: their regular-time responses cannot be reused here.
# 32G is provisional, not a measured full-scale FDApy resource requirement.
# This file does not submit jobs. Inspect without fitting or writing outputs:
#   bash simulations/drivers/irregular_p10_p30.sh --list-grid
#   bash simulations/drivers/irregular_p10_p30.sh --dry-run 301
set -euo pipefail

PROJECT_DIR="${HPPCA_PROJECT_DIR:-$PWD}"
PACKAGE_DIR="${HPPCA_PACKAGE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON_BIN="${PYTHON:-python}"
RSCRIPT_BIN="${HPPCA_RSCRIPT:-Rscript}"
R_LIBRARY="${HPPCA_R_LIBRARY:-}"
RESULTS_ROOT="${HPPCA_IRREG_P1030_RESULTS_ROOT:-$PROJECT_DIR/sim_results/irregular_p10_p30_20261117_section3_2}"
LOG_ROOT="${HPPCA_IRREG_P1030_LOG_ROOT:-$PROJECT_DIR/sim_log/log_irregular_p10_p30_20261117_section3_2}"

KERNEL_METHOD=gp_rbf_single_ell
RATES=(0.1 0.3 0.5)
J_LIST=(5 10)
D_LIST=(2 4)
L_LIST=(4 8)
METHODS=(HPPCA PPCA_iid mFPCA_covariance mFPCA_inner-product LFM_mFACEs)
N_REPLICATES=${HPPCA_NREP:-100}
N_PARTICIPANTS=${HPPCA_N:-1000}
P_LIST=(10 30)
SIGMA2_TRUE=0.25
ELL_TRUE=10
WINDOW_HALF_WIDTH=4
INIT_METHOD=algo1
ITERS=${HPPCA_ITER:-50000}
TOL=1e-4
N_CPUS=3
LFM_PVE=0.95
LFM_SEARCH_LENGTH=14
LFM_MAX_ITER=300
LFM_TOLERANCE=1e-6
TOTAL_TASKS=$((${#P_LIST[@]} * ${#RATES[@]} * ${#J_LIST[@]} * N_REPLICATES))

# Ordering: p, panel, seed, missing rate (fastest-changing index).
# The lfm_regular.sh reference is a settings match only, NOT a source dataset or pairing.
select_task() {
    local selected_id="$1" index rate_index panel_index p_index lfm_cap
    if [[ ! "$selected_id" =~ ^[1-9][0-9]*$ ]] || (( selected_id > TOTAL_TASKS )); then
        echo "Task ID must be between 1 and $TOTAL_TASKS" >&2
        return 2
    fi
    index=$((selected_id - 1))
    rate_index=$((index % ${#RATES[@]}))
    index=$((index / ${#RATES[@]}))
    SEED=$((index % N_REPLICATES + 1))
    index=$((index / N_REPLICATES))
    panel_index=$((index % ${#J_LIST[@]}))
    p_index=$((index / ${#J_LIST[@]}))
    N_FEATURES="${P_LIST[$p_index]}"
    RATE="${RATES[$rate_index]}"
    J_SURVEYS="${J_LIST[$panel_index]}"
    LATENT_D="${D_LIST[$panel_index]}"
    LFM_L="${L_LIST[$panel_index]}"
    lfm_cap=$(((N_FEATURES - 1) / 2))
    if (( LFM_L > lfm_cap )); then LFM_L=$lfm_cap; fi
    # lfm_regular.sh uses a basis-size ceiling of 10; its regular grid gives q=5/10.
    LFM_BASIS_SIZE="$J_SURVEYS"
    REFERENCE_0_4_TASK_ID=none
    CASE_NAME="${KERNEL_METHOD}_p${N_FEATURES}_J${J_SURVEYS}_d${LATENT_D}_r${RATE}_h${WINDOW_HALF_WIDTH}_sd${SEED}"
}

if [[ "${1:-}" == --list-grid && $# -eq 1 ]]; then
    printf 'task_id\treference_0_4_task_id\tkernel\tJ\td1\td2\tL\tmissing_rate\tseed\tn\tp\tsigma2\tell\twindow_half_width\tpve\tlfm_basis_size\tcase_name\n'
    for ((grid_id=1; grid_id<=TOTAL_TASKS; grid_id++)); do
        select_task "$grid_id"
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "$grid_id" "$REFERENCE_0_4_TASK_ID" "$KERNEL_METHOD" "$J_SURVEYS" "$LATENT_D" "$LATENT_D" \
            "$LFM_L" "$RATE" "$SEED" "$N_PARTICIPANTS" "$N_FEATURES" "$SIGMA2_TRUE" \
            "$ELL_TRUE" "$WINDOW_HALF_WIDTH" "$LFM_PVE" "$LFM_BASIS_SIZE" "$CASE_NAME"
    done
    exit 0
fi

DRY_RUN=0
if [[ "${1:-}" == --dry-run && $# -eq 2 ]]; then
    TASK_ID="$2"
    DRY_RUN=1
elif (( $# == 0 )); then
    TASK_ID="${SLURM_ARRAY_TASK_ID:?Use --list-grid / --dry-run TASK_ID outside a Slurm array}"
else
    echo "Usage: $0 [--list-grid | --dry-run TASK_ID]" >&2
    exit 2
fi
select_task "$TASK_ID"
CASE_LOG_DIR="$LOG_ROOT/$CASE_NAME"
ATTEMPT_ID="${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}"
TASK_LOG="$CASE_LOG_DIR/task_${ATTEMPT_ID}.log"
DRIVER="$PACKAGE_DIR/simulations/irregular_times/simulate_and_fit_irregular.py"
IRREGULAR_CMD=(
    "$PYTHON_BIN" "$DRIVER"
    --n "$N_PARTICIPANTS" --J "$J_SURVEYS" --p "$N_FEATURES"
    --d1 "$LATENT_D" --d2 "$LATENT_D" --rate "$RATE" --truesigma2 "$SIGMA2_TRUE"
    --ell_true "$ELL_TRUE" --jitter-half-width "$WINDOW_HALF_WIDTH"
    --seed "$SEED" --fit_seed "$SEED" --methods "${METHODS[@]}"
    --discard-data-after-success
    --init_method "$INIT_METHOD" --irregular_init visit_windows
    --iter "$ITERS" --tolerance "$TOL" --n_cpus "$N_CPUS" --diagnostic_every 100
    --lfm_rank "$LFM_L" --lfm_pve "$LFM_PVE" --lfm_basis_size "$LFM_BASIS_SIZE"
    --lfm_search_length "$LFM_SEARCH_LENGTH" --lfm_max_iter "$LFM_MAX_ITER"
    --lfm_tolerance "$LFM_TOLERANCE" --lfm_rscript "$RSCRIPT_BIN" --lfm_r_library "$R_LIBRARY"
    --savepath "$RESULTS_ROOT"
)

if (( DRY_RUN )); then
    printf 'Task %s/%s: %s; matching 0_4 settings from task %s (new data).\n' \
        "$TASK_ID" "$TOTAL_TASKS" "$CASE_NAME" "$REFERENCE_0_4_TASK_ID"
    printf 'Methods: %s\n' "${METHODS[*]}"
    printf 'Input retention: dataset/time CSV only in node-local temp; removed at task end.\n'
    printf 'Fixed L=%s; q=%s; PVE=%s; independent windows h=%s; fixed planned visits=%s.\n' \
        "$LFM_L" "$LFM_BASIS_SIZE" "$LFM_PVE" "$WINDOW_HALF_WIDTH" "$J_SURVEYS"
    printf 'CPUs=%s; HPPCA math threads per worker=1; comparator math-thread limit=%s.\n' "$N_CPUS" "$N_CPUS"
    printf 'Command: '
    printf '%q ' "${IRREGULAR_CMD[@]}"
    printf '\nOutputs: %s/<case>/\nDetailed logs: %s\n' "$RESULTS_ROOT" "$CASE_LOG_DIR"
    exit 0
fi

mkdir -p "$CASE_LOG_DIR"
printf 'Detailed task log: %s\n' "$TASK_LOG"
exec >> "$TASK_LOG" 2>&1
# Node-local per-task temporary directory for generated inputs and the
# Python<->R exchange files. Removed at task end, including on error/TERM.
TASK_TMPDIR="$(mktemp -d "${TMPDIR:-/tmp}/hppca-task-${SLURM_JOB_ID:-manual}-${TASK_ID}.XXXXXX")"
export TMPDIR="$TASK_TMPDIR"
log_exit() {
    local status=$?
    trap - EXIT
    if [[ -n "${TASK_TMPDIR:-}" && -d "$TASK_TMPDIR" ]]; then rm -rf -- "$TASK_TMPDIR"; fi
    printf 'Finished: %s; exit_status=%s\n' "$(date -Is)" "$status"
    exit "$status"
}
trap log_exit EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
printf 'Started: %s; host=%s; job=%s; array_task=%s; reference_0_4_task=%s (settings only)\n' \
    "$(date -Is)" "$(hostname)" "${SLURM_JOB_ID:-manual}" "$TASK_ID" "$REFERENCE_0_4_TASK_ID"
cp -- "${BASH_SOURCE[0]}" "$CASE_LOG_DIR/driver_${ATTEMPT_ID}.sh"
if [[ "${SLURM_CPUS_PER_TASK:-$N_CPUS}" != "$N_CPUS" ]]; then
    echo "CPU allocation must match N_CPUS=$N_CPUS for comparable timing." >&2
    exit 2
fi
if [[ ! -x "$PYTHON_BIN" || ! -x "$RSCRIPT_BIN" || ! -f "$DRIVER" || ! -d "$R_LIBRARY" ]]; then
    echo "Missing Python/R executable, irregular-time driver, or private R library; see task configuration." >&2
    exit 2
fi
export PYTHONPATH="$PACKAGE_DIR/src"
# The Python driver switches to N_CPUS threads for each comparator. Start with
# one math thread to keep each HPPCA E-step worker within the total CPU budget.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/hppca-irregular-mpl-${SLURM_JOB_ID:-manual}-${TASK_ID}"
mkdir -p "$MPLCONFIGDIR"

printf 'Task %s/%s: %s; methods=%s\n' "$TASK_ID" "$TOTAL_TASKS" "$CASE_NAME" "${METHODS[*]}"
printf 'Irregular-time command: '
printf '%q ' "${IRREGULAR_CMD[@]}"
printf '\nDriver stdout/stderr: %s\n' "$CASE_LOG_DIR/irregular_${ATTEMPT_ID}.log"
# The Python driver locks each case, shares inputs during fitting, and reuses
# matching completed fits. Inputs live in node-local temp and are removed at
# exit. Per-stage logs are retained and any failure returns nonzero.
/usr/bin/time -v -a -o "$CASE_LOG_DIR/process_time_${ATTEMPT_ID}.log" \
    "${IRREGULAR_CMD[@]}" >> "$CASE_LOG_DIR/irregular_${ATTEMPT_ID}.log" 2>&1
printf 'Completed %s; results under %s.\n' "$CASE_NAME" "$RESULTS_ROOT"
