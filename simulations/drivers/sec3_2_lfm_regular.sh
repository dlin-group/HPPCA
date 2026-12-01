#!/usr/bin/env bash
# Portable driver (revision 2026): no machine-specific paths. Results go under $HPPCA_PROJECT_DIR (default: the
# current directory)/sim_results. Set PYTHON, HPPCA_RSCRIPT and HPPCA_R_LIBRARY as needed (LFM needs R + mfaces).
# Small-scale mode: HPPCA_SMALL=1 (n=200, p=20, at most 300 EM iterations, 2 replicates).
# Run one task with SLURM_ARRAY_TASK_ID=<k> bash <this script>, or submit as a Slurm array; --list-grid prints the tasks.
if [[ "${HPPCA_SMALL:-0}" == 1 ]]; then : "${HPPCA_N:=200}" "${HPPCA_P:=20}" "${HPPCA_ITER:=300}" "${HPPCA_NREP:=2}"; fi
# (old dependency on job 2792363 removed 2026-11-17; 0_3 has long finished)

# Section 3.2 / Figure 1: 2 kernels x 3 missing rates x 2 panels x 100 seeds.
# Each task fits ONLY LFM_mFACEs on the 0_3 dataset. If the 0_3 bundle was
# removed, it is regenerated from the seed into node-local temp and must match
# the dataset_hash in the 0_3 results CSV. Only results/parameters are saved.
# Wait for the entire 0_3 array to finish, including unsuccessful fits. Its
# dataset is the dependency; unrelated comparator failures must not block LFM.
# Replace the upstream job ID above when using a different 0_3 submission.
# No sbatch command, data generation, HPPCA fit, or other comparator fit here.
# Inspect: bash code/0_4_submit_lfm_mfaces.sh --list-grid
# Inspect: bash code/0_4_submit_lfm_mfaces.sh --dry-run 601
# Check dataset availability (no fits): bash code/0_4_submit_lfm_mfaces.sh --check-inputs
# 24G is a provisional allocation; p=50 resource usage has not been benchmarked.
# At submission, HPPCA_PACKAGE_DIR can point to a frozen copy of code/HPPCA.
set -euo pipefail
shopt -s nullglob

PROJECT_DIR="${HPPCA_PROJECT_DIR:-$PWD}"
PACKAGE_DIR="${HPPCA_PACKAGE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON_BIN="${PYTHON:-python}"
RSCRIPT_BIN="${HPPCA_RSCRIPT:-Rscript}"
R_LIBRARY="${HPPCA_R_LIBRARY:-}"
DATA_ROOT="${HPPCA_LFM_DATA_ROOT:-$PROJECT_DIR/sim_results/metrics_20260928_full_grid/hppca}"
RESULTS_ROOT="${HPPCA_LFM_RESULTS_ROOT:-$PROJECT_DIR/sim_results/lfm_20260928_section3_2}"
LOG_ROOT="${HPPCA_LFM_LOG_ROOT:-$PROJECT_DIR/sim_log/log_lfm_20260928_section3_2}"

KERNELS=(gp_iid gp_rbf_single_ell)
RATES=(0.1 0.3 0.5)
J_LIST=(5 10)
D_LIST=(2 4)
# Match the number of shared outcome factors, NOT total effective capacity.
L_LIST=(4 8)
N_REPLICATES=${HPPCA_NREP:-100}
N_PARTICIPANTS=${HPPCA_N:-1000}
N_FEATURES=${HPPCA_P:-50}
SIGMA2_TRUE=0.25
N_CPUS=3
LFM_PVE=0.95
LFM_BASIS_SIZE=10
LFM_SEARCH_LENGTH=14
LFM_MAX_ITER=300
LFM_TOLERANCE=1e-6
TOTAL_TASKS=$((${#KERNELS[@]} * ${#RATES[@]} * ${#J_LIST[@]} * N_REPLICATES))

select_task() {
    local selected_id="$1" index kernel_index rate_index panel_index
    if [[ ! "$selected_id" =~ ^[1-9][0-9]*$ ]] || (( selected_id > TOTAL_TASKS )); then
        echo "Task ID must be between 1 and $TOTAL_TASKS" >&2
        return 2
    fi
    index=$((selected_id - 1))
    kernel_index=$((index % ${#KERNELS[@]}))
    index=$((index / ${#KERNELS[@]}))
    rate_index=$((index % ${#RATES[@]}))
    index=$((index / ${#RATES[@]}))
    SEED=$((index % N_REPLICATES + 1))
    panel_index=$((index / N_REPLICATES))
    KERNEL_METHOD="${KERNELS[$kernel_index]}"
    RATE="${RATES[$rate_index]}"
    J_SURVEYS="${J_LIST[$panel_index]}"
    LATENT_D="${D_LIST[$panel_index]}"
    LFM_L="${L_LIST[$panel_index]}"
    ELL_DESC=none
    if [[ "$KERNEL_METHOD" != gp_iid ]]; then ELL_DESC=10; fi
    CASE_NAME="${KERNEL_METHOD}_J${J_SURVEYS}_d${LATENT_D}_r${RATE}_sd${SEED}"
    SOURCE_CASE_DIR="$DATA_ROOT/$CASE_NAME"
    # 0_3 order: panel, seed, six rates, three kernels (kernel changes fastest).
    SOURCE_TASK_ID=$((panel_index * 1800 + (SEED - 1) * 18 + (rate_index + 1) * 3 + kernel_index + 1))
}

find_dataset() {
    DATASET_FILES=("$SOURCE_CASE_DIR/"*_dataset.npz)
    SOURCE_RESULTS=("$SOURCE_CASE_DIR/"*_results.csv)
    INPUT_STATUS=missing
    DATASET_NPZ="$SOURCE_CASE_DIR/<pending_dataset.npz>"
    if (( ${#DATASET_FILES[@]} == 1 )); then
        DATASET_NPZ="${DATASET_FILES[0]}"
        INPUT_STATUS=empty_or_not_regular
        if [[ -f "$DATASET_NPZ" && -s "$DATASET_NPZ" ]]; then INPUT_STATUS=ready; fi
    elif (( ${#DATASET_FILES[@]} > 1 )); then
        INPUT_STATUS=multiple_datasets
    elif (( ${#SOURCE_RESULTS[@]} == 1 )); then
        # 0_3 bundles were removed to save space. Regenerate the identical
        # dataset from its seed in node-local temp; its dataset_hash must match
        # the hash recorded in this 0_3 results CSV, else the task fails.
        INPUT_STATUS=regenerate_from_seed
        DATASET_NPZ="<node-local temp>/dataset.npz (expected hash from ${SOURCE_RESULTS[0]})"
    fi
}

if [[ "${1:-}" == --list-grid && $# -eq 1 ]]; then
    printf 'task_id\tsource_0_3_task_id\tkernel\tJ\td1\td2\tL\tmissing_rate\tseed\tn\tp\tsigma2\tell\tpve\tcase_name\n'
    for ((grid_id=1; grid_id<=TOTAL_TASKS; grid_id++)); do
        select_task "$grid_id"
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "$grid_id" "$SOURCE_TASK_ID" "$KERNEL_METHOD" "$J_SURVEYS" "$LATENT_D" "$LATENT_D" \
            "$LFM_L" "$RATE" "$SEED" "$N_PARTICIPANTS" "$N_FEATURES" "$SIGMA2_TRUE" \
            "$ELL_DESC" "$LFM_PVE" "$CASE_NAME"
    done
    exit 0
fi

if [[ "${1:-}" == --check-inputs && $# -eq 1 ]]; then
    ready_count=0
    printf 'task_id\tsource_0_3_task_id\tstatus\tcase_name\tdataset\n'
    for ((grid_id=1; grid_id<=TOTAL_TASKS; grid_id++)); do
        select_task "$grid_id"
        find_dataset
        if [[ "$INPUT_STATUS" == ready || "$INPUT_STATUS" == regenerate_from_seed ]]; then ready_count=$((ready_count + 1)); fi
        printf '%s\t%s\t%s\t%s\t%s\n' "$grid_id" "$SOURCE_TASK_ID" "$INPUT_STATUS" "$CASE_NAME" "$DATASET_NPZ"
    done
    printf 'Datasets available: %s/%s. This checks file presence; each real task also validates NPZ metadata.\n' \
        "$ready_count" "$TOTAL_TASKS" >&2
    if (( ready_count != TOTAL_TASKS )); then exit 3; fi
    exit 0
fi

DRY_RUN=0
if [[ "${1:-}" == --dry-run && $# -eq 2 ]]; then
    TASK_ID="$2"
    DRY_RUN=1
elif (( $# == 0 )); then
    TASK_ID="${SLURM_ARRAY_TASK_ID:?Use --list-grid / --dry-run TASK_ID / --check-inputs outside a Slurm array}"
else
    echo "Usage: $0 [--list-grid | --dry-run TASK_ID | --check-inputs]" >&2
    exit 2
fi
select_task "$TASK_ID"
find_dataset
COMPARISON_OUT="$RESULTS_ROOT/comparison/$CASE_NAME"
CASE_LOG_DIR="$LOG_ROOT/$CASE_NAME"
ATTEMPT_ID="${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}"
TASK_LOG="$CASE_LOG_DIR/task_${ATTEMPT_ID}.log"
DRIVER="$PACKAGE_DIR/simulations/section_3_2_method_comparison/simulate_and_fit_comparison_models.py"
LFM_CMD=(
    "$PYTHON_BIN" "$DRIVER"
    --dataset_npz "$DATASET_NPZ" --methods LFM_mFACEs --fit_seed "$SEED"
    --lfm_rank "$LFM_L" --lfm_pve "$LFM_PVE"
    --lfm_basis_size "$LFM_BASIS_SIZE" --lfm_search_length "$LFM_SEARCH_LENGTH"
    --lfm_max_iter "$LFM_MAX_ITER" --lfm_tolerance "$LFM_TOLERANCE"
    --lfm_rscript "$RSCRIPT_BIN" --lfm_r_library "$R_LIBRARY"
    --savepath "$COMPARISON_OUT"
)

if (( DRY_RUN )); then
    printf 'Task %s/%s: %s; source 0_3 task=%s; fixed L=%s; PVE=%s; ell=%s\n' \
        "$TASK_ID" "$TOTAL_TASKS" "$CASE_NAME" "$SOURCE_TASK_ID" "$LFM_L" "$LFM_PVE" "$ELL_DESC"
    printf 'Input status: %s; a real task requires one complete dataset with matching metadata.\n' "$INPUT_STATUS"
    printf 'Only method: LFM_mFACEs; CPUs/math-thread limit: %s; no rank CV.\n' "$N_CPUS"
    printf 'Command: '
    printf '%q ' "${LFM_CMD[@]}"
    printf '\nOutputs: %s\nDetailed logs: %s\n' "$COMPARISON_OUT" "$CASE_LOG_DIR"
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
printf 'Started: %s; host=%s; job=%s; array_task=%s; source_0_3_task=%s\n' \
    "$(date -Is)" "$(hostname)" "${SLURM_JOB_ID:-manual}" "$TASK_ID" "$SOURCE_TASK_ID"
cp -- "${BASH_SOURCE[0]}" "$CASE_LOG_DIR/driver_${ATTEMPT_ID}.sh"
if [[ "$INPUT_STATUS" != ready && "$INPUT_STATUS" != regenerate_from_seed ]]; then
    printf 'Cannot fit: input status=%s in %s. Need the 0_3 dataset or its 0_3 results CSV (seed + dataset_hash).\n' \
        "$INPUT_STATUS" "$SOURCE_CASE_DIR" >&2
    exit 3
fi
if [[ "${SLURM_CPUS_PER_TASK:-$N_CPUS}" != "$N_CPUS" ]]; then
    echo "CPU allocation must match N_CPUS=$N_CPUS for comparable timing." >&2
    exit 2
fi
if [[ ! -x "$PYTHON_BIN" || ! -x "$RSCRIPT_BIN" || ! -f "$DRIVER" || ! -d "$R_LIBRARY" ]]; then
    echo "Missing Python/R executable, comparison driver, or private R library; see task configuration." >&2
    exit 2
fi
export PYTHONPATH="$PACKAGE_DIR/src"
export OPENBLAS_NUM_THREADS="$N_CPUS" OMP_NUM_THREADS="$N_CPUS" MKL_NUM_THREADS="$N_CPUS" NUMEXPR_NUM_THREADS="$N_CPUS"
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/hppca-lfm-mpl-${SLURM_JOB_ID:-manual}-${TASK_ID}"
mkdir -p "$MPLCONFIGDIR"

EXPECTED_HASH=none
if [[ "$INPUT_STATUS" == regenerate_from_seed ]]; then
    # Recreate the 0_3 dataset with the unchanged HPPCA generator (no fit, no
    # results written) in node-local temp; removed by log_exit. 0_3 generated
    # data with one math thread per process, so do the same here.
    EXPECTED_HASH="$("$PYTHON_BIN" -c 'import sys, pandas as pd; v = pd.read_csv(sys.argv[1])["dataset_hash"].dropna().unique(); assert len(v) == 1, v; print(v[0])' "${SOURCE_RESULTS[0]}")"
    DATASET_NPZ="$TASK_TMPDIR/dataset.npz"
    REGEN_ELL=()
    if [[ "$KERNEL_METHOD" != gp_iid ]]; then REGEN_ELL=(--ell_true "$ELL_DESC"); fi
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        "$PYTHON_BIN" "$PACKAGE_DIR/simulations/section_3_1_3_4_hppca/simulate_and_fit_hppca.py" \
        --n "$N_PARTICIPANTS" --J "$J_SURVEYS" --p "$N_FEATURES" --d1 "$LATENT_D" --d2 "$LATENT_D" \
        --rate "$RATE" --truesigma2 "$SIGMA2_TRUE" --kernel_method "$KERNEL_METHOD" --seed "$SEED" \
        "${REGEN_ELL[@]}" --savepath "$TASK_TMPDIR" --write_dataset_only "$DATASET_NPZ"
    if [[ "${LFM_CMD[2]}" != --dataset_npz ]]; then echo "Unexpected LFM command layout" >&2; exit 2; fi
    LFM_CMD[3]="$DATASET_NPZ"
fi

# Prevent the dataset bundle from silently overriding the intended task settings.
# Read only small metadata arrays; the actual driver will validate/load observations.
# A regenerated dataset must also reproduce the dataset_hash recorded by 0_3.
"$PYTHON_BIN" - "$DATASET_NPZ" "$N_PARTICIPANTS" "$J_SURVEYS" "$N_FEATURES" \
    "$LATENT_D" "$RATE" "$SEED" "$KERNEL_METHOD" "$SIGMA2_TRUE" "$ELL_DESC" \
    "$EXPECTED_HASH" "$PACKAGE_DIR/simulations" <<'PY'
import sys
import numpy as np
path, n, j, p, d, rate, seed, kernel, sigma2, ell, expected_hash, simulations = sys.argv[1:]
if expected_hash != 'none':
    sys.path.insert(0, simulations)
    from simulation_utils import dataset_digest
    with np.load(path, allow_pickle=False) as data:
        actual_hash = dataset_digest(data['Y_obs'], data['survey_times'])
    if actual_hash != expected_hash:
        raise ValueError(f'Regenerated dataset_hash {actual_hash} != 0_3 recorded {expected_hash}; not fitting.')
    print(f'Regenerated dataset matches 0_3 dataset_hash {expected_hash}')
expected = dict(n=int(n), J=int(j), p=int(p), d1=int(d), d2=int(d),
                rate=float(rate), seed=int(seed), kernel_method=kernel, sigma2_true=float(sigma2))
with np.load(path, allow_pickle=False) as data:
    for key, value in expected.items():
        actual = data[key].item()
        if actual != value:
            raise ValueError(f"Dataset metadata mismatch: {key}={actual!r}, expected {value!r}")
    lengths = data['ell_true_vec']
    if ell == 'none':
        if lengths.size:
            raise ValueError('IID dataset must have no GP length scales')
    elif lengths.size != int(d) or not np.all(lengths == float(ell)):
        raise ValueError('GP dataset has unexpected length scales')
    if not np.array_equal(data['survey_times'], np.arange(1, int(j)+1)*10.):
        raise ValueError('This batch expects the original common visit schedule')
print(f'Validated dataset metadata: {path}')
PY

mkdir -p "$COMPARISON_OUT"
# An overlapping resubmission must not race on the same CSV/NPZ/R artifacts.
# The old .lfm_fit.lock files still hold stale NFS locks from the 2026-09 node
# crash; they are left untouched and a new lock file name is used instead.
exec 9> "$COMPARISON_OUT/.lfm_fit_rerun2026.lock"
if ! flock -n 9; then
    echo "Another LFM task is already writing $COMPARISON_OUT" >&2
    exit 4
fi
printf 'Task %s/%s: %s; fixed L=%s; PVE=%s; math-thread limit=%s\n' \
    "$TASK_ID" "$TOTAL_TASKS" "$CASE_NAME" "$LFM_L" "$LFM_PVE" "$N_CPUS"
printf 'LFM command: '
printf '%q ' "${LFM_CMD[@]}"
printf '\nLFM stdout/stderr: %s\n' "$CASE_LOG_DIR/lfm_${ATTEMPT_ID}.log"
# The comparison driver automatically reuses matching completed artifacts;
# --overwrite is intentionally absent. R failures propagate as nonzero exits.
/usr/bin/time -v -a -o "$CASE_LOG_DIR/lfm_process_time_${ATTEMPT_ID}.log" \
    "${LFM_CMD[@]}" >> "$CASE_LOG_DIR/lfm_${ATTEMPT_ID}.log" 2>&1
printf 'Completed %s; only LFM_mFACEs requested. Results: %s\n' "$CASE_NAME" "$COMPARISON_OUT"
