"""HPPCA simulation with saved truth, fit diagnostics and imputation metrics."""

import numpy as np
import time
import pandas as pd
import argparse
import os
import sys
import warnings
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation_utils import FitMonitor, environment_record, prediction_metrics, dataset_digest, write_json, json_value
from hppca import hppca_method as hm

from hppca import fit_hppca
from hppca.em_worker import rbf_kernel, matern52_kernel
from hppca.hppca_method import principal_angles

def matrix_rank_num(A, tol=None):
    """Numerical rank using numpy's default (S.max * eps * max(m,n)) unless tol provided."""
    return int(np.linalg.matrix_rank(A, tol=tol))


def _fmt_ell(x, precision=6):
    """Format ell params that may be None, scalar, or array."""
    if x is None:
        return "None"
    try:
        arr = np.asarray(x)
    except Exception:
        return str(x)
    if arr.size == 1:
        return f"{float(arr):.{precision}f}"
    return ";".join(f"{float(v):.{precision}f}" for v in arr.ravel())



def main(argv=None):
    # Argument Parser
    parser = argparse.ArgumentParser(description="EM Algorithm for HPPCA with GP Extension")
    parser.add_argument("--iter", type=int, default=50000, help="Maximum Number of EM Iterations")
    parser.add_argument("--tolerance", type=float, default=1e-4, help="Tolerance for convergence")
    parser.add_argument("--n", type=int, default=1000, help="Number of participants")
    parser.add_argument("--J", type=int, default=5, help="Number of total survey waves")
    parser.add_argument("--p", type=int, default=50, help="Number of features")
    parser.add_argument("--d1", type=int, default=2, help="Latent dimension for Z1i")
    parser.add_argument("--d2", type=int, default=2, help="Latent dimension for Z2ij")
    parser.add_argument("--rate", type=float, default=0.1, help="Missing rate")
    parser.add_argument("--truesigma2", type=float, default=0.25, help="True sigma2")
    parser.add_argument("--ell_true", type=float, nargs='+', default=[10.0], help="True GP length-scale(s).")
    parser.add_argument("--survey_times", type=float, nargs='+', default=None,
                        help="Survey times (length J). If omitted, uses default spaced times.")
    parser.add_argument("--seed", type=int, default=1, help="Data-generation seed (legacy NumPy RNG)")
    parser.add_argument("--n_cpus", type=int, default=1, help="Number of CPUs for E-step")
    parser.add_argument(
        "--savepath",
        type=str,
        default=os.path.join("sim_results", "results_hppca_init"),
        help="Path to save results",
    )
    parser.add_argument("--kernel_method", type=str, default="gp_rbf_single_ell",
                        choices=["gp_rbf_single_ell", "gp_rbf_multi_ell",
                                 "gp_matern52_single_ell", "gp_matern52_multi_ell",
                                 "gp_iid"],
                        help="Method for GP kernel and ell handling.")
    parser.add_argument(
        "--init_method",
        type=str,
        default="algo1",
        choices=["algo2_cs", "algo1", "random"],
        help="Initialization strategy passed to fit_hppca (previous random init available via 'random').",
    )
    parser.add_argument(
        "--input_format",
        type=str,
        default="dataframe",
        choices=["dataframe"],
        help="Input structure passed to fit_hppca. Only long DataFrame is supported.",
    )


    parser.add_argument("--fit_seed", type=int, default=None, help="Optimizer seed; defaults to --seed.")
    parser.add_argument("--diagnostic_every", type=int, default=100, help="Saved convergence/likelihood checkpoint interval; 0 keeps initial/first/final only. E/M times are accumulated over all iterations.")
    parser.add_argument("--noise", choices=("iso", "diag"), default="iso",
                        help="Residual variance: common sigma2 (iso, the paper's model) or feature-specific psi_k (diag).")
    parser.add_argument("--run_tag", default="", help="Optional filename suffix, e.g. runtime_20260928.")
    parser.add_argument("--overwrite", action="store_true", help="Explicitly replace an existing result for this configuration.")
    parser.add_argument("--resume", action="store_true", help="Skip a completed run only when settings, sources, packages and output files match.")
    parser.add_argument("--dataset_npz", type=Path,
                        help="Reuse saved data, including (n,J) subject-specific times; metadata overrides generation arguments.")
    parser.add_argument("--irregular_init", choices=("visit_windows", "actual_times"), default="visit_windows",
                        help="For subject-specific times, initialize algo1/algo2 on nominal visit windows (EM still uses actual times), or use the native full-time-union initializer.")
    parser.add_argument("--fit_ranks", type=int, nargs=2, metavar=("D1", "D2"),
                        help="With --dataset_npz from an HPPCA-generated bundle, fit these (d1,d2) instead of "
                             "the bundle's true ranks (bundle metadata otherwise sets d1/d2). Default: unchanged.")
    parser.add_argument("--fit_kernel", choices=["gp_rbf_single_ell", "gp_rbf_multi_ell", "gp_matern52_single_ell",
                                                 "gp_matern52_multi_ell", "gp_iid"],
                        help="With --dataset_npz from an HPPCA-generated bundle, fit this kernel instead of the "
                             "bundle's generating kernel (bundle metadata otherwise sets it). Default: unchanged.")
    parser.add_argument("--write_dataset_only", type=Path,
                        help="Generate this seed's dataset with the unchanged generator, write it to this path "
                             "(use node-local temporary storage), print its dataset_hash, and exit without fitting "
                             "or writing results. Used by 0_4 to recreate deleted 0_3 inputs.")
    args = parser.parse_args(argv)
    if args.write_dataset_only is not None and args.dataset_npz is not None:
        parser.error("--write_dataset_only generates data; do not combine with --dataset_npz")
    input_data = None
    functional_dgm = False
    input_design = None
    design_source = None
    input_load_seconds = 0.
    if args.dataset_npz is not None:
        load_start = time.perf_counter()
        from irregular_times.time_design import file_digest, validate_dataset
        with np.load(args.dataset_npz, allow_pickle=False) as saved:
            input_data = {key:saved[key] for key in saved.files}
        dgm_name = str(input_data.get("data_generating_model", ""))
        functional_dgm = dgm_name in ("lfm_eigenfunction_v1", "mfpca_eigenfunction_v1")
        fields = (("n", "J", "p", "rate", "seed", "sigma2_true") if functional_dgm else
                  ("n", "J", "p", "d1", "d2", "rate", "seed", "kernel_method", "sigma2_true"))
        for name in fields:
            setattr(args, "truesigma2" if name == "sigma2_true" else name, input_data[name].item())
        args.ell_true = None if functional_dgm else input_data["ell_true_vec"].tolist()
        if args.fit_ranks is not None:
            # Fit a different (d1,d2) than the generating truth. A common true
            # length scale (single-ell kernels) is kept as one value so it maps
            # onto the fitted d2; only reporting/filenames use it.
            args.d1, args.d2 = args.fit_ranks
            if args.ell_true and len(set(args.ell_true)) == 1:
                args.ell_true = [args.ell_true[0]]
        if args.fit_kernel is not None:
            # Fit a different temporal prior than the generating one (e.g. gp_iid on RBF data).
            args.kernel_method = args.fit_kernel
            if args.ell_true and len(set(args.ell_true)) == 1:
                args.ell_true = [args.ell_true[0]]
        args.survey_times = None
        if functional_dgm:
            if dgm_name == "lfm_eigenfunction_v1":
                from lfm_generated import lfm_design as input_design
            else:
                from mfpca_generated import mfpca_design as input_design
            input_design.validate_dataset(input_data)
            design_source = Path(input_design.__file__)
        elif input_data["survey_times"].ndim == 2:
            validate_dataset(input_data)
        elif input_data["survey_times"].shape != (args.J,):
            raise ValueError("Saved times must have shape (J,) or (n,J)")
        input_load_seconds = time.perf_counter()-load_start
    if args.n < 2 or args.J < 1 or args.p < 1 or min(args.d1, args.d2) < 0 or args.d1+args.d2 < 1:
        parser.error("Require n>=2, J>=1, p>=1, nonnegative ranks and d1+d2>=1.")
    if max(args.d1, args.d2) > args.p or args.iter < 1 or args.tolerance <= 0 or args.n_cpus < 1:
        parser.error("Invalid rank, iteration count, tolerance or CPU count.")
    if not 0 <= args.rate < 1 or args.truesigma2 <= 0 or args.diagnostic_every < 0:
        parser.error("Require 0<=rate<1, positive noise variance and nonnegative diagnostic interval.")
    if any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.run_tag):
        parser.error("run_tag may contain only letters, digits, underscore and hyphen.")

    savepath = args.savepath
    init_method = args.init_method
    if args.write_dataset_only is None and not os.path.exists(savepath):
        os.makedirs(savepath)
        print(f"Created directory: {savepath}")

    n_orig, J, p = args.n, args.J, args.p
    d1, d2 = args.d1, args.d2
    missing_rate = args.rate
    seed = args.seed
    iters = args.iter
    tolerance = args.tolerance
    sigma2_true = args.truesigma2
    n_cpus = args.n_cpus
    kernel_method = args.kernel_method
    input_format = args.input_format
    ell_true_input = args.ell_true
    # For gp_iid, ell is not used in simulation/estimation; skip validation
    if functional_dgm or "iid" in kernel_method:
        ell_true_vec = None
    else:
        if len(ell_true_input) == 1:
            ell_true_vec = np.full(d2, ell_true_input[0])
        elif len(ell_true_input) == d2:
            ell_true_vec = np.array(ell_true_input)
        else:
            raise ValueError(f"--ell_true values ({len(ell_true_input)}) must be 1 or d2 ({d2}).")
    if input_data is not None:
        survey_times = input_data["survey_times"]
    elif args.survey_times is not None:
        survey_times = np.asarray(args.survey_times, dtype=float)
        if survey_times.shape[0] != J:
            raise ValueError(f"--survey_times length ({survey_times.shape[0]}) must equal J ({J}).")
    else:
        # Default equally spaced times from 10 to 10*J (inclusive)
        survey_times = np.linspace(10, 10 * J, J)
    print(f"Settings: n={n_orig}, J={J}, p={p}, d1={d1}, d2={d2}, rate={missing_rate}, sigma2_true={sigma2_true}, seed={seed}")
    print(f"True ell vector (for simulation): {ell_true_vec}")
    print(f"Kernel Method for Estimation: {kernel_method}")
    print(f"Survey times shape={survey_times.shape}; first subject: "
          f"{survey_times[0] if survey_times.ndim == 2 else survey_times}")
    print(f"Initialization method: {init_method}")
    print(f"Input format: {input_format}")

    filename_base = (
        f"GP_init_{init_method}_{kernel_method}_iter{iters}_n{n_orig}_J{J}_p{p}_d1{d1}_d2{d2}_"
        f"r{missing_rate}_s{sigma2_true}_ellT{_fmt_ell(ell_true_vec, precision=4)}_"
        f"in{input_format}_sd{seed}"
    )

    if args.run_tag:
        filename_base += "_" + args.run_tag
    prefix = Path(savepath) / filename_base
    results_filename_csv = str(prefix) + "_results.csv"
    fit_seed = seed if args.fit_seed is None else args.fit_seed
    run_record = dict(status="started", code_revision="storage_fix_20261116", settings=vars(args), fit_seed=fit_seed,
        environment=environment_record([Path(__file__), Path(hm.__file__),
        Path(hm.__file__).with_name("em_worker.py"), Path(hm.__file__).with_name("hppca_mle_algorithms.py"),
        Path(__file__).resolve().parents[1]/"simulation_utils.py"]),
        memory_scope="sampled sum of parent/worker RSS; 0.1 second interval",
        note="New run only; existing manuscript numbers are not replaced.")
    if input_data is not None:
        design_source = design_source or Path(__file__).resolve().parents[1]/"irregular_times/time_design.py"
        run_record["environment"]["sources"][str(design_source)] = file_digest(design_source)
        run_record.update(input_dataset_path=str(args.dataset_npz.resolve()),
                          input_dataset_sha256=file_digest(args.dataset_npz),
                          data_load_seconds=input_load_seconds)
    if (args.write_dataset_only is None and not args.overwrite and
            (Path(results_filename_csv).exists() or Path(str(prefix)+"_run.json").exists())):
        restart_incomplete = False
        if args.resume and Path(str(prefix)+"_run.json").exists():
            previous = json.loads(Path(str(prefix)+"_run.json").read_text())
            # fit_ranks=None (the default) is absent from older run records.
            scientific_settings = lambda d: {k:v for k,v in json_value(d).items()
                                             if k not in ("overwrite", "resume", "dataset_npz", "write_dataset_only")
                                             and not (k in ("fit_ranks", "fit_kernel") and v is None)}
            same_environment = all(previous["environment"][k] == run_record["environment"][k]
                                   for k in ("sources", "packages", "python"))
            if not same_environment:
                # Re-runs write into the original batch folders: a code/environment
                # difference alone does not block reuse; scientific settings must match.
                print("Previous HPPCA run used another code revision/environment; checking scientific settings only.")
            # Skip decision reads result files only (older runs have _fit.npz,
            # newer ones _params.npz). Inputs may be regenerated in node-local
            # temp, so compare dataset CONTENT hash, not file path/bytes.
            artifacts_exist = all(Path(str(prefix)+suffix).exists() for suffix in ("_results.csv", "_trace.csv"))
            current_hash = (dataset_digest(input_data["Y_obs"], input_data["survey_times"])
                            if input_data is not None else None)
            compatible = ((current_hash is None or previous.get("dataset_hash") == current_hash) and
                scientific_settings(previous["settings"]) == scientific_settings(vars(args)))
            if previous.get("status") == "completed" and compatible and artifacts_exist:
                print(f"Reusing completed HPPCA run: {prefix}")
                return
            restart_incomplete = compatible and previous.get("status") in ("started", "failed")
        if not restart_incomplete:
            raise FileExistsError(f"Existing or incompatible run: {prefix}; choose --run_tag or a new --savepath.")
        print(f"Restarting incomplete HPPCA run with matching input/settings/source: {prefix}")
    if args.write_dataset_only is None:
        write_json(str(prefix)+"_run.json", run_record)
    generation_start = time.perf_counter()

    if input_data is None:
        np.random.seed(seed)

        # Keep the original generator and RNG order for existing simulations.
        Z_1_true = np.random.randn(n_orig, d1)
        Z_2_true = np.zeros((n_orig, J, d2))
        K_true_list_sim = []
        simulation_kernel_type_for_Z2 = "rbf"
        if "matern52" in kernel_method:
            simulation_kernel_type_for_Z2 = "matern52"
        elif "iid" in kernel_method:
            simulation_kernel_type_for_Z2 = "iid"

        print(f"Simulating Z2_true using {simulation_kernel_type_for_Z2.upper()} kernel as per estimation method.")
        if simulation_kernel_type_for_Z2 in ("rbf", "matern52"):
            for k_sim in range(d2):
                current_ell_sim = ell_true_vec[k_sim]
                if simulation_kernel_type_for_Z2 == "rbf":
                    K_true_k_sim, _ = rbf_kernel(survey_times, current_ell_sim)
                elif simulation_kernel_type_for_Z2 == "matern52":
                    K_true_k_sim, _ = matern52_kernel(survey_times, current_ell_sim)
                else:
                    raise ValueError(f"Unknown simulation kernel type: {simulation_kernel_type_for_Z2}")
                K_true_list_sim.append(K_true_k_sim)
        for i in range(n_orig):
            for k_sim in range(d2):
                if simulation_kernel_type_for_Z2 == "iid":
                    Z_2_true[i, :, k_sim] = np.random.randn(J)
                else:
                    Z_2_true[i, :, k_sim] = np.random.multivariate_normal(np.zeros(J), K_true_list_sim[k_sim], check_valid='warn', tol=1e-8)

        W1_true = np.random.randn(p, d1)
        W2_true = np.random.randn(p, d2)
        Y_full = np.zeros((n_orig, J, p))
        for i in range(n_orig):
            for j_idx_sim in range(J):
                Y_full[i, j_idx_sim, :] = W1_true @ Z_1_true[i] + W2_true @ Z_2_true[i, j_idx_sim] + \
                                          np.sqrt(sigma2_true) * np.random.randn(p)
        observed_mask = np.random.rand(n_orig, J, p) < (1 - missing_rate)
        Y_obs = Y_full.copy()
        Y_obs[~observed_mask] = np.nan
        data_generation_seconds = time.perf_counter()-generation_start
    else:
        Z_1_true, Z_2_true = (input_data.get(key) for key in ("Z1_true", "Z2_true"))
        W1_true, W2_true = (input_data.get(key) for key in ("W1_true", "W2_true"))
        Y_full, Y_obs, observed_mask = (input_data[k] for k in ("Y_full", "Y_obs", "observed_mask"))
        if Y_obs.shape != (n_orig,J,p) or Y_full.shape != Y_obs.shape or observed_mask.shape != Y_obs.shape:
            raise ValueError("Saved responses/mask do not match scenario dimensions")
        if not np.array_equal(np.isfinite(Y_obs), observed_mask):
            raise ValueError("Saved mask does not match observed responses")
        data_generation_seconds = 0.
    original_survey_times = survey_times.copy()
    Y_signal = (input_data["Y_signal"] if functional_dgm else
                (Z_1_true@W1_true.T)[:, None, :] + Z_2_true@W2_true.T)
    if input_data is None:
        dataset_path = str(prefix)+"_dataset.npz"
        dataset_arrays = dict(Y_full=Y_full, Y_obs=Y_obs, observed_mask=observed_mask,
            Y_signal=Y_signal, W1_true=W1_true, W2_true=W2_true, Z1_true=Z_1_true, Z2_true=Z_2_true,
            survey_times=survey_times, ell_true_vec=np.asarray([] if ell_true_vec is None else ell_true_vec),
            sigma2_true=sigma2_true, n=n_orig, J=J, p=p, d1=d1, d2=d2, rate=missing_rate,
            kernel_method=kernel_method, seed=seed)
        if args.write_dataset_only is not None:
            # Same arrays/format as the 0_3 bundle, written to the caller's temp path.
            np.savez_compressed(args.write_dataset_only, **dataset_arrays)
            print(f"dataset_hash={dataset_digest(Y_obs, survey_times)}")
            return
        # Legacy 0_3 path only (HPPCA generates its own data); 0_4-0_7 always
        # pass --dataset_npz and never reach this line. Left unchanged so the
        # 0_3 submit script, which reads this file, keeps working.
        np.savez_compressed(dataset_path, **dataset_arrays)
    else:
        # All methods reference the canonical input; do not serialize a second
        # copy of the same truth, observations, mask and actual visit times.
        dataset_path = str(args.dataset_npz.resolve())
    run_record.update(dataset_path=dataset_path, dataset_hash=dataset_digest(Y_obs, survey_times))
    write_json(str(prefix)+"_run.json", run_record)
    input_start = time.perf_counter()

    fit_kwargs = {
        "survey_times": None if survey_times.ndim == 2 else survey_times,
    }
    if args.noise != "iso":
        fit_kwargs["noise"] = args.noise

    include_visit_time = "iid" not in kernel_method
    if not include_visit_time:
        # For gp_iid, visit_time is not used; allow missing by construction.
        fit_kwargs["survey_times"] = None

    feature_cols = [f"feature_{k}" for k in range(p)]
    record_rows = []
    record_visit_positions = []
    for i in range(n_orig):
        for j in range(J):
            y_ij = Y_obs[i, j, :]
            # One row per observed visit in long format.
            if np.all(np.isnan(y_ij)):
                continue
            row = {"subject_id": i}
            if include_visit_time:
                row["visit_time"] = float(survey_times[i,j] if survey_times.ndim == 2 else survey_times[j])
            for k in range(p):
                row[feature_cols[k]] = y_ij[k]
            record_rows.append(row)
            record_visit_positions.append(j)

    df_cols = ["subject_id", *([] if not include_visit_time else ["visit_time"]), *feature_cols]
    fit_input = pd.DataFrame(record_rows, columns=df_cols)
    fit_kwargs.update(
        {
            "subject_id_col": "subject_id",
            "visit_time_col": ("visit_time" if include_visit_time else None),
            "feature_cols": feature_cols,
        }
    )
    print(
        f"Built {len(fit_input)} long-format rows for {input_format} input "
        f"(include_visit_time={include_visit_time})."
    )

    # ---- Fit HPPCA: diagnostic observations do not change updates or stopping. ----
    input_preparation_seconds = time.perf_counter()-input_start
    diagnostics = {}
    try:
        with FitMonitor() as monitor, warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            effective_init_method = init_method
            external_initialization_seconds = 0.
            init_error = None
            use_window_init = (original_survey_times.ndim == 2 and args.irregular_init == "visit_windows"
                               and init_method in ("algo1", "algo2_cs"))
            if use_window_init:
                init_start = time.perf_counter()
                initial_data = fit_input.copy()
                initial_times = input_data["nominal_survey_times"]
                initial_data["visit_time"] = initial_times[np.asarray(record_visit_positions,dtype=int)]
                initializer = hm.initialize_via_algo1 if init_method == "algo1" else hm.initialize_via_algo2_cs
                try:
                    initial = initializer(initial_data, d1, d2, survey_times=initial_times,
                        kernel_method=kernel_method, seed=fit_seed,
                        subject_id_col="subject_id", visit_time_col="visit_time", feature_cols=feature_cols)
                    fit_kwargs.update(W1_init=initial[0], W2_init=initial[1],
                                      sigma2_init=initial[2], ell_param_init=initial[3])
                    effective_init_method = "provided"
                except Exception as exc:
                    init_error = f"{type(exc).__name__}: {exc}"
                    warnings.warn(f"Visit-window {init_method} initialization failed ({init_error}); using random initialization")
                    effective_init_method = "random"
                external_initialization_seconds = time.perf_counter()-init_start
            fitted = fit_hppca(
                Y_obs=fit_input, d1=d1, d2=d2, kernel_method=kernel_method,
                n_cpus=n_cpus, init_method=effective_init_method, max_iter=iters, tol=tolerance,
                seed=fit_seed, return_latent_dataframe=True, diagnostics=diagnostics,
                diagnostic_every=args.diagnostic_every, **fit_kwargs)
            if use_window_init:
                diagnostics["initialization_seconds"] += external_initialization_seconds
                diagnostics["actual_init_method"] = "random_fallback" if init_error else "visit_window_"+init_method
                diagnostics["initialization_time_design"] = "nominal visit windows for starting values only; actual subject times for all EM updates"
                if init_error:
                    diagnostics["initialization_error"] = init_error
        (W1_final, W2_final, sigma2_final, ell_param_final,
         EZ1i_final_list_out, EZ2ij_final_list_out, Y_filled_final_out,
         iteration_num, converged, W1_init, W2_init, sigma2_init, ell_param_init,
         Y_list, participant_survey_indices, participant_original_indices, survey_times,
         latent_Z_df) = fitted
    except BaseException as exc:
        run_record.update(status="failed", error=f"{type(exc).__name__}: {exc}", diagnostics=diagnostics)
        write_json(str(prefix)+"_run.json", run_record)
        raise
    n = len(Y_list)
    total_time = monitor.seconds-diagnostics.get("likelihood_seconds", 0.)
    run_record["warnings"] = list(dict.fromkeys(str(w.message) for w in caught))
    scoring_start = time.perf_counter()
    # Restore actual tensor indices, including entirely unobserved visits/subjects.
    # The long-record IID path internally compresses visit indices, so map explicitly.
    original_subject_ids = pd.unique(fit_input["subject_id"])[np.asarray(participant_original_indices, dtype=int)]
    original_visit_indices = [np.flatnonzero(observed_mask[i].any(axis=1)) for i in original_subject_ids]
    prediction_start = time.perf_counter()
    if original_survey_times.ndim == 2:
        from irregular_times.time_design import predict_hppca_subject_times
        for subject, indices, model_indices in zip(original_subject_ids, original_visit_indices, participant_survey_indices):
            if not np.array_equal(original_survey_times[subject,indices], survey_times[model_indices]):
                raise ValueError("HPPCA posterior visit indices do not match the subject's actual times")
        Y_hat = predict_hppca_subject_times(Y_obs, original_survey_times, W1_final, W2_final,
            EZ1i_final_list_out, EZ2ij_final_list_out, original_visit_indices,
            original_subject_ids, kernel_method, ell_param_final)
    else:
        Y_hat = hm.impute_full_Y_after_em(Y_obs, W1_final, W2_final,
            EZ1i_final_list_out, EZ2ij_final_list_out, original_survey_times,
            original_visit_indices, original_subject_ids, kernel_method, ell_param_final)
    full_grid_prediction_seconds = time.perf_counter()-prediction_start
    imputation = prediction_metrics(Y_full, Y_hat, observed_mask, Y_signal)
    print(f"\n--- EM Finished ({kernel_method}) ---")
    print(f"Time: {total_time:.2f}s. Converged: {converged} in {iteration_num} iterations.")
    print(f"Final sigma2: {np.mean(sigma2_final):.6f} (True: {sigma2_true:.6f})" + ("" if np.ndim(sigma2_final) == 0 else " [mean of psi_k]"))

    # ---------- HPPCA evaluation metrics ----------
    # Combined loading space and nominal model dimension
    W_concat = np.concatenate([W1_final, W2_final], axis=1) if d1 > 0 else W2_final
    num_rank = matrix_rank_num(W_concat)  # numerical rank of HPPCA loadings

    d_model = (d1 + d2)

    # ---------- Subspace comparison (principal angles) vs. ground truth ----------
    # ---------- Principal angles vs. ground truth ----------
    def _safe_pa(A, B):
        if B is None:
            return None
        try:
            return principal_angles(A, B)
        except Exception:
            return None

    def _max_angle(a):
        return float(np.nanmax(a)) if (a is not None and getattr(a, "size", 0) > 0) else np.nan

    # HPPCA vs TRUE
    angles_W1_vs_true          = _safe_pa(W1_final, W1_true) if d1 > 0 else None
    angles_W2_vs_true          = _safe_pa(W2_final, W2_true)

    sum_angles_W1_vs_true          = float(np.nansum(angles_W1_vs_true))          if angles_W1_vs_true          is not None else np.nan
    sum_angles_W2_vs_true          = float(np.nansum(angles_W2_vs_true))          if angles_W2_vs_true          is not None else np.nan

    max_angle_W1_vs_true          = _max_angle(angles_W1_vs_true)
    max_angle_W2_vs_true          = _max_angle(angles_W2_vs_true)


    # initial W1 and W2 vs true
    angles_W1_init_vs_true     = _safe_pa(W1_init, W1_true) if d1 > 0 else None
    angles_W2_init_vs_true     = _safe_pa(W2_init, W2_true)

    sum_angles_W1_init_vs_true     = float(np.nansum(angles_W1_init_vs_true))     if angles_W1_init_vs_true     is not None else np.nan
    sum_angles_W2_init_vs_true     = float(np.nansum(angles_W2_init_vs_true))     if angles_W2_init_vs_true     is not None else np.nan
    max_angle_W1_init_vs_true     = _max_angle(angles_W1_init_vs_true)
    max_angle_W2_init_vs_true     = _max_angle(angles_W2_init_vs_true)

    def _fmt_angles(a):
        return ";".join(f"{float(x):.6f}" for x in (a.tolist() if a is not None else []))

    # --- Save Numerical Results ---
    # explainable fields for CSV
    results_for_csv = {
        "init_method": init_method,
        "kernel_method": kernel_method,
        "input_format": input_format,
        "n_orig": n_orig, "n_eff": n, "J": J, "p": p,
        "d1": d1, "d2": d2, "d_model": d_model,
        "missing_rate": missing_rate,
        "sigma2_final": float(np.mean(sigma2_final)), "sigma2_true": sigma2_true,
        "sigma2_init": float(np.mean(sigma2_init)), "noise": args.noise,
        "ell_init": _fmt_ell(ell_param_init, precision=6),
        "ell_final": _fmt_ell(ell_param_final, precision=6),
        "ell_true_sim": _fmt_ell(ell_true_vec, precision=4),
        "converged": converged, "iteration_num": iteration_num, "total_time": total_time,
        "seed": seed, "tolerance": tolerance, "n_cpus": n_cpus,
        "fit_seed": fit_seed, "status": "completed", "dataset_hash": run_record["dataset_hash"],
        "dataset_path": dataset_path, "num_missing_entries": imputation["num_missing"],
        "mse_missing_hppca": imputation["mse_missing"], "mae_missing_hppca": imputation["mae_missing"],
        "signal_mse_missing": imputation["signal_mse_missing"],
        "signal_mae_missing": imputation["signal_mae_missing"],
        "prediction_coverage": imputation["prediction_coverage"],
        "num_predicted_missing": imputation["num_predicted_missing"],
        "data_generation_seconds": data_generation_seconds,
        "input_preparation_seconds": input_preparation_seconds,
        "initialization_seconds": diagnostics["initialization_seconds"],
        "em_seconds": diagnostics["em_seconds"], "e_step_seconds": diagnostics["e_step_seconds"],
        "m_step_seconds": diagnostics["m_step_seconds"],
        "prediction_seconds": diagnostics["prediction_seconds"],
        "full_grid_prediction_seconds": full_grid_prediction_seconds,
        "fit_predict_seconds": input_preparation_seconds+total_time+full_grid_prediction_seconds,
        "likelihood_diagnostic_seconds": diagnostics["likelihood_seconds"],
        "total_time_with_diagnostics": monitor.seconds,
        "peak_process_tree_rss_mib_sampled": monitor.peak_rss_mib,
        "actual_init_method": diagnostics["actual_init_method"],
        "convergence_reason": diagnostics["convergence_reason"],
        "stopping_rule": diagnostics["stopping_rule"],
        "loglik_initial": diagnostics["trace"][0].get("observed_loglikelihood", np.nan),
        "loglik_final": diagnostics["trace"][-1].get("observed_loglikelihood", np.nan),
        "edf_mean_observed_subjects": diagnostics.get("edf_mean", np.nan),
        "subject_latent_dimension": d1+J*d2,
        "A_relative_frobenius_error": (np.nan if functional_dgm else float(np.linalg.norm(W1_final@W1_final.T-W1_true@W1_true.T)/max(np.linalg.norm(W1_true@W1_true.T), 1e-12))),
        "B_relative_frobenius_error": (np.nan if functional_dgm else float(np.linalg.norm(W2_final@W2_final.T-W2_true@W2_true.T)/max(np.linalg.norm(W2_true@W2_true.T), 1e-12))),

        # rank (HPPCA)
        "hppca_matrix_rank": num_rank,

        # principal angles vs truth
        # ----- HPPCA vs TRUE -----
        "angles_W1_vs_true_deg": _fmt_angles(angles_W1_vs_true),
        "sum_angles_W1_vs_true_deg": sum_angles_W1_vs_true,
        "max_angle_W1_vs_true_deg": max_angle_W1_vs_true,

        "angles_W2_vs_true_deg": _fmt_angles(angles_W2_vs_true),
        "sum_angles_W2_vs_true_deg": sum_angles_W2_vs_true,
        "max_angle_W2_vs_true_deg": max_angle_W2_vs_true,

        # ----- INIT vs TRUE -----
        "angles_W1_init_vs_true_deg": _fmt_angles(angles_W1_init_vs_true),
        "sum_angles_W1_init_vs_true_deg": sum_angles_W1_init_vs_true,
        "max_angle_W1_init_vs_true_deg": max_angle_W1_init_vs_true,

        "angles_W2_init_vs_true_deg": _fmt_angles(angles_W2_init_vs_true),
        "sum_angles_W2_init_vs_true_deg": sum_angles_W2_init_vs_true,
        "max_angle_W2_init_vs_true_deg": max_angle_W2_init_vs_true,
    }


    if input_data is not None:
        if functional_dgm:
            results_for_csv.update(input_design.metadata(input_data), hppca_parameter_recovery_applicable=False)
            run_record["parameter_recovery_note"] = "Functional DGM has no true HPPCA W1/W2/ell; loading/length-scale recovery is not applicable. d1/d2 are fitted dimensions."
        results_for_csv["data_load_seconds"] = input_load_seconds
        for key in ("time_design", "jitter_half_width", "missing_mechanism", "planned_visit_count"):
            if key in input_data:
                results_for_csv[key] = np.asarray(input_data[key]).item()
        results_for_csv["observed_visits_min"] = int(observed_mask.any(axis=2).sum(axis=1).min())
        results_for_csv["observed_visits_max"] = int(observed_mask.any(axis=2).sum(axis=1).max())
    results_df = pd.DataFrame([results_for_csv])
    results_filename_csv = os.path.join(savepath, f"{filename_base}_results.csv")
    results_df.to_csv(results_filename_csv, index=False)
    print(f"Saved results to: {results_filename_csv}")

    # Storage policy: Y_filled / Y_hat (imputed full matrices), latent_Z_df and
    # per-subject posterior means are NOT saved. Imputation MSE/MAE on missing
    # entries is already computed in-task above and written to _results.csv.
    del Y_filled_final_out, latent_Z_df
    # Small parameter estimates only.
    fit_arrays = dict(W1=W1_final, W2=W2_final, sigma2=sigma2_final,
        W1_init=W1_init, W2_init=W2_init, sigma2_init=sigma2_init,
        ell=np.asarray([] if ell_param_final is None else ell_param_final),
        ell_init=np.asarray([] if ell_param_init is None else ell_param_init))
    np.savez_compressed(str(prefix)+"_params.npz", **fit_arrays)
    pd.DataFrame(diagnostics["trace"]).to_csv(str(prefix)+"_trace.csv", index=False)
    run_record.update(status="completed", converged=bool(converged), results=results_for_csv,
        diagnostics=diagnostics, scoring_and_output_seconds=time.perf_counter()-scoring_start,
        prediction_note="Full-grid predictions retain the submitted preceding-E-step posterior behavior.")
    write_json(str(prefix)+"_run.json", run_record)


if __name__ == "__main__":
    main()
