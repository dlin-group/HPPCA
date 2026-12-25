"""S1 (Q=12): equal-capacity comparison on data whose true dimension is 12.

Sources (regenerated from seed exactly as the main-table cells, never saved):
  hppca_rbf : 0_3 design, HPPCA truth (d1,d2)=(2,2), RBF ell=10, regular J=5, p=50
  lfm_dgm   : 0_6 design, LFM truth with 4x3 = 12 shared scores (+ outcome-specific V)
Fits per dataset (no LFM here; the LFM (top 12) column of Web Table 9 is `shared_top12_mse_missing` of the LFM
rows written by drivers/lfm_regular.sh (hppca_rbf, J=5) and drivers/lfm_generated.sh (p=50, J=5)):
  HPPCA (2,2) and (7,1) with the main-table HPPCA settings,
  PPCA r=2,3,4, mFPCA covariance/inner-product fit once at R=20 with an extra
  post-fit truncation at R=12 (positive-rank cap on).
Only metric rows, run JSONs and small parameter files are written.
This program never submits Slurm jobs.
"""
import argparse
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import fcntl
import glob
import json
from pathlib import Path
import sys
import tempfile
import time
import traceback

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SIMULATIONS = HERE.parent
PACKAGE = SIMULATIONS.parent
sys.path[:0] = [str(SIMULATIONS), str(PACKAGE/"src")]
from simulation_utils import dataset_digest, environment_record, write_json, json_value
from irregular_times.simulate_and_fit_irregular import math_threads

PROJECT = Path(__import__("os").environ.get("HPPCA_PROJECT_DIR", "."))   # results root: <PROJECT>/sim_results (set by drivers/equal_capacity_q12.sh)
HPPCA_RANKS = ((2, 2), (7, 1))
PPCA_RANKS = (2, 3, 4)
MFPCA_RANK, MFPCA_EXTRA = 20, 12
CODE_REVISION = "s1_q12_20261117"


def recorded_hash(source, rate, seed):
    if source == "hppca_rbf":
        f = glob.glob(str(PROJECT/f"sim_results/metrics_20260928_full_grid/hppca/gp_rbf_single_ell_J5_d2_r{rate:g}_sd{seed}/*_results.csv"))
        return (pd.read_csv(f[0]).dataset_hash.iloc[0] if len(f) == 1 else None), "0_3 HPPCA results CSV"
    d = glob.glob(str(PROJECT/f"sim_results/lfm_eigenfunction_20260930_section3_2/lfm_L4_n1000_J5_p50_r{rate:g}_*_sd{seed}_*/dataset_manifest.json"))
    return (json.loads(Path(d[0]).read_text())["dataset_hash"] if len(d) == 1 else None), "0_6 dataset manifest"


def generate(source, rate, seed, path):
    if source == "hppca_rbf":
        from hppca_regular.simulate_and_fit_hppca import main as hppca_main
        argv = ["--n", "1000", "--J", "5", "--p", "50", "--d1", "2", "--d2", "2", "--rate", f"{rate:g}",
                "--truesigma2", "0.25", "--kernel_method", "gp_rbf_single_ell", "--ell_true", "10",
                "--seed", str(seed), "--savepath", str(path.parent), "--write_dataset_only", str(path)]
        with math_threads(1), redirect_stdout(open("/dev/null", "w")):
            hppca_main(argv)
    else:
        from lfm_generated.lfm_design import generate_dataset
        data = generate_dataset(n=1000, J=5, p=50, rate=rate, seed=seed, L=4, ficc=2/3, snr=5.,
                                sigma2=.25, jitter_half_width=4., loading_seed=20260929)
        np.savez_compressed(path, **data)
    with np.load(path, allow_pickle=False) as z:
        return dataset_digest(z["Y_obs"], z["survey_times"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=("hppca_rbf", "lfm_dgm"), required=True)
    ap.add_argument("--rate", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--savepath", type=Path, default=PROJECT/"sim_results/s1_equal_capacity_20261117")
    ap.add_argument("--n_cpus", type=int, default=3)
    ap.add_argument("--iter", type=int, default=50000)
    ap.add_argument("--tolerance", type=float, default=1e-4)
    ap.add_argument("--diagnostic_every", type=int, default=100)
    ap.add_argument("--skip_hppca", action="store_true", help="Smoke-test helper: comparators only.")
    args = ap.parse_args(argv)
    case = f"{args.source}_p50_J5_r{args.rate:g}_sd{args.seed}"
    output = args.savepath.resolve()/args.source/case
    output.mkdir(parents=True, exist_ok=True)
    with (output/".case.lock").open("a") as lock, tempfile.TemporaryDirectory(prefix="s1_inputs_") as scratch:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dataset_path = Path(scratch)/"dataset.npz"
        started = time.perf_counter()
        data_hash = generate(args.source, args.rate, args.seed, dataset_path)
        reference_hash, reference_source = recorded_hash(args.source, args.rate, args.seed)
        meta = dict(source=args.source, rate=args.rate, seed=args.seed, case=case, dataset_hash=data_hash,
                    reference_hash=reference_hash, reference_hash_source=reference_source,
                    bitwise_hash_match=(data_hash == reference_hash),
                    hash_check=("bitwise" if data_hash == reference_hash else
                                "bitwise_mismatch_use_backfill_prediction_match" if reference_hash else "no_reference"),
                    generation_seconds=time.perf_counter()-started, code_revision=CODE_REVISION,
                    data_retention="not_saved_regenerate_from_seed")
        write_json(output/"dataset_manifest.json", meta)
        attempt = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        logs = output/"logs"
        logs.mkdir(exist_ok=True)
        record_path = output/f"run_{attempt}.json"
        record = dict(status="started", settings=json_value(vars(args)), data=meta, stages=[],
                      environment=environment_record([Path(__file__)]))
        write_json(record_path, record)
        failures = []

        def run_stage(name, command, threads, callback):
            log = logs/f"{name}_{attempt}.log"
            stage = dict(name=name, command=command, log=str(log), status="running")
            record["stages"].append(stage)
            write_json(record_path, record)
            try:
                with log.open("a", buffering=1) as stream, redirect_stdout(stream), redirect_stderr(stream), math_threads(threads):
                    print(f"Started {datetime.now(timezone.utc).isoformat()}; arguments={command}")
                    callback(command)
                    print("exit_status=0")
                stage["status"] = "completed"
            except Exception:
                stage.update(status="failed", traceback=traceback.format_exc())
                failures.append(name)
            write_json(record_path, record)

        common = ["--dataset_npz", str(dataset_path), "--fit_seed", str(args.seed)]
        if not args.skip_hppca:
            from hppca_regular.simulate_and_fit_hppca import main as hppca_main
            for d1, d2 in HPPCA_RANKS:
                hargs = [*common, "--savepath", str(output/f"hppca_d{d1}x{d2}"), "--iter", str(args.iter),
                         "--tolerance", str(args.tolerance), "--init_method", "algo1", "--n_cpus", str(args.n_cpus),
                         "--diagnostic_every", str(args.diagnostic_every), "--run_tag", "S1q12", "--resume"]
                if args.source == "hppca_rbf":
                    hargs += ["--fit_ranks", str(d1), str(d2)]
                else:
                    hargs += ["--d1", str(d1), "--d2", str(d2), "--kernel_method", "gp_rbf_single_ell",
                              "--irregular_init", "visit_windows"]
                run_stage(f"hppca_d{d1}x{d2}", hargs, 1, hppca_main)
        from method_comparison.simulate_and_fit_comparison_models import main as comparison_main
        for r in PPCA_RANKS:
            run_stage(f"ppca_r{r}", [*common, "--savepath", str(output/"comparison"), "--methods", "PPCA_iid",
                                     "--ppca_rank", str(r), "--run_tag", f"S1q12_ppca_r{r}"], args.n_cpus, comparison_main)
        ncomp_uni = "5" if args.source == "hppca_rbf" else "10"
        run_stage("mfpca", [*common, "--savepath", str(output/"comparison"), "--methods", "mFPCA_covariance",
                            "mFPCA_inner-product", "--mfpca_rank", str(MFPCA_RANK), "--mfpca_extra_ranks",
                            str(MFPCA_EXTRA), "--mfpca_positive_rank_cap", "--ncomp_uni", ncomp_uni,
                            "--run_tag", "S1q12_mfpca_R20"], args.n_cpus, comparison_main)
        rows = []
        for path in sorted(output.glob("hppca_d*/*_results.csv")):
            row = pd.read_csv(path).iloc[0].to_dict()
            row.update(method=f"HPPCA_d{int(row['d1'])}x{int(row['d2'])}", Q=int(row["d1"])+5*int(row["d2"]),
                       mse_missing=row["mse_missing_hppca"], source_file=str(path))
            rows.append(row)
        for path in sorted((output/"comparison").glob("compare_metrics_partial_*.csv")):
            for row in pd.read_csv(path).to_dict("records"):
                if row["method"] == "PPCA_iid":
                    row.update(method=f"PPCA_r{int(row['ppca_rank'])}", Q=5*int(row["ppca_rank"]))
                else:
                    row.update(Q=int(row.get("retained_rank", MFPCA_RANK)))
                rows.append(dict(row, source_file=str(path)))
        for path in sorted((output/"comparison").glob("*_rank_sensitivity.csv")):
            for row in pd.read_csv(path).to_dict("records"):
                row.update(method=f"{row['method']}_R{int(row['rank_requested'])}", Q=int(row["retained_rank"]),
                           status="completed", source_file=str(path))
                rows.append(row)
        for row in rows:
            row.update(source=args.source, rate=args.rate, seed=args.seed, case=case, s1_dataset_hash=data_hash)
        pd.DataFrame(rows).to_csv(output/"metrics.csv", index=False)
        record.update(status="failed" if failures else "completed", failed_stages=failures,
                      finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(record_path, record)
        if failures:
            raise RuntimeError(f"Failed stages: {', '.join(failures)}")
        print(f"Completed {output}", flush=True)


if __name__ == "__main__":
    main()
