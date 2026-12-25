"""S4 Part A (multi-start) task: regenerate the dataset of an existing algo1 fit (0_3 regular RBF J5/J10 or
0_5 irregular RBF J5; missing .3) and refit HPPCA from another start (algo2_cs, or random with a given
fit_seed) with the unchanged driver and 0_3/0_5 settings. Only results are written; data live in a
node-local temporary directory. The algo1 start is the existing 0_3/0_5 fit (not refitted).

usage: python s4_multistart_case.py --cell {reg_J5,reg_J10,irr_J5} --seed S --start {algo2_cs,random}
         [--fit_seed K] --savepath OUT [--n_cpus 3]
"""
import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # simulations/ (_paths.py)
from _paths import DRIVER, SIM, SRC, N, P, ITER, SMALL, reference_dir, add_src_to_pythonpath
import argparse, glob, json, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--cell", required=True, choices=["reg_J5", "reg_J10", "irr_J5"])
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--start", required=True, choices=["algo2_cs", "random"])
ap.add_argument("--fit_seed", type=int, default=None)
ap.add_argument("--savepath", type=Path, required=True)
ap.add_argument("--n_cpus", type=int, default=3)
a = ap.parse_args()
fit_seed = a.seed if a.start == "algo2_cs" else a.fit_seed
if fit_seed is None:
    sys.exit("--fit_seed is required for random starts")
label = "init2" if a.start == "algo2_cs" else f"random{fit_seed:02d}"
out = a.savepath/a.cell/f"sd{a.seed}"/label
out.mkdir(parents=True, exist_ok=True)
add_src_to_pythonpath()
tmp = Path(tempfile.mkdtemp(prefix=f"s4_{a.cell}_sd{a.seed}_{label}_", dir=os.environ.get("TMPDIR")))
try:
    npz = tmp/"data.npz"
    extra = []
    if a.cell.startswith("reg"):
        J, d = (5, 2) if a.cell == "reg_J5" else (10, 4)
        gen = subprocess.run([sys.executable, str(DRIVER), "--n", str(N), "--J", str(J), "--p", str(P), "--d1", str(d), "--d2", str(d),
                              "--rate", "0.3", "--truesigma2", "0.25", "--kernel_method", "gp_rbf_single_ell", "--seed", str(a.seed),
                              "--ell_true", "10", "--savepath", str(tmp/"u"), "--write_dataset_only", str(npz)], capture_output=True, text=True)
        if gen.returncode:
            sys.exit(gen.stderr[-3000:])
        h = re.search(r"dataset_hash=([0-9a-f]+)", gen.stdout).group(1)
    else:
        sys.path[:0] = [str(SIM), str(SIM/"irregular_times"), str(SRC)]
        from time_design import generate_dataset
        from simulation_utils import dataset_digest
        IRR = reference_dir("irregular_20260929_section3_2")   # irr_J5 regenerates the Section 3.2 irregular data from its saved manifest
        if IRR is None:
            sys.exit("irr_J5 needs HPPCA_REFERENCE_DIR with the irregular-time run manifests (simulate_and_fit_irregular.py output)")
        case = glob.glob(str(IRR/f"window_rbf_n1000_J5_p50_d2x2_r0.3_h4_sd{a.seed}_*"))[0]
        meta = json.load(open(Path(case)/"dataset_manifest.json"))
        data = generate_dataset(**meta["settings"])
        h = dataset_digest(data["Y_obs"], data["survey_times"])
        if h != meta["dataset_hash"]:
            print(f"NOTE regenerated dataset_hash {h} differs from the 0_5 record {meta['dataset_hash']} (last-bit cross-CPU differences)", flush=True)
        np.savez_compressed(npz, **data)
        extra = ["--irregular_init", "visit_windows"]
    print(f"dataset_hash={h}", flush=True)
    subprocess.run([sys.executable, str(DRIVER), "--dataset_npz", str(npz), "--init_method", a.start, "--fit_seed", str(fit_seed),
                    "--iter", str(ITER), "--tolerance", "0.0001", "--n_cpus", str(a.n_cpus), "--diagnostic_every", "100",
                    "--resume", "--savepath", str(out), "--run_tag", f"s4{label}", *extra], check=True)
    print("S4 task done", a.cell, a.seed, label, flush=True)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
