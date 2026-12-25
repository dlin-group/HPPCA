"""Web Table 3 panel B (Web Appendix C.4 and E.5): per-cell summary of the S3b data fitted with iso and diag noise.

usage: python s3b_diag_table.py RESULTS_DIR   (the --savepath of s3b_diag_case.py; run_experiment.py s3bdiag
       writes <out>/s3b_diag). Writes RESULTS_DIR/s8_cell_summary.csv. Results only."""
import glob, sys
import numpy as np, pandas as pd
R = sys.argv[1]
df = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/J*/s3bdiag_metrics.csv")], ignore_index=True)
print("rows", len(df), "converged", df.converged.astype(str).value_counts().to_dict())
w = df.pivot_table(index=["J", "rate", "seed"], columns="noise",
                   values=["max_angle_W1", "max_angle_W2", "mse_missing", "iteration_num", "BIC_subjects",
                           "A_rel_err", "B_rel_err", "ell_rel_bias", "psi_corr", "psi_max_abs_rel_err", "mse_missing_driver"])
w.columns = [f"{a}_{b}" for a, b in w.columns]
w = w.reset_index()
w["mse_red"] = 1 - w.mse_missing_diag / w.mse_missing_iso
w["it_ratio"] = w.iteration_num_diag / w.iteration_num_iso
w["bic_pref_diag"] = w.BIC_subjects_diag < w.BIC_subjects_iso
w["dW2"] = w.max_angle_W2_diag - w.max_angle_W2_iso
g = w.groupby(["J", "rate"])
out = g.agg(n=("seed", "size"),
            psi_corr=("psi_corr_diag", "mean"), psi_corr_min=("psi_corr_diag", "min"),
            psi_maxrel=("psi_max_abs_rel_err_diag", "mean"),
            W1_iso=("max_angle_W1_iso", "mean"), W1_diag=("max_angle_W1_diag", "mean"),
            W2_iso=("max_angle_W2_iso", "mean"), W2_diag=("max_angle_W2_diag", "mean"),
            mse_iso=("mse_missing_iso", "mean"), mse_diag=("mse_missing_diag", "mean"),
            mse_red_mean=("mse_red", "mean"), mse_red_min=("mse_red", "min"),
            it_iso=("iteration_num_iso", "mean"), it_diag=("iteration_num_diag", "mean"),
            it_ratio=("it_ratio", "mean"), bic_diag=("bic_pref_diag", "mean"), dW2_max=("dW2", "max"),
            A_iso=("A_rel_err_iso", "mean"), A_diag=("A_rel_err_diag", "mean"),
            B_iso=("B_rel_err_iso", "mean"), B_diag=("B_rel_err_diag", "mean"),
            ell_iso=("ell_rel_bias_iso", "mean"), ell_diag=("ell_rel_bias_diag", "mean"))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(out.round(4).T)
print("mse reduction (mean of cell means) by cell:", (1 - out.mse_diag / out.mse_iso).round(4).to_dict())
print("all mse lower:", (w.mse_red > 0).all(), "bic diag all:", w.bic_pref_diag.all())
print("driver vs est mse max reldiff", np.nanmax(np.abs(w.mse_missing_driver_diag / w.mse_missing_diag - 1)))
out.to_csv(f"{R}/s8_cell_summary.csv")
