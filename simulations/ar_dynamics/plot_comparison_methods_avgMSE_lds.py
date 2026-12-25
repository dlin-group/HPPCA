import math
import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

parser = argparse.ArgumentParser(description="Plot the AR(1) LDS MSE comparison (Python boxplots of the Figure 2(B) and Web Table 7 data; the paper figures are drawn by simulations/figures/figure_2.R).")
parser.add_argument(
    "--input_csv",
    default=os.path.join("sim_results", "sim_0318_LDSdiag_cmp", "summary", "ALL_runs_combined.csv"),
    help="Combined CSV produced by summarize_results_lds_diag.py.",
)
parser.add_argument(
    "--output_png",
    default=None,
    help="Path for the output figure (default: .../summary/MSE_Comparison_Standard_lds_J<J>.png).",
)
parser.add_argument("--J", type=int, default=None,
    help="Number of visits to plot (5 or 10; Figure 2 and Web Figure 5 are drawn by simulations/figures/figure_2.R). Default: 5.")
args = parser.parse_args()

df = pd.read_csv(args.input_csv)

# Clean method names and set plotting order.
method_map = {
    "HPPCA": "HPPCA",
    "PPCA_iid": "PPCA",
    "mFPCA_covariance": "mFPCA (cov)",
    "mFPCA_inner-product": "mFPCA (inner)",
    "LFM_full_PVE": "LFM (PVE .95)",
    "LFM_full_untrunc": "LFM (untrunc.)",
}
df['method'] = df['method'].map(method_map)
method_order = [m for m in ["HPPCA", "PPCA", "mFPCA (cov)", "mFPCA (inner)", "LFM (PVE .95)", "LFM (untrunc.)"] if m in set(df["method"].dropna())]
df['method'] = pd.Categorical(df['method'], categories=method_order, ordered=True)

# Sort to keep facet order stable.
df = df.sort_values(['r', 'J', 'rho'])
J_plot = 5 if args.J is None else args.J   # the original script dropped J=5 here and so could not draw Figure 2
df = df[df['J'] == J_plot]
if df.empty:
    raise SystemExit(f"No rows with J={J_plot} in {args.input_csv}.")

def format_label(x):
    return f"$p_{{miss}}$={x['r']}, rho={x['rho']}"

df['facet_label'] = df.apply(format_label, axis=1)
facets = df['facet_label'].unique()

n_rows = 3
n_cols = math.ceil(len(facets) / n_rows)

fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 5), sharey=True)
axes = np.array(axes).reshape(-1)

for i, label in enumerate(facets):
    ax = axes[i]
    subset = df[df['facet_label'] == label]
    
    sns.boxplot(data=subset, x='method', y='mse_missing', ax=ax, 
                order=method_order, palette="Set2", fliersize=1)
    
    ax.set_title(label, fontsize=14)
    ax.set_xlabel("")
    ax.set_ylabel("")
    
    ax.tick_params(axis='x', rotation=45, labelsize=12)
    ax.tick_params(axis='y', labelsize=12)

    plt.setp(ax.get_xticklabels(), ha='right')

fig.text(0.02, 0.5, 'MSE (Missing)', va='center', rotation='vertical', fontsize=14, fontweight='bold')
plt.tight_layout(rect=[0.03, 0.03, 1, 0.95])

if args.output_png is None:
    args.output_png = os.path.join("sim_results", "sim_0318_LDSdiag_cmp", "summary", f"MSE_Comparison_Standard_lds_J{J_plot}.png")
output_dir = os.path.dirname(args.output_png)
if output_dir:
    os.makedirs(output_dir, exist_ok=True)
plt.savefig(args.output_png, bbox_inches='tight', dpi=600)
plt.show()
