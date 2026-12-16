# -*- coding: utf-8 -*-
"""
t09 | Correlation analysis with a high-leverage outlier
-------------------------------------------------------
Reads data.csv (x, y), runs descriptive statistics, outlier / influence
diagnostics, Pearson / Spearman / Kendall correlations before and after
excluding the detected high-leverage point, OLS regressions, and produces
two publication-ready figures.

Dependencies: numpy, scipy, pandas, matplotlib
Run:  D:/Miniconda/python.exe analysis.py [path_to_data.csv]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATA = (Path(sys.argv[1]) if len(sys.argv) > 1 else
        Path(r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496"
             r"\paper-ready\benchmark\tasks\t09_correlation_outlier\data.csv"))
OUTDIR = HERE
FIG1 = OUTDIR / "figure1.png"
FIG2 = OUTDIR / "figure2.png"

RNG = np.random.default_rng(20261216)
ALPHA = 0.05


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def fisher_ci(r, n, conf=0.95):
    """Fisher z confidence interval for a Pearson correlation."""
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3)
    zc = stats.norm.ppf(1.0 - (1.0 - conf) / 2.0)
    return np.tanh(z - zc * se), np.tanh(z + zc * se)


def bootstrap_pearson_ci(x, y, n_boot=20000, conf=95):
    n = len(x)
    rs = np.empty(n_boot)
    for i in range(n_boot):
        idx = RNG.integers(0, n, n)
        rs[i] = np.corrcoef(x[idx], y[idx])[0, 1]
    lo, hi = np.percentile(rs, [(100 - conf) / 2, 100 - (100 - conf) / 2])
    return lo, hi


def permutation_p(x, y, n_perm=9999):
    r_obs = stats.pearsonr(x, y)[0]
    cnt = 0
    for _ in range(n_perm):
        rp = stats.pearsonr(x, RNG.permutation(y))[0]
        if abs(rp) >= abs(r_obs):
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def ols(y, X):
    """Ordinary least squares with diagnostics."""
    n, p = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    fitted = X @ beta
    resid = y - fitted
    sse = float(resid @ resid)
    df_resid = n - p
    mse = sse / df_resid
    XtX_inv = np.linalg.inv(X.T @ X)
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    cooks = (resid ** 2 / (p * mse)) * (h / (1.0 - h) ** 2)
    # externally studentised (deleted) residuals
    esr = np.empty(n)
    for i in range(n):
        sse_i = sse - resid[i] ** 2 / (1.0 - h[i])
        mse_i = sse_i / (n - p - 1)
        esr[i] = resid[i] / np.sqrt(mse_i * (1.0 - h[i]))
    dffits = esr * np.sqrt(h / (1.0 - h))
    cov_beta = mse * XtX_inv
    se_beta = np.sqrt(np.diag(cov_beta))
    t_beta = beta / se_beta
    p_beta = 2 * stats.t.sf(np.abs(t_beta), df_resid)
    return dict(beta=beta, se_beta=se_beta, t_beta=t_beta, p_beta=p_beta,
                fitted=fitted, resid=resid, sse=sse, df_resid=df_resid,
                mse=mse, h=h, cooks=cooks, esr=esr, dffits=dffits,
                XtX_inv=XtX_inv, n=n, p=p)


def grubbs(a, alpha=0.05):
    """Two-sided Grubbs test for a single outlier."""
    n = len(a)
    G = np.max(np.abs(a - a.mean())) / a.std(ddof=1)
    t = stats.t.ppf(1 - alpha / (2 * n), n - 2)
    Gcrit = (n - 1) / np.sqrt(n) * np.sqrt(t * t / (n - 2 + t * t))
    # approximate p-value via equivalent t statistic
    t_eq = np.sqrt(G * G * n * (n - 2) / ((n - 1) ** 2 - G * G * n))
    p = min(1.0, 2 * n * stats.t.sf(t_eq, n - 2))
    return G, Gcrit, p


# ----------------------------------------------------------------------------
# Load data
# ----------------------------------------------------------------------------
df = pd.read_csv(DATA)
x = df["x"].to_numpy(float)
y = df["y"].to_numpy(float)
n = len(x)
idx = np.arange(1, n + 1)

print("=" * 78)
print("DATA")
print("=" * 78)
print(df.describe().round(3).to_string())

# ----------------------------------------------------------------------------
# Outlier / influence diagnostics (full data)
# ----------------------------------------------------------------------------
X = np.column_stack([np.ones(n), x])
full = ols(y, X)

# Univariate outlier rules
desc = {}
for name, a in [("x", x), ("y", y)]:
    med = np.median(a)
    mad = np.median(np.abs(a - med))
    rz = 0.6745 * (a - med) / mad
    q1, q3 = np.percentile(a, [25, 75])
    iqr = q3 - q1
    out = np.where((a < q1 - 1.5 * iqr) | (a > q3 + 1.5 * iqr))[0]
    G, Gcrit, Gp = grubbs(a)
    desc[name] = dict(median=med, mad=mad, rz=rz, tukey_idx=out,
                      grubbs_G=G, grubbs_crit=Gcrit, grubbs_p=Gp)

# Flag the point(s) exceeding robust-z > 3.5 in either variable
flag = np.where((np.abs(desc["x"]["rz"]) > 3.5) | (np.abs(desc["y"]["rz"]) > 3.5))[0]
assert len(flag) == 1, f"expected exactly one flagged outlier, got {flag}"
out_i = int(flag[0])

print("\n" + "=" * 78)
print("OUTLIER / INFLUENCE DIAGNOSTICS (full data)")
print("=" * 78)
for name in ["x", "y"]:
    d = desc[name]
    print(f"{name}: median={d['median']:.2f}, MAD={d['mad']:.3f}, "
          f"max|robust z|={np.max(np.abs(d['rz'])):.2f}, "
          f"Tukey outliers (1-based)={list(d['tukey_idx'] + 1)}, "
          f"Grubbs G={d['grubbs_G']:.3f} (crit {d['grubbs_crit']:.3f}, p={d['grubbs_p']:.2e})")
print(f"Flagged observation: row {out_i + 1} (data index {out_i}), "
      f"x={x[out_i]:.2f}, y={y[out_i]:.2f}")
print(f"Leverage h_ii = {full['h'][out_i]:.4f} (2p/n = {2 * 2 / n:.4f}); "
      f"Cook's D = {full['cooks'][out_i]:.2f} (4/n = {4 / n:.4f}); "
      f"DFFITS = {full['dffits'][out_i]:.2f}; "
      f"externally studentised residual = {full['esr'][out_i]:.2f} "
      f"(df={full['df_resid'] - 1})")
print("Remaining observations under the full-data fit: "
      f"max h = {np.delete(full['h'], out_i).max():.4f}, "
      f"max Cook's D = {np.delete(full['cooks'], out_i).max():.4f}, "
      f"max |DFFITS| = {np.abs(np.delete(full['dffits'], out_i)).max():.4f}")

# ----------------------------------------------------------------------------
# Correlation analyses: full data vs outlier excluded
# ----------------------------------------------------------------------------
keep = np.ones(n, bool)
keep[out_i] = False
xc, yc = x[keep], y[keep]
nc = len(xc)

print("\n" + "=" * 78)
print("CORRELATION ANALYSES")
print("=" * 78)

res = {}
for label, xv, yv in [("All data", x, y), ("Outlier excluded", xc, yc)]:
    nn = len(xv)
    pear = stats.pearsonr(xv, yv)
    spear = stats.spearmanr(xv, yv)
    kend = stats.kendalltau(xv, yv)
    lo, hi = fisher_ci(pear.statistic, nn)
    out = dict(n=nn, pearson_r=pear.statistic, pearson_p=pear.pvalue,
               pearson_lo=lo, pearson_hi=hi, r2=pear.statistic ** 2,
               spearman_rho=spear.statistic, spearman_p=spear.pvalue,
               kendall_tau=kend.statistic, kendall_p=kend.pvalue)
    res[label] = out
    print(f"\n[{label}] n = {nn}")
    print(f"  Pearson  r = {out['pearson_r']:.3f}, 95% CI [{lo:.3f}, {hi:.3f}], "
          f"p = {out['pearson_p']:.3e}, R^2 = {out['r2']:.3f}")
    print(f"  Spearman rho = {out['spearman_rho']:.3f}, p = {out['spearman_p']:.3e}")
    print(f"  Kendall  tau = {out['kendall_tau']:.3f}, p = {out['kendall_p']:.3e}")

# Extra robustness checks for the outlier-excluded data
lo_b, hi_b = bootstrap_pearson_ci(xc, yc)
p_perm = permutation_p(xc, yc)
print(f"\nOutlier-excluded Pearson: bootstrap 95% CI [{lo_b:.3f}, {hi_b:.3f}] "
      f"(20,000 resamples); permutation p = {p_perm:.3f}")

# Leave-one-out Pearson correlations
loo = np.array([stats.pearsonr(np.delete(x, i), np.delete(y, i))[0] for i in range(n)])
print(f"Leave-one-out Pearson r: dropping row {out_i + 1} -> {loo[out_i]:.3f}; "
      f"dropping any other row -> range [{np.delete(loo, out_i).min():.3f}, "
      f"{np.delete(loo, out_i).max():.3f}]")

# Theil-Sen robust slope
ts_all = stats.theilslopes(y, x, alpha=0.95)
ts_clean = stats.theilslopes(yc, xc, alpha=0.95)
print(f"Theil-Sen slope: all data {ts_all.slope:.3f} "
      f"[{ts_all.low_slope:.3f}, {ts_all.high_slope:.3f}]; "
      f"outlier excluded {ts_clean.slope:.3f} "
      f"[{ts_clean.low_slope:.3f}, {ts_clean.high_slope:.3f}]")

# ----------------------------------------------------------------------------
# OLS regressions: full data vs outlier excluded
# ----------------------------------------------------------------------------
Xc = np.column_stack([np.ones(nc), xc])
clean = ols(yc, Xc)

print("\n" + "=" * 78)
print("OLS REGRESSIONS")
print("=" * 78)
def r2_from_fit(yv, fit):
    return 1 - fit["sse"] / np.sum((yv - yv.mean()) ** 2)


for label, fit, yv in [("All data", full, y), ("Outlier excluded", clean, yc)]:
    print(f"[{label}] n = {fit['n']}, df = {fit['df_resid']}")
    print(f"  intercept = {fit['beta'][0]:.3f} (SE {fit['se_beta'][0]:.3f})")
    print(f"  slope     = {fit['beta'][1]:.3f} (SE {fit['se_beta'][1]:.3f}), "
          f"t = {fit['t_beta'][1]:.3f}, p = {fit['p_beta'][1]:.3e}")
    ci = fit['beta'][1] + np.array([-1, 1]) * stats.t.ppf(0.975, fit['df_resid']) * fit['se_beta'][1]
    print(f"  slope 95% CI [{ci[0]:.3f}, {ci[1]:.3f}], residual SD = {np.sqrt(fit['mse']):.3f}, "
          f"R^2 = {r2_from_fit(yv, fit):.3f}")


print(f"\nR^2 check: full = {r2_from_fit(y, full):.4f}, clean = {r2_from_fit(yc, clean):.4f}")
print(f"Clean-model diagnostics: max h = {clean['h'].max():.4f} "
      f"(at x={xc[np.argmax(clean['h'])]:.2f}), max Cook's D = {clean['cooks'].max():.4f} "
      f"(at x={xc[np.argmax(clean['cooks'])]:.2f}), max |DFFITS| = {np.abs(clean['dffits']).max():.4f}")

# ----------------------------------------------------------------------------
# Figure 1: publication-ready scatter plot (two panels)
# ----------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.labelsize": 11.5,
    "axes.titlesize": 12,
    "axes.linewidth": 0.9,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
    "savefig.dpi": 300,
    "figure.dpi": 150,
})


def plot_panel(ax, xv, yv, fit, color, stats_text, title,
               outlier=None, xlim=None, ylim=None):
    nv = len(xv)
    xbar = xv.mean()
    sxx = np.sum((xv - xbar) ** 2)
    s = np.sqrt(fit["mse"])
    xg = np.linspace(xv.min() - 0.02 * np.ptp(xv), xv.max() + 0.02 * np.ptp(xv), 200)
    yg = fit["beta"][0] + fit["beta"][1] * xg
    tcrit = stats.t.ppf(0.975, fit["df_resid"])
    se_fit = s * np.sqrt(1.0 / nv + (xg - xbar) ** 2 / sxx)
    lo = yg - tcrit * se_fit
    hi = yg + tcrit * se_fit

    ax.fill_between(xg, lo, hi, color=color, alpha=0.16, linewidth=0,
                    label="95% confidence band")
    ax.plot(xg, yg, color=color, lw=1.8, label="OLS regression line")
    if outlier is None:
        ax.scatter(xv, yv, s=42, facecolor=color, edgecolor="white",
                   linewidth=0.7, alpha=0.85, zorder=3, label="Observations")
    else:
        mask = np.ones(nv, bool)
        mask[outlier] = False
        ax.scatter(xv[mask], yv[mask], s=42, facecolor=color, edgecolor="white",
                   linewidth=0.7, alpha=0.85, zorder=3, label="Observations")
        ax.scatter(xv[outlier], yv[outlier], s=95, marker="D", facecolor="#C62828",
                   edgecolor="white", linewidth=0.9, zorder=5,
                   label="High-leverage point")
        ax.annotate(
            "High-leverage point\n(25.0, 35.0)",
            xy=(xv[outlier], yv[outlier]), xycoords="data",
            xytext=(11.2, 22.5), textcoords="data",
            fontsize=9.5, color="#8E1B1B", ha="left", va="center",
            arrowprops=dict(arrowstyle="-|>", color="#C62828", lw=1.2,
                            shrinkA=4, shrinkB=5),
        )

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.text(0.03, 0.97, stats_text, transform=ax.transAxes, ha="left", va="top",
            fontsize=9.3, linespacing=1.35,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="white",
                      edgecolor="#B0B0B0", linewidth=0.7, alpha=0.95))
    ax.grid(True, color="#E5E5E5", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)


fig = plt.figure(figsize=(10.6, 4.6))
gs = GridSpec(1, 2, figure=fig, wspace=0.24, left=0.075, right=0.985,
              bottom=0.14, top=0.90)

ax1 = fig.add_subplot(gs[0, 0])
plot_panel(
    ax1, x, y, full, "#2F5C8F",
    "All data (n = 31)\n"
    f"Pearson r = {res['All data']['pearson_r']:.2f}, p < 0.001\n"
    f"Spearman ρ = {res['All data']['spearman_rho']:.2f}, p = {res['All data']['spearman_p']:.3f}",
    "(a) All observations",
    outlier=out_i, xlim=(1.2, 26.8), ylim=(-3.5, 39.0),
)

ax2 = fig.add_subplot(gs[0, 1])
plot_panel(
    ax2, xc, yc, clean, "#1B7A5A",
    "Outlier excluded (n = 30)\n"
    f"Pearson r = {res['Outlier excluded']['pearson_r']:.2f}, p = {res['Outlier excluded']['pearson_p']:.3f}\n"
    f"Spearman ρ = {res['Outlier excluded']['spearman_rho']:.2f}, p = {res['Outlier excluded']['spearman_p']:.3f}",
    "(b) Excluding the high-leverage point",
    outlier=None, xlim=(1.8, 7.6), ylim=(-3.2, 6.6),
)

ax1.legend(loc="lower right", frameon=True, framealpha=0.95,
           edgecolor="#CCCCCC", borderpad=0.5, handlelength=1.4)
fig.savefig(FIG1, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ----------------------------------------------------------------------------
# Figure 2: influence diagnostics
# ----------------------------------------------------------------------------
fig2, axes = plt.subplots(1, 2, figsize=(10.6, 3.9))
fig2.subplots_adjust(wspace=0.26, left=0.075, right=0.985, bottom=0.17, top=0.88)

ax = axes[0]
ax.vlines(idx, 0, full["cooks"], color="#9AA7B8", lw=1.1, zorder=2)
ax.scatter(idx, full["cooks"], s=26, color="#2F5C8F", zorder=3)
ax.scatter([idx[out_i]], [full["cooks"][out_i]], s=75, marker="D",
           facecolor="#C62828", edgecolor="white", linewidth=0.8, zorder=5)
ax.set_yscale("log")
ax.axhline(4 / n, color="#C62828", ls="--", lw=1.0)
ax.text(n - 0.5, 4 / n * 0.55, "4/n = 0.129", color="#8E1B1B", fontsize=8.8, ha="right")
ax.annotate(f"obs 31\nCook's D = {full['cooks'][out_i]:.1f}",
            xy=(idx[out_i], full["cooks"][out_i]), xytext=(22, 2.0),
            fontsize=8.8, color="#8E1B1B",
            arrowprops=dict(arrowstyle="-|>", color="#C62828", lw=1.0))
ax.set_xlabel("Observation index")
ax.set_ylabel("Cook's distance (log scale)")
ax.set_title("(a) Cook's distance", loc="left", fontweight="bold")
ax.set_xlim(0.5, n + 0.5)
ax.grid(True, axis="y", color="#E5E5E5", linewidth=0.6)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax = axes[1]
ax.vlines(idx, 0, full["h"], color="#9AA7B8", lw=1.1, zorder=2)
ax.scatter(idx, full["h"], s=26, color="#2F5C8F", zorder=3)
ax.scatter([idx[out_i]], [full["h"][out_i]], s=75, marker="D",
           facecolor="#C62828", edgecolor="white", linewidth=0.8, zorder=5)
ax.axhline(2 * 2 / n, color="#C62828", ls="--", lw=1.0)
ax.text(n - 0.5, 2 * 2 / n + 0.025, "2p/n = 0.129", color="#8E1B1B", fontsize=8.8, ha="right")
ax.annotate(f"obs 31\nh = {full['h'][out_i]:.3f}",
            xy=(idx[out_i], full["h"][out_i]), xytext=(21, 0.62),
            fontsize=8.8, color="#8E1B1B",
            arrowprops=dict(arrowstyle="-|>", color="#C62828", lw=1.0))
ax.set_xlabel("Observation index")
ax.set_ylabel("Leverage $h_{ii}$")
ax.set_title("(b) Leverage", loc="left", fontweight="bold")
ax.set_xlim(0.5, n + 0.5)
ax.set_ylim(0, 1.0)
ax.grid(True, axis="y", color="#E5E5E5", linewidth=0.6)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig2.savefig(FIG2, bbox_inches="tight", facecolor="white")
plt.close(fig2)

print("\nFigures saved:")
print(" ", FIG1)
print(" ", FIG2)
