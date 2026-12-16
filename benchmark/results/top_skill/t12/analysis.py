# -*- coding: utf-8 -*-
"""
t12 | Multiple outcome variables: group comparison (Control vs Treatment)
-----------------------------------------------------------------------
Data: benchmark/tasks/t12_multiple_outcomes/data.csv
Outputs (written next to this script):
  - report.md
  - figure1_distributions.{png,pdf}
  - figure2_effect_sizes.{png,pdf}
  - figure3_multiplicity.{png,pdf}
  - figure4_qq.{png,pdf}
  - tables/*.csv

Methodology follows K-Dense Scientific Agent Skills:
  statistical-analysis v2.0 (Welch t-tests, assumption checks, effect sizes,
  multiplicity correction, sensitivity analyses, APA reporting)
  scientific-visualization v1.4 (honest encodings, raw data shown, Okabe-Ito
  colorblind-safe palette + redundant shape encoding, vector export)
Environment: Python 3.13, numpy, scipy, pandas, matplotlib (no pingouin/statsmodels).
"""

import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
OUTDIR = Path(__file__).resolve().parent
TABLEDIR = OUTDIR / "tables"
TABLEDIR.mkdir(parents=True, exist_ok=True)

DATA_PATH = Path(
    r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496"
    r"\paper-ready\benchmark\tasks\t12_multiple_outcomes\data.csv"
)

OUTCOMES = ["il6", "tnf", "crp", "bmi", "heart_rate"]
LABELS = {
    "il6": "IL-6",
    "tnf": "TNF",
    "crp": "CRP",
    "bmi": "BMI",
    "heart_rate": "Heart rate",
}
SEED = 20261216
N_PERM = 20000
N_BOOT = 10000

# Okabe-Ito colorblind-safe palette
COL_CTRL = "#0072B2"   # blue
COL_TRT = "#D55E00"    # vermillion
COL_RAW = "#0072B2"    # raw p (figure 3)
COL_BH = "#009E73"     # BH q (figure 3)
COL_HOLM = "#CC79A7"   # Holm p (figure 3)
COL_GREY = "0.35"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.grid": False,
})


# ---------------------------------------------------------------------------
# Statistical helpers (implemented with numpy/scipy only)
# ---------------------------------------------------------------------------
def welch_test(a, b):
    """Two-sided Welch t-test and 95% CI for mean(a) - mean(b).

    a = Treatment, b = Control. Positive t / difference means Treatment higher.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n1, n2 = len(a), len(b)
    m1, m2 = a.mean(), b.mean()
    v1, v2 = a.var(ddof=1), b.var(ddof=1)
    diff = m1 - m2
    se = math.sqrt(v1 / n1 + v2 / n2)
    df = (v1 / n1 + v2 / n2) ** 2 / (
        (v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1)
    )
    t_stat = diff / se
    p_val = 2.0 * stats.t.sf(abs(t_stat), df)
    t_crit = stats.t.ppf(0.975, df)
    return {
        "n_trt": n1,
        "n_ctrl": n2,
        "mean_trt": m1,
        "mean_ctrl": m2,
        "sd_trt": math.sqrt(v1),
        "sd_ctrl": math.sqrt(v2),
        "diff": diff,
        "se": se,
        "df": df,
        "t": t_stat,
        "p": p_val,
        "diff_lo": diff - t_crit * se,
        "diff_hi": diff + t_crit * se,
    }


def cohen_d_ci(a, b, alpha=0.05):
    """Cohen's d (pooled SD; positive = Treatment higher) + noncentral-t CI.

    Also returns Hedges' g (exact small-sample correction J).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n1, n2 = len(a), len(b)
    v1, v2 = a.var(ddof=1), b.var(ddof=1)
    sp = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    d = (a.mean() - b.mean()) / sp
    dfree = n1 + n2 - 2
    neff = n1 * n2 / (n1 + n2)
    t_obs = d * math.sqrt(neff)
    center = t_obs  # estimate of noncentrality when d equals observed

    def f_lower(ncp):
        return stats.nct.sf(t_obs, dfree, ncp) - alpha / 2.0

    def f_upper(ncp):
        return stats.nct.cdf(t_obs, dfree, ncp) - alpha / 2.0

    # f_lower(center) > 0; decrease until sign flips
    lo, step = center - 1.0, 1.0
    while f_lower(lo) > 0:
        step *= 2.0
        lo = center - step
    ncp_lo = brentq(f_lower, lo, center)
    # f_upper(center) > 0; increase until sign flips
    hi, step = center + 1.0, 1.0
    while f_upper(hi) > 0:
        step *= 2.0
        hi = center + step
    ncp_hi = brentq(f_upper, center, hi)

    d_lo = ncp_lo / math.sqrt(neff)
    d_hi = ncp_hi / math.sqrt(neff)
    # Exact Hedges' J = Gamma(df/2) / (sqrt(df/2) Gamma((df-1)/2))
    J = math.exp(
        math.lgamma(dfree / 2.0)
        - 0.5 * math.log(dfree / 2.0)
        - math.lgamma((dfree - 1.0) / 2.0)
    )
    return {"d": d, "d_lo": d_lo, "d_hi": d_hi, "g": d * J, "sd_pooled": sp}


def bootstrap_d_ci(a, b, B=N_BOOT, seed=SEED, alpha=0.05):
    """Vectorized bootstrap percentile CI for Cohen's d."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    n1, n2 = len(a), len(b)
    idx1 = rng.integers(0, n1, size=(B, n1))
    idx2 = rng.integers(0, n2, size=(B, n2))
    x1 = a[idx1]
    x2 = b[idx2]
    v1 = x1.var(axis=1, ddof=1)
    v2 = x2.var(axis=1, ddof=1)
    sp = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    d_boot = (x1.mean(axis=1) - x2.mean(axis=1)) / sp
    lo, hi = np.quantile(d_boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def permutation_welch_p(a, b, B=N_PERM, seed=SEED):
    """Two-sided permutation test of the Welch t statistic (label exchangeability)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    pooled = np.concatenate([a, b])
    n1, n2 = len(a), len(b)
    N = n1 + n2
    obs = abs(welch_test(a, b)["t"])
    rng = np.random.default_rng(seed)
    cnt = 0
    chunk = 4000
    for start in range(0, B, chunk):
        m = min(chunk, B - start)
        perm = rng.permuted(np.tile(pooled, (m, 1)), axis=1)
        x1 = perm[:, :n1]
        x2 = perm[:, n1:]
        v1 = x1.var(axis=1, ddof=1)
        v2 = x2.var(axis=1, ddof=1)
        t_perm = (x1.mean(axis=1) - x2.mean(axis=1)) / np.sqrt(
            v1 / n1 + v2 / n2
        )
        cnt += int(np.sum(np.abs(t_perm) >= obs))
    return (cnt + 1) / (B + 1)


def mann_whitney(a, b):
    """Two-sided Mann-Whitney U; positive r_rb/CLES means Treatment tends higher."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    res = stats.mannwhitneyu(a, b, alternative="two-sided")
    n1, n2 = len(a), len(b)
    U_trt = float(res.statistic)  # U for first sample (Treatment)
    cles = U_trt / (n1 * n2)      # P(Treatment > Control) + 0.5 P(tie)
    r_rb = 2.0 * cles - 1.0
    return {"U": U_trt, "p_mwu": float(res.pvalue), "r_rb": r_rb, "cles": cles}


def holm_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        running = max(running, val)
        adj[idx] = running
    return adj


def bh_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="mergesort")
    adj = np.empty(m, dtype=float)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = min(1.0, p[idx] * m / (rank + 1))
        running = min(running, val)
        adj[idx] = running
    return adj


def iqr_outliers(x):
    x = np.asarray(x, dtype=float)
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    mask = (x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)
    return np.sort(x[mask])


def hotelling_t2(X, treat):
    """Hotelling T^2 for two independent groups (direct computation)."""
    X = np.asarray(X, dtype=float)
    treat = np.asarray(treat, dtype=bool)
    A = X[treat]
    B = X[~treat]
    n1, n2 = len(A), len(B)
    p = X.shape[1]
    S1 = np.cov(A, rowvar=False, ddof=1)
    S2 = np.cov(B, rowvar=False, ddof=1)
    Sp = ((n1 - 1) * S1 + (n2 - 1) * S2) / (n1 + n2 - 2)
    d = A.mean(axis=0) - B.mean(axis=0)
    return float((n1 * n2 / (n1 + n2)) * d @ np.linalg.inv(Sp) @ d)


def hotelling_permutation(X, treat, B=N_PERM, seed=SEED):
    """Hotelling T^2 F-approximation p and permutation p (vectorized via
    Sherman-Morrison identity on within-group scatter)."""
    X = np.asarray(X, dtype=float)
    treat = np.asarray(treat, dtype=bool)
    N, p = X.shape
    n1 = int(treat.sum())
    n2 = N - n1
    c = n1 * n2 / N
    Xc = X - X.mean(axis=0)
    Tss = Xc.T @ Xc
    T_inv = np.linalg.inv(Tss)
    d_obs = X[treat].mean(axis=0) - X[~treat].mean(axis=0)
    q_obs = float(d_obs @ T_inv @ d_obs)
    t2 = c * (N - 2) * q_obs / (1.0 - c * q_obs)
    F = (N - p - 1) / (p * (N - 2)) * t2
    p_F = float(stats.f.sf(F, p, N - p - 1))
    # permutation distribution
    rng = np.random.default_rng(seed)
    total = X.sum(axis=0)
    cnt = 0
    chunk = 4000
    for start in range(0, B, chunk):
        m = min(chunk, B - start)
        perms = np.argsort(rng.random((m, N)), axis=1)[:, :n1]
        sums = X[perms].sum(axis=1)  # (m, p)
        D = sums * (1.0 / n1 + 1.0 / n2) - total / n2
        q = np.einsum("bi,ij,bj->b", D, T_inv, D)
        t2_perm = c * (N - 2) * q / (1.0 - c * q)
        cnt += int(np.sum(t2_perm >= t2 - 1e-12))
    p_perm = (cnt + 1) / (B + 1)
    return {
        "T2": t2,
        "F": float(F),
        "df1": p,
        "df2": N - p - 1,
        "p_F": p_F,
        "p_perm": p_perm,
    }


def detectable_d(n1, n2, alpha=0.05, power=0.80):
    """Smallest |d| with given two-sided power (exact noncentral t, equal variance)."""
    dfree = n1 + n2 - 2
    neff = n1 * n2 / (n1 + n2)
    tcrit = stats.t.ppf(1.0 - alpha / 2.0, dfree)

    def pow_d(d):
        ncp = d * math.sqrt(neff)
        return stats.nct.sf(tcrit, dfree, ncp) + stats.nct.cdf(-tcrit, dfree, ncp)

    # Upper bound kept at 1.5: larger ncp can make scipy's nct.cdf underflow to NaN,
    # and the 80%-power threshold for n=28/group is far below 1.5.
    return float(brentq(lambda d: pow_d(d) - power, 0.01, 1.5))


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def _strip_leading_zero(s):
    return s[1:] if s.startswith("0.") else s


def p_eq(p):
    """APA-style p suffix without the leading 'p': '< .001' or '= .141'."""
    return "< .001" if p < 0.001 else f"= {_strip_leading_zero(f'{p:.3f}')}"


def p_apa(p, symbol="p"):
    return f"{symbol} < .001" if p < 0.001 else f"{symbol} = {_strip_leading_zero(f'{p:.3f}')}"


def p_tab(p):
    if p < 0.001:
        return f"{p:.2e}"
    return f"{p:.4f}"


def p_cell(p):
    """p value for a markdown table cell / label (no leading zero)."""
    return "< .001" if p < 0.001 else _strip_leading_zero(f"{p:.3f}")


# ---------------------------------------------------------------------------
# Load and validate data
# ---------------------------------------------------------------------------
print(f"Reading data from: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)

required = ["group"] + OUTCOMES
assert list(df.columns) == required, f"Unexpected columns: {list(df.columns)}"
assert set(df["group"].dropna().unique()) == {"Control", "Treatment"}, "Unexpected group labels"

n_total = len(df)
n_ctrl = int((df["group"] == "Control").sum())
n_trt = int((df["group"] == "Treatment").sum())
n_missing = int(df.isna().sum().sum())
n_duplicates = int(df.duplicated().sum())
nonfinite = int((~np.isfinite(df[OUTCOMES].to_numpy(dtype=float))).sum())

print(f"Rows: {n_total} | Control: {n_ctrl} | Treatment: {n_trt}")
print(f"Missing cells: {n_missing} | Duplicate rows: {n_duplicates} | Non-finite: {nonfinite}")
assert n_missing == 0 and nonfinite == 0

ctrl_df = df[df["group"] == "Control"]
trt_df = df[df["group"] == "Treatment"]

# ---------------------------------------------------------------------------
# Main analysis per outcome
# ---------------------------------------------------------------------------
results = {}
desc_rows = []
assump_rows = []

for i, o in enumerate(OUTCOMES):
    c = ctrl_df[o].to_numpy(dtype=float)
    t = trt_df[o].to_numpy(dtype=float)
    w = welch_test(t, c)
    dres = cohen_d_ci(t, c)
    boot_lo, boot_hi = bootstrap_d_ci(t, c, B=N_BOOT, seed=SEED + i)
    mw = mann_whitney(t, c)
    p_perm = permutation_welch_p(t, c, B=N_PERM, seed=SEED + i)

    cW, c_p = stats.shapiro(c)
    tW, t_p = stats.shapiro(t)
    lev = stats.levene(t, c, center="median")
    out_c = iqr_outliers(c)
    out_t = iqr_outliers(t)

    results[o] = {
        "outcome": o,
        "label": LABELS[o],
        **w,
        **dres,
        "d_boot_lo": boot_lo,
        "d_boot_hi": boot_hi,
        **mw,
        "p_perm": p_perm,
        "ctrl_median": float(np.median(c)),
        "ctrl_q1": float(np.percentile(c, 25)),
        "ctrl_q3": float(np.percentile(c, 75)),
        "ctrl_min": float(c.min()),
        "ctrl_max": float(c.max()),
        "ctrl_skew": float(stats.skew(c, bias=False)),
        "ctrl_W": float(cW),
        "ctrl_pSW": float(c_p),
        "trt_median": float(np.median(t)),
        "trt_q1": float(np.percentile(t, 25)),
        "trt_q3": float(np.percentile(t, 75)),
        "trt_min": float(t.min()),
        "trt_max": float(t.max()),
        "trt_skew": float(stats.skew(t, bias=False)),
        "trt_W": float(tW),
        "trt_pSW": float(t_p),
        "levene_F": float(lev.statistic),
        "levene_p": float(lev.pvalue),
        "var_ratio": float(t.var(ddof=1) / c.var(ddof=1)),
        "ctrl_outliers": out_c.tolist(),
        "trt_outliers": out_t.tolist(),
    }

    for g, grp in [("Control", c), ("Treatment", t)]:
        desc_rows.append({
            "outcome": o,
            "label": LABELS[o],
            "group": g,
            "n": len(grp),
            "mean": grp.mean(),
            "sd": grp.std(ddof=1),
            "se": stats.sem(grp),
            "median": np.median(grp),
            "q1": np.percentile(grp, 25),
            "q3": np.percentile(grp, 75),
            "min": grp.min(),
            "max": grp.max(),
            "skew": stats.skew(grp, bias=False),
            "shapiro_W": cW if g == "Control" else tW,
            "shapiro_p": c_p if g == "Control" else t_p,
        })

    assump_rows.append({
        "outcome": o,
        "label": LABELS[o],
        "shapiro_W_control": cW,
        "shapiro_p_control": c_p,
        "shapiro_W_treatment": tW,
        "shapiro_p_treatment": t_p,
        "levene_F": lev.statistic,
        "levene_p": lev.pvalue,
        "var_ratio_trt_ctrl": t.var(ddof=1) / c.var(ddof=1),
        "outliers_control": ", ".join(f"{v:.2f}" for v in out_c) if len(out_c) else "",
        "outliers_treatment": ", ".join(f"{v:.2f}" for v in out_t) if len(out_t) else "",
    })

# multiplicity adjustments (family = 5 outcomes)
p_raw_arr = np.array([results[o]["p"] for o in OUTCOMES])
p_holm_arr = holm_adjust(p_raw_arr)
q_bh_arr = bh_adjust(p_raw_arr)
for o, ph, qb in zip(OUTCOMES, p_holm_arr, q_bh_arr):
    results[o]["p_holm"] = float(ph)
    results[o]["q_bh"] = float(qb)

p_mwu_arr = np.array([results[o]["p_mwu"] for o in OUTCOMES])
p_mwu_holm_arr = holm_adjust(p_mwu_arr)
for o, ph in zip(OUTCOMES, p_mwu_holm_arr):
    results[o]["p_mwu_holm"] = float(ph)

# Sanity check: Welch p equals scipy directly
for o in OUTCOMES:
    c = ctrl_df[o].to_numpy(dtype=float)
    t = trt_df[o].to_numpy(dtype=float)
    p_scipy = stats.ttest_ind(t, c, equal_var=False).pvalue
    assert abs(p_scipy - results[o]["p"]) < 1e-12, f"p mismatch for {o}"

# ---------------------------------------------------------------------------
# Sensitivity analyses
# ---------------------------------------------------------------------------
# (a) BMI excluding IQR-flagged Control values
c_bmi = ctrl_df["bmi"].to_numpy(dtype=float)
t_bmi = trt_df["bmi"].to_numpy(dtype=float)
bmi_out = iqr_outliers(c_bmi)
keep_mask = np.ones(len(c_bmi), dtype=bool)
for v in bmi_out:
    keep_mask &= ~np.isclose(c_bmi, v)
c_bmi_keep = c_bmi[keep_mask]
bmi_sens = welch_test(t_bmi, c_bmi_keep)
bmi_sens["n_ctrl_keep"] = int(len(c_bmi_keep))
bmi_sens["mean_ctrl_keep"] = float(c_bmi_keep.mean())
bmi_sens["sd_ctrl_keep"] = float(c_bmi_keep.std(ddof=1))
bmi_sens["excluded"] = [float(v) for v in np.sort(bmi_out)]

# (b) Global Hotelling T^2 with permutation p
X = df[OUTCOMES].to_numpy(dtype=float)
treat_mask = (df["group"] == "Treatment").to_numpy()
hot = hotelling_permutation(X, treat_mask, B=N_PERM, seed=SEED)
# validate fast T2 against direct computation
t2_direct = hotelling_t2(X, treat_mask)
assert abs(t2_direct - hot["T2"]) < 1e-8, (t2_direct, hot["T2"])

# (c) Correlations among outcomes
corr_spearman = df[OUTCOMES].corr(method="spearman")
corr_pearson = df[OUTCOMES].corr(method="pearson")

# (d) Sensitivity / detectable effect size
d80_05 = detectable_d(n_trt, n_ctrl, alpha=0.05, power=0.80)
d80_01 = detectable_d(n_trt, n_ctrl, alpha=0.01, power=0.80)

# (e) leave-one-out? Not needed; report other sensitivity checks.

# ---------------------------------------------------------------------------
# Save CSV tables
# ---------------------------------------------------------------------------
desc_df = pd.DataFrame(desc_rows)
desc_df.to_csv(TABLEDIR / "descriptives.csv", index=False, encoding="utf-8-sig")

assump_df = pd.DataFrame(assump_rows)
assump_df.to_csv(TABLEDIR / "assumption_checks.csv", index=False, encoding="utf-8-sig")

primary_rows = []
for o in OUTCOMES:
    r = results[o]
    primary_rows.append({
        "outcome": o,
        "label": r["label"],
        "n_control": r["n_ctrl"],
        "mean_control": r["mean_ctrl"],
        "sd_control": r["sd_ctrl"],
        "n_treatment": r["n_trt"],
        "mean_treatment": r["mean_trt"],
        "sd_treatment": r["sd_trt"],
        "mean_diff_trt_minus_ctrl": r["diff"],
        "diff_ci95_low": r["diff_lo"],
        "diff_ci95_high": r["diff_hi"],
        "welch_t": r["t"],
        "welch_df": r["df"],
        "p_raw": r["p"],
        "p_holm": r["p_holm"],
        "q_bh": r["q_bh"],
        "cohen_d": r["d"],
        "d_ci95_low": r["d_lo"],
        "d_ci95_high": r["d_hi"],
        "d_ci95_boot_low": r["d_boot_lo"],
        "d_ci95_boot_high": r["d_boot_hi"],
        "hedges_g": r["g"],
        "sd_pooled": r["sd_pooled"],
    })
primary_df = pd.DataFrame(primary_rows)
primary_df.to_csv(TABLEDIR / "primary_results.csv", index=False, encoding="utf-8-sig")

sens_rows = []
for o in OUTCOMES:
    r = results[o]
    sens_rows.append({
        "outcome": o,
        "label": r["label"],
        "mwu_U_treatment": r["U"],
        "p_mwu": r["p_mwu"],
        "p_mwu_holm": r["p_mwu_holm"],
        "rank_biserial_r": r["r_rb"],
        "cles": r["cles"],
        "p_permutation_welch": r["p_perm"],
        "d_boot_ci95_low": r["d_boot_lo"],
        "d_boot_ci95_high": r["d_boot_hi"],
    })
sens_df = pd.DataFrame(sens_rows)
sens_df.to_csv(TABLEDIR / "sensitivity_results.csv", index=False, encoding="utf-8-sig")

pd.DataFrame([{
    "excluded_control_bmi_values": "; ".join(f"{v:.2f}" for v in bmi_sens["excluded"]),
    "n_control_remaining": bmi_sens["n_ctrl_keep"],
    "mean_control_remaining": bmi_sens["mean_ctrl_keep"],
    "sd_control_remaining": bmi_sens["sd_ctrl_keep"],
    "mean_treatment": bmi_sens["mean_trt"],
    "sd_treatment": bmi_sens["sd_trt"],
    "mean_diff": bmi_sens["diff"],
    "diff_ci95_low": bmi_sens["diff_lo"],
    "diff_ci95_high": bmi_sens["diff_hi"],
    "welch_t": bmi_sens["t"],
    "welch_df": bmi_sens["df"],
    "p_raw": bmi_sens["p"],
}]).to_csv(TABLEDIR / "bmi_outlier_sensitivity.csv", index=False, encoding="utf-8-sig")

pd.DataFrame([{
    "hotelling_T2": hot["T2"],
    "F": hot["F"],
    "df1": hot["df1"],
    "df2": hot["df2"],
    "p_F": hot["p_F"],
    "p_permutation": hot["p_perm"],
    "n_permutations": N_PERM,
}]).to_csv(TABLEDIR / "global_hotelling.csv", index=False, encoding="utf-8-sig")

corr_spearman.to_csv(TABLEDIR / "correlations_spearman.csv", encoding="utf-8-sig")
corr_pearson.to_csv(TABLEDIR / "correlations_pearson.csv", encoding="utf-8-sig")

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def save_fig(fig, stem, dpi=300):
    png = OUTDIR / f"{stem}.png"
    pdf = OUTDIR / f"{stem}.pdf"
    fig.savefig(png, dpi=dpi, facecolor="white", bbox_inches=None)
    fig.savefig(pdf, facecolor="white", bbox_inches=None)
    plt.close(fig)
    print(f"Saved: {png.name}, {pdf.name}")


def make_figure1():
    fig, axes = plt.subplots(
        2, 3, figsize=(180 / 25.4, 128 / 25.4), layout="constrained"
    )
    axes = axes.ravel()
    for i, o in enumerate(OUTCOMES):
        ax = axes[i]
        c = ctrl_df[o].to_numpy(dtype=float)
        t = trt_df[o].to_numpy(dtype=float)
        r = results[o]

        rng = np.random.default_rng(SEED + i)
        jc = rng.uniform(-0.12, 0.12, len(c))
        jt = rng.uniform(-0.12, 0.12, len(t))

        bp = ax.boxplot(
            [c, t],
            positions=[0, 1],
            widths=0.52,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="black", linewidth=1.3),
            whiskerprops=dict(linewidth=1.0, color="0.35"),
            capprops=dict(linewidth=1.0, color="0.35"),
            boxprops=dict(linewidth=1.2),
            zorder=1,
        )
        for patch, color in zip(bp["boxes"], [COL_CTRL, COL_TRT]):
            patch.set_facecolor(mcolors.to_rgba(color, 0.12))
            patch.set_edgecolor(color)
            patch.set_linewidth(1.2)
        for med in bp["medians"]:
            med.set_color("black")
            med.set_linewidth(1.3)

        ax.scatter(
            0 + jc, c, s=17, marker="o",
            facecolor=mcolors.to_rgba(COL_CTRL, 0.78),
            edgecolor="none", zorder=3,
        )
        ax.scatter(
            1 + jt, t, s=19, marker="^",
            facecolor=mcolors.to_rgba(COL_TRT, 0.78),
            edgecolor="none", zorder=3,
        )
        ax.scatter(
            [0, 1], [c.mean(), t.mean()], marker="D", s=30,
            facecolor="white", edgecolor="black", linewidth=0.9, zorder=4,
        )

        lo = min(c.min(), t.min())
        hi = max(c.max(), t.max())
        rng_y = hi - lo
        ax.set_ylim(lo - 0.09 * rng_y, hi + 0.31 * rng_y)
        ax.set_xlim(-0.55, 1.55)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Control\n(n = 28)", "Treatment\n(n = 28)"])
        ax.set_title(LABELS[o], loc="left", fontweight="bold")
        ax.set_ylabel("Observed value")
        ax.text(
            0.5, 0.98,
            f"Welch p {p_eq(r['p'])}\nHolm p {p_eq(r['p_holm'])}",
            transform=ax.transAxes, ha="center", va="top", fontsize=6.8,
            linespacing=1.15,
        )
        ax.tick_params(length=2.5, pad=2)

    # key / notes panel
    ax = axes[5]
    ax.axis("off")
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COL_CTRL,
               markeredgecolor="none", markersize=6.5, label="Control (n = 28)"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=COL_TRT,
               markeredgecolor="none", markersize=6.5, label="Treatment (n = 28)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
               markeredgecolor="black", markersize=5.5, label="Group mean"),
    ]
    ax.legend(
        handles=handles, loc="upper left", frameon=False, fontsize=7.6,
        borderaxespad=0.0, handletextpad=0.4, labelspacing=0.55,
    )
    ax.text(
        0.0, 0.62,
        "Box: median and interquartile range (IQR)\n"
        "Whiskers: 1.5 × IQR\n"
        "Points: all raw observations (jittered horizontally)\n\n"
        "Panel text: two-sided Welch t-test p value,\n"
        "with Holm-adjusted p across the 5 outcomes.\n\n"
        "All 56 observations are shown; no missing values.\n"
        "No measurement units were supplied with the data.",
        transform=ax.transAxes, va="top", ha="left",
        fontsize=7.2, linespacing=1.35,
    )
    save_fig(fig, "figure1_distributions")


def make_figure2():
    fig, (ax, axt) = plt.subplots(
        1, 2, figsize=(180 / 25.4, 102 / 25.4),
        gridspec_kw={"width_ratios": [3.0, 2.15]}, layout="constrained",
    )
    ys = np.arange(len(OUTCOMES))[::-1]
    ylim = (-0.6, 5.05)
    for y, o in zip(ys, OUTCOMES):
        r = results[o]
        sig = r["p_holm"] < 0.05
        edge = COL_TRT if sig else COL_CTRL
        ax.errorbar(
            r["d"], y,
            xerr=[[r["d"] - r["d_lo"]], [r["d_hi"] - r["d"]]],
            fmt="none", ecolor="0.25", elinewidth=1.1,
            capsize=3.0, capthick=1.1, zorder=3,
        )
        ax.plot(
            r["d"], y, marker="o", markersize=7.3,
            markerfacecolor=(COL_TRT if sig else "white"),
            markeredgecolor=edge, markeredgewidth=1.5, zorder=4,
        )
    ax.axvline(0.0, color="black", linewidth=0.9, zorder=1)
    for ref in (-0.8, -0.5, 0.5, 0.8):
        ax.axvline(ref, color="0.78", linewidth=0.7, linestyle=(0, (2, 2)), zorder=0)
    ax.set_yticks(ys)
    ax.set_yticklabels([LABELS[o] for o in OUTCOMES])
    ax.set_xlim(-1.05, 2.45)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Cohen's d (Treatment − Control), 95% CI")
    ax.set_title("Standardized mean differences", loc="left")
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COL_TRT,
               markeredgecolor=COL_TRT, markersize=7.0,
               label="Holm-significant (p < .05)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor=COL_CTRL, markersize=7.0,
               label="Not significant after Holm"),
    ]
    ax.legend(
        handles=handles, loc="lower right", frameon=False, fontsize=6.9,
        handletextpad=0.4, labelspacing=0.45, borderaxespad=0.2,
    )

    axt.set_xlim(0, 1)
    axt.set_ylim(*ylim)
    axt.axis("off")
    axt.text(
        0.0, 4.78,
        "Cohen's d [95% CI]\nHolm-adjusted p",
        fontsize=7.4, va="top", ha="left", linespacing=1.25,
    )
    for y, o in zip(ys, OUTCOMES):
        r = results[o]
        txt = (
            f"d = {r['d']:.2f} [{r['d_lo']:.2f}, {r['d_hi']:.2f}]\n"
            f"Holm p {p_eq(r['p_holm'])}"
        )
        axt.text(0.0, y, txt, fontsize=7.4, va="center", ha="left", linespacing=1.25)
    save_fig(fig, "figure2_effect_sizes")


def make_figure3():
    fig, (ax, axt) = plt.subplots(
        1, 2, figsize=(180 / 25.4, 102 / 25.4),
        gridspec_kw={"width_ratios": [3.0, 2.15]}, layout="constrained",
    )
    ys = np.arange(len(OUTCOMES))[::-1]
    ylim = (-0.55, 5.05)
    thresh = -math.log10(0.05)
    ax.axvspan(thresh, 6.35, color="0.93", zorder=0)
    ax.axvline(thresh, color="0.25", linewidth=0.9, linestyle="--", zorder=2)
    ax.text(
        thresh + 0.08, 4.78, "p < .05 threshold",
        fontsize=6.8, color="0.25", va="top", ha="left",
    )
    for y, o in zip(ys, OUTCOMES):
        r = results[o]
        x_raw = -math.log10(r["p"])
        x_bh = -math.log10(r["q_bh"])
        x_holm = -math.log10(r["p_holm"])
        ax.plot([min(x_raw, x_holm), max(x_raw, x_holm)], [y, y],
                color="0.65", linewidth=1.1, zorder=1)
        # vertical offsets only for display; x encodes the p value
        ax.plot(x_raw, y + 0.13, marker="o", markersize=7.0,
                markerfacecolor=COL_RAW, markeredgecolor="black",
                markeredgewidth=0.55, zorder=4)
        ax.plot(x_bh, y, marker="s", markersize=6.2,
                markerfacecolor="white", markeredgecolor=COL_BH,
                markeredgewidth=1.5, zorder=4)
        ax.plot(x_holm, y - 0.13, marker="^", markersize=7.2,
                markerfacecolor=COL_HOLM, markeredgecolor="black",
                markeredgewidth=0.55, zorder=4)
    ax.set_yticks(ys)
    ax.set_yticklabels([LABELS[o] for o in OUTCOMES])
    ax.set_xlim(0.0, 6.3)
    ax.set_ylim(*ylim)
    ax.set_xticks(range(0, 7))
    ax.set_xlabel("−log10(p)  (higher = smaller p)")
    ax.set_title("Raw vs multiplicity-adjusted p values", loc="left")
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COL_RAW,
               markeredgecolor="black", markeredgewidth=0.55, markersize=7.0,
               label="Raw Welch p"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="white",
               markeredgecolor=COL_BH, markeredgewidth=1.5, markersize=6.2,
               label="BH q (FDR)"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=COL_HOLM,
               markeredgecolor="black", markeredgewidth=0.55, markersize=7.2,
               label="Holm p (FWER)"),
    ]
    ax.legend(
        handles=handles, loc="lower right", frameon=True, facecolor="white",
        edgecolor="none", framealpha=0.92, fontsize=6.9, handletextpad=0.4,
        labelspacing=0.45, borderaxespad=0.3,
    )

    axt.set_xlim(0, 1)
    axt.set_ylim(*ylim)
    axt.axis("off")
    axt.text(
        0.0, 4.78, "Raw p and adjusted values",
        fontsize=7.4, va="top", ha="left",
    )
    for y, o in zip(ys, OUTCOMES):
        r = results[o]
        txt = (
            f"raw p {p_eq(r['p'])}\n"
            f"BH q {p_eq(r['q_bh'])}; Holm p {p_eq(r['p_holm'])}"
        )
        axt.text(0.0, y, txt, fontsize=7.4, va="center", ha="left", linespacing=1.25)
    save_fig(fig, "figure3_multiplicity")


def make_figure4():
    fig, axes = plt.subplots(
        2, 3, figsize=(180 / 25.4, 120 / 25.4), layout="constrained"
    )
    axes = axes.ravel()
    for i, o in enumerate(OUTCOMES):
        ax = axes[i]
        texts = []
        for g, color, marker in [("Control", COL_CTRL, "o"), ("Treatment", COL_TRT, "^")]:
            x = df.loc[df["group"] == g, o].to_numpy(dtype=float)
            z = (x - x.mean()) / x.std(ddof=1)
            z_sorted = np.sort(z)
            n = len(z_sorted)
            theo = stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n)
            ax.scatter(theo, z_sorted, s=16, marker=marker,
                       facecolor=mcolors.to_rgba(color, 0.78),
                       edgecolor="none", zorder=3)
            W, pw = stats.shapiro(x)
            texts.append(f"{g}: p = {p_cell(pw)}")
        ax.plot([-2.6, 2.6], [-2.6, 2.6], color="black", linewidth=0.9, zorder=1)
        ax.set_xlim(-2.6, 2.6)
        ax.set_ylim(-2.9, 2.9)
        ax.set_title(LABELS[o], loc="left", fontweight="bold")
        ax.set_xlabel("Theoretical normal quantile")
        if i % 3 == 0:
            ax.set_ylabel("Standardized value (z)")
        ax.tick_params(length=2.5, pad=2)
        ax.text(
            0.03, 0.97,
            "Shapiro–Wilk\n" + "\n".join(texts),
            transform=ax.transAxes, ha="left", va="top", fontsize=6.5,
            linespacing=1.25,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                      edgecolor="none", alpha=0.82),
        )
    ax = axes[5]
    ax.axis("off")
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COL_CTRL,
               markeredgecolor="none", markersize=6.5, label="Control"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=COL_TRT,
               markeredgecolor="none", markersize=6.5, label="Treatment"),
        Line2D([0], [0], color="black", linewidth=0.9, label="y = x reference"),
    ]
    ax.legend(
        handles=handles, loc="upper left", frameon=False, fontsize=7.6,
        borderaxespad=0.0, handletextpad=0.4, labelspacing=0.55,
    )
    ax.text(
        0.0, 0.60,
        "Q–Q plots of within-group standardized values\n"
        "(z = (x − group mean) / group SD).\n\n"
        "Points close to the y = x line indicate\n"
        "approximate normality within each group.\n\n"
        "n = 28 per group; no missing values.\n"
        "Shapiro–Wilk p values are shown in each panel.",
        transform=ax.transAxes, va="top", ha="left",
        fontsize=7.2, linespacing=1.35,
    )
    save_fig(fig, "figure4_qq")


print("Running figures...")
make_figure1()
make_figure2()
make_figure3()
make_figure4()

# ---------------------------------------------------------------------------
# Build report.md
# ---------------------------------------------------------------------------
# Table 1 rows
t1_lines = []
for o in OUTCOMES:
    r = results[o]
    for g, prefix in [("Control", "ctrl"), ("Treatment", "trt")]:
        mean_val = r["mean_ctrl"] if g == "Control" else r["mean_trt"]
        sd_val = r["sd_ctrl"] if g == "Control" else r["sd_trt"]
        t1_lines.append(
            f"| {LABELS[o]} | {g} | 28 | {mean_val:.2f} | {sd_val:.2f} | "
            f"{r[prefix + '_median']:.2f} | {r[prefix + '_q1']:.2f} | {r[prefix + '_q3']:.2f} | "
            f"{r[prefix + '_min']:.2f} | {r[prefix + '_max']:.2f} | {r[prefix + '_skew']:.2f} |"
        )
table1 = "\n".join(t1_lines)

# Table 2 rows
t2_lines = []
for o in OUTCOMES:
    r = results[o]
    out_bits = []
    if r["ctrl_outliers"]:
        out_bits.append("Control: " + ", ".join(f"{v:.2f}" for v in r["ctrl_outliers"]))
    if r["trt_outliers"]:
        out_bits.append("Treatment: " + ", ".join(f"{v:.2f}" for v in r["trt_outliers"]))
    out_txt = "; ".join(out_bits) if out_bits else "—"
    t2_lines.append(
        f"| {LABELS[o]} | {r['ctrl_W']:.3f} ({r['ctrl_pSW']:.3f}) | "
        f"{r['trt_W']:.3f} ({r['trt_pSW']:.3f}) | "
        f"{r['levene_F']:.2f} ({r['levene_p']:.3f}) | {r['var_ratio']:.2f} | {out_txt} |"
    )
table2 = "\n".join(t2_lines)

# Table 3 rows
t3_lines = []
for o in OUTCOMES:
    r = results[o]
    t3_lines.append(
        f"| {LABELS[o]} | {r['diff']:.2f} [{r['diff_lo']:.2f}, {r['diff_hi']:.2f}] | "
        f"{r['t']:.2f} ({r['df']:.2f}) | {p_cell(r['p'])} | {p_cell(r['p_holm'])} | "
        f"{p_cell(r['q_bh'])} | {r['d']:.2f} [{r['d_lo']:.2f}, {r['d_hi']:.2f}] | {r['g']:.2f} |"
    )
table3 = "\n".join(t3_lines)

# Table 4 rows
t4_lines = []
for o in OUTCOMES:
    r = results[o]
    mwu_p = p_cell(r["p_mwu"])
    mwu_h = p_cell(r["p_mwu_holm"])
    perm_p = p_cell(r["p_perm"])
    t4_lines.append(
        f"| {LABELS[o]} | {r['U']:.1f} | {mwu_p} | {mwu_h} | {r['r_rb']:.2f} | "
        f"{r['cles']:.2f} | {perm_p} |"
    )
table4 = "\n".join(t4_lines)

# Table 5 (Spearman correlations)
corr_rows = []
for o_row in OUTCOMES:
    vals = [f"{corr_spearman.loc[o_row, o_col]:.2f}" for o_col in OUTCOMES]
    corr_rows.append(f"| {LABELS[o_row]} | " + " | ".join(vals) + " |")
table5 = "\n".join(corr_rows)
corr_header = "| 指标 | " + " | ".join(LABELS[o] for o in OUTCOMES) + " |"
corr_sep = "|---|" + "|".join(["---"] * len(OUTCOMES)) + "|"

# Outcome-specific sentences (APA style)
outcome_sentences = []
for o in OUTCOMES:
    r = results[o]
    sig_holm = r["p_holm"] < 0.05
    tag = "（Holm 校正后显著）" if sig_holm else "（Holm 校正后不显著）"
    outcome_sentences.append(
        f"- **{LABELS[o]}**{tag}：Treatment 组 *M* = {r['mean_trt']:.2f}，*SD* = {r['sd_trt']:.2f}；"
        f"Control 组 *M* = {r['mean_ctrl']:.2f}，*SD* = {r['sd_ctrl']:.2f}。"
        f"均值差（Treatment − Control）= {r['diff']:.2f}，95% CI [{r['diff_lo']:.2f}, {r['diff_hi']:.2f}]；"
        f"*t*({r['df']:.2f}) = {r['t']:.2f}，{p_apa(r['p'], '*p*')}，"
        f"Cohen's *d* = {r['d']:.2f}，95% CI [{r['d_lo']:.2f}, {r['d_hi']:.2f}]，"
        f"Hedges' *g* = {r['g']:.2f}；Holm 校正 {p_apa(r['p_holm'], '*p*')}，BH *q* {p_eq(r['q_bh'])}。"
    )
outcome_text = "\n".join(outcome_sentences)

# bootstrap CI sentence
boot_sentence = (
    f"Bootstrap 百分位 95% CI 与解析 CI 基本一致："
    f"IL-6 [{results['il6']['d_boot_lo']:.2f}, {results['il6']['d_boot_hi']:.2f}]，"
    f"TNF [{results['tnf']['d_boot_lo']:.2f}, {results['tnf']['d_boot_hi']:.2f}]，"
    f"CRP [{results['crp']['d_boot_lo']:.2f}, {results['crp']['d_boot_hi']:.2f}]，"
    f"BMI [{results['bmi']['d_boot_lo']:.2f}, {results['bmi']['d_boot_hi']:.2f}]，"
    f"心率 [{results['heart_rate']['d_boot_lo']:.2f}, {results['heart_rate']['d_boot_hi']:.2f}]。"
)
bmi_excl_str = ", ".join(f"{v:.2f}" for v in bmi_sens["excluded"])
min_holm_null = min(
    results["il6"]["p_holm"], results["bmi"]["p_holm"], results["heart_rate"]["p_holm"]
)

report = f"""# Control 与 Treatment 在 5 个结局指标上的组间比较：统计分析报告

- **任务**：t12 — 多个结局变量的组间比较
- **数据**：`data.csv`（{n_total} 行 × 6 列：`group`, `il6`, `tnf`, `crp`, `bmi`, `heart_rate`）
- **分析日期**：2026-12-16
- **分析代码**：`analysis.py`（读取数据、计算全部统计量并生成图表、表格与本报告）
- **输出目录**：`{OUTDIR}`

## 摘要

本分析比较 Control 组（n = {n_ctrl}）与 Treatment 组（n = {n_trt}）在 5 个连续结局指标（IL-6、TNF、CRP、BMI、心率）上的差异。数据完整，无缺失值。对每个结局采用双侧 Welch 独立样本 *t* 检验，以 Cohen's *d*（合并标准差标准化，正值表示 Treatment 更高）及 95% 置信区间报告效应量；任务列出的 5 个结局构成完整检验族，同时报告 Holm 逐步法（控制 FWER）与 Benjamini–Hochberg 法（控制 FDR）校正结果。

**主要结论**：在 5 个结局中，只有 **TNF** 经多重比较校正后仍有统计学显著差异：Treatment 组平均比 Control 组高 **{results['tnf']['diff']:.2f}**（95% CI [{results['tnf']['diff_lo']:.2f}, {results['tnf']['diff_hi']:.2f}]），Welch *t*({results['tnf']['df']:.2f}) = {results['tnf']['t']:.2f}，*p* < .001，Cohen's *d* = **{results['tnf']['d']:.2f}**（95% CI [{results['tnf']['d_lo']:.2f}, {results['tnf']['d_hi']:.2f}]），Holm 校正 *p* < .001，BH *q* < .001，属于大效应。**CRP** 仅达到未校正的名义显著（均值差 {results['crp']['diff']:.2f}，95% CI [{results['crp']['diff_lo']:.2f}, {results['crp']['diff_hi']:.2f}]，*p* {p_eq(results['crp']['p'])}，*d* = {results['crp']['d']:.2f}），但经多重比较校正后不显著（Holm *p* {p_eq(results['crp']['p_holm'])}，BH *q* {p_eq(results['crp']['q_bh'])}）。**IL-6、BMI 与心率**均未见显著组间差异（Holm *p* 分别为 {p_cell(results['il6']['p_holm'])}、{p_cell(results['bmi']['p_holm'])}、{p_cell(results['heart_rate']['p_holm'])}）。全局 Hotelling *T*² 检验显著（*F*({hot['df1']}, {hot['df2']}) = {hot['F']:.2f}，*p* < .001；置换 *p* {p_eq(hot['p_perm'])}），主要由 TNF 的差异驱动。结果支持“Treatment 升高 TNF”这一结论，但不支持其余 4 个指标存在组间差异。

## 1. 数据与设计

- **设计**：两组独立样本（Control vs Treatment），连续型结局；分析单位为个体（每行 1 名受试者），组间相互独立。
- **样本量**：共 {n_total} 行，Control {n_ctrl} 例、Treatment {n_trt} 例，均衡设计。缺失单元格 {n_missing} 个，完全重复行 {n_duplicates} 行，非有限数值 {nonfinite} 个。
- **变量**：`group` 为分组变量；5 个结局为 `il6`、`tnf`、`crp`、`bmi`、`heart_rate`。数据文件未提供测量单位或临床阈值，因此本报告在原始尺度报告均值差，并以标准化效应量 Cohen's *d* 辅助跨指标比较。
- **估计目标（estimand）**：各结局的组间均值差（Treatment − Control），以及以合并标准差标准化的效应量 *d*；双侧检验，α = .05。
- **多重比较族**：5 个结局（任务中明确列出的全部指标）构成一个检验族；全部报告，不根据结果选择性报告。

## 2. 统计方法

### 2.1 主要分析

1. **组间检验**：对每个结局进行双侧 **Welch 独立样本 *t* 检验**（`scipy.stats.ttest_ind(..., equal_var=False)`）。Welch 检验不要求两组方差相等，因此作为主要推断方法（不采用需要方差齐性假设的合并方差 *t* 检验）。
2. **均值差及 95% CI**：报告 Treatment − Control 的原始均值差，95% CI 基于 Welch–Satterthwaite 自由度与 *t* 分布临界值。
3. **效应量**：Cohen's *d* = (M_Treatment − M_Control) / s_pooled，其中 s_pooled 为合并标准差；正值表示 Treatment 组更高。*d* 的 95% CI 由非中心 *t* 分布（df = {results['il6']['n_trt'] + results['il6']['n_ctrl'] - 2}）反解得到；同时报告小样本校正的 Hedges' *g*。另以 {N_BOOT:,} 次 bootstrap（固定种子）计算 *d* 的百分位 95% CI 作为稳健性检查。
4. **多重比较校正**：对 5 个结局的 Welch 检验 *p* 值同时应用：
   - **Holm 逐步法**（控制 family-wise error rate，作为主要结论依据）；
   - **Benjamini–Hochberg 法**（控制 false discovery rate，作为补充/敏感性结果）。
   未校正 *p* 值一并报告，但不作为主要结论依据。

### 2.2 前提假设检查

- **正态性**：对每个结局按组分别进行 Shapiro–Wilk 检验（n = 28/组），报告 *W* 与 *p*；并结合偏度、箱线图与 Q–Q 图（图 1、图 4）目视检查。
- **方差齐性**：以中位数为中心的 Levene 检验（Brown–Forsythe）及方差比（Treatment / Control）作为诊断；Welch 检验本身不依赖方差齐性。
- **离群值**：按 1.5 × IQR 规则筛查并列表报告；主要分析保留全部观测（不擅自剔除），并对被标记的 BMI 离群值做剔除敏感性分析。
- **独立性**：由设计假设（两组独立个体）保证，无法仅凭数据检验。
- Shapiro–Wilk 或 Levene 检验不显著并不证明假设成立；因此除参数检验外，补充了不依赖正态性的秩检验与置换检验（见 2.3 节）。

### 2.3 敏感性与补充分析

- **Mann–Whitney U 检验**（双侧，含结校正）：作为秩/分布差异的非参数敏感性分析；报告 rank-biserial 相关 *r* 与 common language effect size（CLES，即 P(Treatment > Control) + 0.5 × P(结)）。同时对 5 个 MWU *p* 值做 Holm 校正。
- **置换检验**：对 Welch *t* 统计量进行 {N_PERM:,} 次组标签置换检验（固定种子 {SEED}），不依赖正态性。
- **离群值敏感性**：剔除 BMI 的 IQR 离群值后重做 Welch 检验。
- **全局多变量检验**：对 5 个结局的均值向量做 Hotelling *T*² 检验（*F* 近似），并以 {N_PERM:,} 次置换获得 *p* 值；作为支持性分析，需注意其对多元正态与协方差矩阵齐性的假设。
- **结局间相关性**：计算 5 个结局的 Spearman 相关矩阵，评估分别分析是否合理及多重比较的必要性。
- **检测能力敏感性分析**：在 n = 28/组、双侧 α = .05（以及多重校正下的严格阈值 α = .01）下，计算 80% 功效对应的最小可检测标准化效应量 *d*。

### 2.4 软件与可复现性

- Python 3.13.11；numpy 2.4.2；scipy 1.17.1；pandas 2.3.3；matplotlib 3.10.8。由于环境中未安装 pingouin/statsmodels，所有统计量与图表均基于上述包实现。
- 随机种子：{SEED}（置换检验、bootstrap、抖动点）；置换次数 {N_PERM:,}，bootstrap 次数 {N_BOOT:,}。
- 方法学参考：K-Dense Scientific Agent Skills（`statistical-analysis` v2.0；`scientific-visualization` v1.4）。引用：Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. arXiv:2609.00065. https://doi.org/10.48550/arXiv.2609.00065

## 3. 结果

### 3.1 描述统计

**表 1. 各结局按组的描述统计（n = 28/组）**

| 指标 | 组别 | n | 均值 | 标准差 | 中位数 | Q1 | Q3 | 最小值 | 最大值 | 偏度 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{table1}

注：偏度为样本偏度（bias-corrected）；Q1/Q3 为第 25/75 百分位数。原始数据无缺失值，未报告单位（数据文件未提供）。

### 3.2 假设检查

**表 2. 正态性、方差齐性与离群值检查**

| 指标 | Shapiro–Wilk *W* (*p*) Control | Shapiro–Wilk *W* (*p*) Treatment | Levene *F* (*p*) | 方差比 T/C | IQR 离群值（1.5×IQR） |
|---|---|---:|---:|---:|---:|---|
{table2}

注：Levene 检验以中位数为中心。所有 Shapiro–Wilk *p* ≥ .051；BMI（Control *p* = .051）与心率（Control *p* = .056）接近临界值，结合 Q–Q 图（图 4）未见严重偏离。TNF 的 Levene 检验显著（*p* = .018），方差比 2.46（Treatment 方差更大），支持采用 Welch 检验。BMI Control 组有 3 个高值被 IQR 规则标记（25.91、26.25、26.45），主要分析保留这些观测，敏感性分析见 3.4 节。

### 3.3 主要分析结果

**表 3. 各结局的 Welch *t* 检验、多重比较校正与效应量（Treatment − Control）**

| 指标 | 均值差 [95% CI] | *t* (df) | *p* | Holm *p* | BH *q* | Cohen's *d* [95% CI] | Hedges' *g* |
|---|---|---:|---:|---:|---:|---:|---:|
{table3}

注：均值差为原始尺度（Treatment − Control），95% CI 基于 Welch–Satterthwaite 自由度；*d* 的 95% CI 基于非中心 *t* 分布（df = 54）；Hedges' *g* 为小样本校正效应量。*p* 为双侧；Holm 与 BH 校正针对 5 个结局的检验族。全表见 `tables/primary_results.csv`。

{outcome_text}

**全局多变量检验**：Hotelling *T*² = {hot['T2']:.2f}，*F*({hot['df1']}, {hot['df2']}) = {hot['F']:.2f}，*p* {p_eq(hot['p_F'])}（{N_PERM:,} 次置换检验 *p* {p_eq(hot['p_perm'])}）。该检验表明 5 个结局的联合均值向量存在组间差异，但主要由 TNF 驱动（见讨论）。

**表 4. 结局间 Spearman 相关矩阵（全部 56 例）**

{corr_header}
{corr_sep}
{table5}

注：所有 |ρ| ≤ .23，相关性弱；详见 `tables/correlations_spearman.csv`。

### 3.4 敏感性与补充分析

**表 5. 非参数与置换检验敏感性分析**

| 指标 | MWU *U* (Treatment) | MWU *p* | MWU Holm *p* | Rank-biserial *r* | CLES | 置换检验 *p*（Welch *t*） |
|---|---:|---:|---:|---:|---:|---:|
{table4}

注：MWU = Mann–Whitney U（双侧）；*U* 为 Treatment 组的 U 统计量；CLES = P(Treatment > Control) + 0.5 × P(结)，正值/大于 0.5 表示 Treatment 倾向于更高；rank-biserial *r* = 2 × CLES − 1。置换检验为 {N_PERM:,} 次组标签置换（种子 {SEED}）。

- **与主要分析的一致性**：TNF 在 Mann–Whitney（*U* = {results['tnf']['U']:.1f}，*p* < .001，*r* = {results['tnf']['r_rb']:.2f}，CLES = {results['tnf']['cles']:.2f}）与置换检验（*p* < .001）中均保持显著；CRP 的 MWU *p* {p_eq(results['crp']['p_mwu'])}、置换 *p* {p_eq(results['crp']['p_perm'])}（均为未校正 *p* 值，且两者不完全一致），校正后不显著；IL-6、BMI、心率在所有敏感性分析中均不显著。结论与 Welch 检验一致：仅 TNF 稳健。
- **Bootstrap 效应量 CI**：{boot_sentence}
- **BMI 离群值敏感性**：剔除 Control 组 3 个 IQR 离群值（{bmi_excl_str}）后，Control n = {bmi_sens['n_ctrl_keep']}，*M* = {bmi_sens['mean_ctrl_keep']:.2f}，*SD* = {bmi_sens['sd_ctrl_keep']:.2f}；Treatment *M* = {bmi_sens['mean_trt']:.2f}，*SD* = {bmi_sens['sd_trt']:.2f}；均值差 {bmi_sens['diff']:.2f}，*t*({bmi_sens['df']:.2f}) = {bmi_sens['t']:.2f}，*p* {p_eq(bmi_sens['p'])}。结论不变（仍无组间差异）。
- **检测能力敏感性**：在 n = 28/组、双侧 α = .05 时，80% 功效对应的最小可检测效应量约为 *d* = {d80_05:.2f}；若采用 5 次检验的保守阈值 α = .01，则约为 *d* = {d80_01:.2f}。因此本研究对小于约 {d80_05:.2f}–{d80_01:.2f} SD 的差异检测能力不足，不显著结果不能解释为“无差异”，应结合置信区间判断（如 IL-6 的 *d* 95% CI 上限 {results['il6']['d_hi']:.2f}）。

### 3.5 图表

![图 1 各结局的组间分布](figure1_distributions.png)

**图 1. 各结局在 Control 与 Treatment 组的分布。** 箱体为四分位距（IQR），箱内横线为中位数，须为 1.5 × IQR；半透明符号为全部原始观测（Control：圆点；Treatment：三角；水平抖动仅为显示），白色菱形为组均值。面板上方文字为双侧 Welch *t* 检验 *p* 值及 5 个结局的 Holm 校正 *p* 值。纵轴为原始观测值（数据未提供单位）。矢量版：`figure1_distributions.pdf`。

![图 2 标准化效应量森林图](figure2_effect_sizes.png)

**图 2. 标准化组间效应量（Cohen's *d*，Treatment − Control）及 95% CI。** 实心圆点表示 Holm 校正后显著（*p* < .05），空心圆点表示校正后不显著；误差线为 95% CI；黑色实线为 *d* = 0，灰色虚线为 |*d*| = 0.5 与 0.8 的常规参考线。正 *d* 表示 Treatment 组更高。右侧列出 *d* 的 95% CI 与 Holm 校正 *p* 值。矢量版：`figure2_effect_sizes.pdf`。

![图 3 多重比较校正前后 p 值](figure3_multiplicity.png)

**图 3. 原始 *p* 值与多重比较校正后的 *p* 值（−log10 尺度）。** 圆点为原始 Welch *p*，方形为 BH *q*（FDR），三角为 Holm *p*（FWER）；为显示清晰，三类标记在每个指标内做小幅垂直错位，横坐标位置严格对应其 *p* 值。竖向虚线为 α = .05 阈值（−log10(0.05) ≈ 1.30），灰色区域为 *p* < .05 侧。仅 TNF 在校正后仍位于阈值右侧；CRP 的原始 *p*（.044）刚越过阈值，但校正后（BH *q* = .111，Holm *p* = .178）退回阈值左侧。矢量版：`figure3_multiplicity.pdf`。

![图 4 正态 Q-Q 图](figure4_qq.png)

**图 4. 各结局按组标准化的 Q–Q 图。** 圆点为 Control，三角为 Treatment；纵轴为组内标准化值 *z*，横轴为理论正态分位数，黑线为 *y* = *x*。面板内标注各组 Shapiro–Wilk 检验 *p* 值。样本量 n = 28/组，Q–Q 图仅作正态性诊断的辅助参考。矢量版：`figure4_qq.pdf`。

## 4. 讨论与结论

### 4.1 对任务问题的直接回答

- **TNF**：存在显著组间差异，Treatment 组更高，效应量为大效应（*d* = {results['tnf']['d']:.2f}），且经 Holm 与 BH 校正后仍显著；Mann–Whitney、置换检验与 bootstrap CI 的结论一致。
- **CRP**：仅在未校正的 α = .05 下显著（*p* {p_eq(results['crp']['p'])}，*d* = {results['crp']['d']:.2f}），但经 5 个结局的多重比较校正后不显著（Holm *p* {p_eq(results['crp']['p_holm'])}，BH *q* {p_eq(results['crp']['q_bh'])}）；非参数检验 *p* {p_eq(results['crp']['p_mwu'])}。因此证据不足以认为 CRP 存在组间差异；但效应量中等、置信区间上限约 1.08，也不能排除中等正效应。
- **IL-6、BMI、心率**：未发现显著差异（Holm *p* ≥ {p_cell(min_holm_null)}），效应量分别为小到中等（*d* = {results['il6']['d']:.2f}）、小负向（*d* = {results['bmi']['d']:.2f}）和可忽略负向（*d* = {results['heart_rate']['d']:.2f}）。置信区间均包含 0，但同样不能据此宣称“两组相同”。
- **多变量全局检验**：Hotelling *T*² 显著（*p* < .001），主要由 TNF 驱动，与单变量结果一致。

### 4.2 解释与注意事项

1. **多重比较的重要性**：若不对 5 个结局校正，CRP 会被误报为显著（*p* = .044）；Holm/BH 校正后仅 TNF 稳健。若 5 个检验相互独立且均无真实效应，至少出现 1 个 *p* < .05 的概率约为 1 − 0.95⁵ = 22.6%。
2. **方差齐性**：TNF 的两组方差明显不等（Levene *p* = .018，方差比 2.46）；采用 Welch 检验是必要的。TNF 的 Cohen's *d* 以合并 SD（{results['tnf']['sd_pooled']:.2f}）为标准化单位；若分别以 Control SD（{results['tnf']['sd_ctrl']:.2f}）或 Treatment SD（{results['tnf']['sd_trt']:.2f}）为参照，Glass's Δ 分别约为 {results['tnf']['diff']/results['tnf']['sd_ctrl']:.2f} 与 {results['tnf']['diff']/results['tnf']['sd_trt']:.2f}，仍属大效应。
3. **统计显著 ≠ 实际重要**：数据未提供测量单位与临床最小重要差异（MCID），无法评价 TNF 升高 {results['tnf']['diff']:.2f} 个原始单位的临床意义；但标准化效应 *d* = {results['tnf']['d']:.2f} 属于大效应。
4. **不显著 ≠ 等效**：n = 28/组时，对 α = .05 的 80% 功效约可检测 *d* ≈ {d80_05:.2f}，对 α = .01 约可检测 *d* ≈ {d80_01:.2f}；对中小效应检测不足，非显著结局的置信区间仍包含中等效应（如 IL-6 *d* 上限 {results['il6']['d_hi']:.2f}、CRP *d* 上限 {results['crp']['d_hi']:.2f}）。
5. **局限**：数据未说明随机化/盲法，不能从组间差异推断因果；无协变量信息，无法调整混杂；无纵向/重复测量结构；结局间相关性虽弱（|ρ| ≤ .23），Hotelling *T*² 仍受多元正态与协方差齐性假设影响，故仅作支持性分析；样本量中等；未提供单位，跨指标比较依赖标准化效应量。
6. **离群值**：BMI Control 组有 3 个偏高值被 IQR 规则标记；保留在主分析，剔除后结论不变（*p* {p_eq(bmi_sens['p'])}），说明 BMI 的阴性结果并非由这些值驱动。

### 4.3 结论

在 Control 与 Treatment 两组中，**TNF 是唯一在多重比较校正后仍存在显著差异的结局指标**：Treatment 组 TNF 显著高于 Control 组，效应量为大效应（*d* = {results['tnf']['d']:.2f}，95% CI [{results['tnf']['d_lo']:.2f}, {results['tnf']['d_hi']:.2f}]）。CRP 仅有名义显著，校正后不显著；IL-6、BMI 与心率未见显著组间差异。建议将 TNF 作为主要阳性发现并在独立样本中验证；对 CRP 及其他阴性结局，需更大样本才能排除中小效应。

## 5. 产出文件

- `report.md`：本报告
- `analysis.py`：完整可复现分析代码
- `figure1_distributions.png` / `.pdf`：各结局原始数据分布与组间比较
- `figure2_effect_sizes.png` / `.pdf`：标准化效应量（Cohen's *d*）森林图
- `figure3_multiplicity.png` / `.pdf`：原始与校正 *p* 值比较
- `figure4_qq.png` / `.pdf`：按组标准化的正态 Q–Q 图
- `tables/descriptives.csv`：描述统计
- `tables/assumption_checks.csv`：正态性、方差齐性、离群值检查
- `tables/primary_results.csv`：主要检验、效应量与校正结果
- `tables/sensitivity_results.csv`：MWU、置换、bootstrap 结果
- `tables/bmi_outlier_sensitivity.csv`：BMI 离群值敏感性分析
- `tables/global_hotelling.csv`：Hotelling *T*² 全局检验
- `tables/correlations_spearman.csv`、`tables/correlations_pearson.csv`：结局间相关矩阵
"""

report_path = OUTDIR / "report.md"
report_path.write_text(report, encoding="utf-8")
print(f"Saved: {report_path.name}")

# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------
print("\n=== Primary results (Welch t, Treatment - Control) ===")
for o in OUTCOMES:
    r = results[o]
    print(
        f"{LABELS[o]:10s} diff={r['diff']:7.3f} [{r['diff_lo']:7.3f}, {r['diff_hi']:6.3f}] "
        f"t({r['df']:5.2f})={r['t']:6.2f} p={r['p']:.4g} Holm={r['p_holm']:.4g} "
        f"BH={r['q_bh']:.4g} d={r['d']:6.2f} [{r['d_lo']:5.2f}, {r['d_hi']:5.2f}] g={r['g']:5.2f}"
    )
print("\n=== Sensitivity ===")
for o in OUTCOMES:
    r = results[o]
    print(
        f"{LABELS[o]:10s} MWU U={r['U']:6.1f} p={r['p_mwu']:.4g} Holm={r['p_mwu_holm']:.4g} "
        f"r_rb={r['r_rb']:5.2f} CLES={r['cles']:.2f} perm p={r['p_perm']:.4g} "
        f"boot d CI=[{r['d_boot_lo']:.2f}, {r['d_boot_hi']:.2f}]"
    )
print(
    f"\nHotelling T2={hot['T2']:.3f} F({hot['df1']},{hot['df2']})={hot['F']:.3f} "
    f"p_F={hot['p_F']:.4g} p_perm={hot['p_perm']:.4g}"
)
print(
    f"BMI outlier sensitivity: excluded {bmi_sens['excluded']}, "
    f"t({bmi_sens['df']:.2f})={bmi_sens['t']:.3f}, p={bmi_sens['p']:.4f}"
)
print(f"Detectable d (80% power): alpha=.05 -> {d80_05:.3f}; alpha=.01 -> {d80_01:.3f}")
print("Done.")
