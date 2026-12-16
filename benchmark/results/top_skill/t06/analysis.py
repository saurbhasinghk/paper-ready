"""
t06 - Three-group independent-samples dose effect on yield
===========================================================
Analysis follows the K-Dense "statistical-analysis" workflow:
  1. descriptive inspection and raw-data plot
  2. assumption checks (normality, variance homogeneity, outliers)
  3. omnibus one-way ANOVA + Welch ANOVA sensitivity analysis
  4. Tukey HSD all-pairs post-hoc (planned family) + Games-Howell sensitivity
  5. effect sizes with confidence intervals (eta^2, omega^2, Hedges' g)
  6. a-priori-style sensitivity analysis (detectable effect at 80% power)
Only numpy / scipy / pandas / matplotlib are used (no pingouin/statsmodels).

Run:  D:/Miniconda/python.exe analysis.py
Outputs: report numbers printed to stdout; figure1.png/.pdf, figure2.png/.pdf
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from scipy import optimize, stats
from scipy.stats import ncf, nct, studentized_range

# --------------------------------------------------------------------------
# Paths and constants
# --------------------------------------------------------------------------
OUTDIR = Path(__file__).resolve().parent
TASK_DIR = OUTDIR.parents[2] / "tasks" / "t06_three_group_anova"
DATA_PATH = TASK_DIR / "data.csv"

GROUPS = ["Low", "Medium", "High"]          # ordered by dose level
LEVEL = {"Low": 0, "Medium": 1, "High": 2}  # numeric code for trend test
ALPHA = 0.05
N_BOOT = 10000
SEED = 20261216

# Okabe-Ito colour-blind-safe palette (distinct hues)
COLORS = {"Low": "#0072B2", "Medium": "#E69F00", "High": "#009E73"}
MARKERS = {"Low": "o", "Medium": "s", "High": "^"}

rng = np.random.default_rng(SEED)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
})


# --------------------------------------------------------------------------
# Helper functions
# --------------------------------------------------------------------------
def mean_ci(x: np.ndarray, confidence: float = 0.95) -> tuple[float, float, float]:
    """Student-t confidence interval for a mean. Returns (mean, lo, hi)."""
    n = len(x)
    m = float(np.mean(x))
    se = float(np.std(x, ddof=1) / np.sqrt(n))
    tcrit = float(stats.t.ppf(0.5 + confidence / 2, n - 1))
    return m, m - tcrit * se, m + tcrit * se


def one_way_anova_components(groups: dict[str, np.ndarray]) -> dict:
    """Classical one-way ANOVA sums of squares and effect sizes."""
    k = len(groups)
    ns = np.array([len(g) for g in groups.values()], dtype=float)
    means = np.array([np.mean(g) for g in groups.values()])
    vars_ = np.array([np.var(g, ddof=1) for g in groups.values()])
    N = ns.sum()
    grand = float(np.sum(ns * means) / N)

    ss_between = float(np.sum(ns * (means - grand) ** 2))
    ss_within = float(np.sum((ns - 1) * vars_))
    ss_total = ss_between + ss_within
    df1, df2 = k - 1, N - k
    ms_between = ss_between / df1
    ms_within = ss_within / df2
    F = ms_between / ms_within
    p = float(stats.f.sf(F, df1, df2))

    eta2 = ss_between / ss_total
    omega2 = (ss_between - df1 * ms_within) / (ss_total + ms_within)
    cohen_f = np.sqrt(eta2 / (1.0 - eta2))

    return {
        "k": k, "N": int(N), "df1": df1, "df2": df2,
        "ss_between": ss_between, "ss_within": ss_within, "ss_total": ss_total,
        "ms_between": ms_between, "ms_within": ms_within,
        "F": float(F), "p": p,
        "eta2": float(eta2), "omega2": float(omega2), "cohen_f": float(cohen_f),
    }


def welch_anova(groups: dict[str, np.ndarray]) -> dict:
    """Welch's ANOVA for unequal variances (independent groups)."""
    k = len(groups)
    ns = np.array([len(g) for g in groups.values()], dtype=float)
    means = np.array([np.mean(g) for g in groups.values()])
    vars_ = np.array([np.var(g, ddof=1) for g in groups.values()])
    w = ns / vars_
    W = w.sum()
    xbar_w = float(np.sum(w * means) / W)
    term1 = float(np.sum(w * (means - xbar_w) ** 2) / (k - 1))
    lam = float(np.sum((1.0 - w / W) ** 2 / (ns - 1)))
    term2 = 1.0 + (2.0 * (k - 2) / (k ** 2 - 1.0)) * lam
    F = term1 / term2
    df1 = k - 1
    df2 = (k ** 2 - 1.0) / (3.0 * lam)
    p = float(stats.f.sf(F, df1, df2))
    return {"F": float(F), "df1": float(df1), "df2": float(df2), "p": p}


def tukey_hsd(groups: dict[str, np.ndarray], anova: dict, alpha: float = 0.05) -> list[dict]:
    """Tukey's HSD all-pairs comparisons using the studentized range distribution."""
    k = anova["k"]
    df = anova["df2"]
    mse = anova["ms_within"]
    qcrit = float(studentized_range.ppf(1 - alpha, k, df))
    rows = []
    for g1, g2 in combinations(groups.keys(), 2):
        x1, x2 = groups[g1], groups[g2]
        n1, n2 = len(x1), len(x2)
        diff = float(np.mean(x1) - np.mean(x2))
        se = float(np.sqrt(mse / 2.0 * (1.0 / n1 + 1.0 / n2)))
        q = abs(diff) / se
        p = float(studentized_range.sf(q, k, df))
        lo, hi = diff - qcrit * se, diff + qcrit * se
        rows.append({
            "contrast": f"{g1} - {g2}", "g1": g1, "g2": g2,
            "diff": diff, "se": se, "q": float(q), "p": p,
            "ci_lo": float(lo), "ci_hi": float(hi), "q_crit": qcrit,
        })
    return rows


def games_howell(groups: dict[str, np.ndarray], alpha: float = 0.05) -> list[dict]:
    """Games-Howell all-pairs comparisons (unequal-variance robust)."""
    k = len(groups)
    rows = []
    for g1, g2 in combinations(groups.keys(), 2):
        x1, x2 = groups[g1], groups[g2]
        n1, n2 = len(x1), len(x2)
        m1, m2 = float(np.mean(x1)), float(np.mean(x2))
        v1, v2 = float(np.var(x1, ddof=1)), float(np.var(x2, ddof=1))
        se2 = v1 / n1 + v2 / n2
        se = float(np.sqrt(se2))
        diff = m1 - m2
        t = diff / se
        df = se2 ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
        q = abs(t) * np.sqrt(2.0)
        p = float(studentized_range.sf(q, k, df))
        qcrit = float(studentized_range.ppf(1 - alpha, k, df))
        half = qcrit / np.sqrt(2.0) * se
        rows.append({
            "contrast": f"{g1} - {g2}", "g1": g1, "g2": g2,
            "diff": diff, "se": se, "t": float(t), "df": float(df),
            "q": float(q), "p": p,
            "ci_lo": float(diff - half), "ci_hi": float(diff + half),
        })
    return rows


def hedges_g_ci(x1: np.ndarray, x2: np.ndarray, confidence: float = 0.95) -> dict:
    """Hedges' g (small-sample corrected Cohen's d) with noncentral-t CI.

    Positive g means group 1 > group 2.
    """
    n1, n2 = len(x1), len(x2)
    m1, m2 = float(np.mean(x1)), float(np.mean(x2))
    s1, s2 = float(np.var(x1, ddof=1)), float(np.var(x2, ddof=1))
    sp = np.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
    d = (m1 - m2) / sp
    J = 1.0 - 3.0 / (4.0 * (n1 + n2) - 9.0)
    g = d * J

    df = n1 + n2 - 2
    c = np.sqrt(1.0 / n1 + 1.0 / n2)
    t_obs = d / c

    # Invert the noncentral t distribution for the signed 95% CI of the
    # noncentrality parameter delta (which may be negative):
    #   cdf(t_obs; df, delta) = 1 - alpha/2  -> lower endpoint
    #   cdf(t_obs; df, delta) = alpha/2      -> upper endpoint
    target_lo = 1.0 - (1.0 - confidence) / 2.0   # 0.975
    target_hi = (1.0 - confidence) / 2.0         # 0.025
    # A bracket of +/-8 around t_obs safely contains the 95% interval for the
    # residual df used here and avoids scipy nct.cdf overflow at large ncp.
    bracket = (t_obs - 8.0, t_obs + 8.0)
    delta_lo = optimize.brentq(
        lambda x: nct.cdf(t_obs, df, x) - target_lo, *bracket, xtol=1e-10)
    delta_hi = optimize.brentq(
        lambda x: nct.cdf(t_obs, df, x) - target_hi, *bracket, xtol=1e-10)
    d_lo = delta_lo * c
    d_hi = delta_hi * c

    return {
        "d": float(d), "g": float(g),
        "g_lo": float(d_lo * J), "g_hi": float(d_hi * J),
        "J": float(J), "sp": float(sp),
    }


def bootstrap_eta2_ci(groups: dict[str, np.ndarray], n_boot: int = N_BOOT,
                      alpha: float = 0.05, seed: int = SEED) -> tuple[float, float]:
    """Percentile bootstrap CI for eta^2 (resampling within groups)."""
    local_rng = np.random.default_rng(seed)
    keys = list(groups.keys())
    arrs = [np.asarray(groups[k], dtype=float) for k in keys]
    boot = np.empty(n_boot)
    for b in range(n_boot):
        ss_between = 0.0
        ss_total = 0.0
        all_vals = []
        ns = []
        means = []
        for a in arrs:
            sample = local_rng.choice(a, size=len(a), replace=True)
            all_vals.append(sample)
            ns.append(len(sample))
            means.append(sample.mean())
        ns = np.array(ns, dtype=float)
        means = np.array(means)
        grand = np.sum(ns * means) / ns.sum()
        ss_between = np.sum(ns * (means - grand) ** 2)
        ss_total = sum(np.sum((s - grand) ** 2) for s in all_vals)
        boot[b] = ss_between / ss_total
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def sensitivity_anova(N: int, k: int, alpha: float = 0.05, power: float = 0.80) -> dict:
    """Detectable Cohen's f / eta^2 for a balanced one-way ANOVA at given power."""
    df1, df2 = k - 1, N - k
    fcrit = float(stats.f.ppf(1 - alpha, df1, df2))

    def achieved_power(f):
        return float(ncf.sf(fcrit, df1, df2, f ** 2 * N)) - power

    f_detect = optimize.brentq(achieved_power, 1e-4, 3.0)
    eta2 = f_detect ** 2 / (1.0 + f_detect ** 2)
    return {"N": N, "k": k, "alpha": alpha, "power": power,
            "f_detectable": float(f_detect), "eta2_detectable": float(eta2),
            "F_crit": fcrit}


def formatted_p(p: float) -> str:
    """APA-style p-value text: exact to 3 decimals, or '< .001'."""
    if p < 0.001:
        return "p < .001"
    return f"p = {p:.3f}"


# --------------------------------------------------------------------------
# 1. Load data and validate
# --------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
assert list(df.columns) == ["dose", "yield"], "unexpected columns"
assert set(df["dose"].dropna().unique()) == set(GROUPS), "unexpected dose labels"
assert df["yield"].notna().all(), "missing values present"
assert df["dose"].notna().all(), "missing group labels"
df["yield"] = pd.to_numeric(df["yield"], errors="raise")

groups = {g: df.loc[df["dose"] == g, "yield"].to_numpy(dtype=float) for g in GROUPS}
n_total = len(df)

# --------------------------------------------------------------------------
# 2. Descriptives and assumption checks
# --------------------------------------------------------------------------
desc = {}
for g, x in groups.items():
    m, lo, hi = mean_ci(x)
    q1, q3 = np.percentile(x, [25, 75])
    desc[g] = {
        "n": int(len(x)), "mean": float(m), "sd": float(np.std(x, ddof=1)),
        "se": float(np.std(x, ddof=1) / np.sqrt(len(x))),
        "ci_lo": lo, "ci_hi": hi,
        "median": float(np.median(x)), "q1": float(q1), "q3": float(q3),
        "min": float(np.min(x)), "max": float(np.max(x)),
    }

shapiro = {}
for g, x in groups.items():
    W, p = stats.shapiro(x)
    shapiro[g] = {"W": float(W), "p": float(p)}

# Normality of ANOVA residuals (pooled within-group residuals)
residuals = np.concatenate([x - np.mean(x) for x in groups.values()])
W_res, p_res = stats.shapiro(residuals)

# Homogeneity of variance: Levene (median = robust default) and mean/Bartlett
levene_med = stats.levene(*groups.values(), center="median")
levene_mean = stats.levene(*groups.values(), center="mean")
bartlett = stats.bartlett(*groups.values())

# Outlier screens (per-group IQR rule and standardized residual |z| > 3)
outliers_iqr = {}
std_resid = residuals / np.sqrt(np.mean(residuals ** 2))
for g, x in groups.items():
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    out = x[(x < lo) | (x > hi)]
    outliers_iqr[g] = {"lower": float(lo), "upper": float(hi),
                       "values": [float(v) for v in out]}
n_z_out = int(np.sum(np.abs(std_resid) > 3.0))
variance_ratio = max(desc[g]["sd"] for g in GROUPS) ** 2 / min(desc[g]["sd"] for g in GROUPS) ** 2

# --------------------------------------------------------------------------
# 3. Omnibus tests
# --------------------------------------------------------------------------
anova = one_way_anova_components(groups)
welch = welch_anova(groups)
kw = stats.kruskal(*groups.values())
eta2_ci = bootstrap_eta2_ci(groups)

# --------------------------------------------------------------------------
# 4. Post-hoc all-pairs comparisons
# --------------------------------------------------------------------------
tukey = tukey_hsd(groups, anova)
gh = games_howell(groups)

for row in tukey + gh:
    x1, x2 = groups[row["g1"]], groups[row["g2"]]
    g = hedges_g_ci(x1, x2)
    row.update({"hedges_g": g["g"], "g_lo": g["g_lo"], "g_hi": g["g_hi"],
                "cohen_d": g["d"]})

# --------------------------------------------------------------------------
# 5. Exploratory linear trend across ordered doses (1 df contrast)
# --------------------------------------------------------------------------
contrast_weights = {"Low": -1.0, "Medium": 0.0, "High": 1.0}
ns_arr = np.array([len(groups[g]) for g in GROUPS], dtype=float)
means_arr = np.array([desc[g]["mean"] for g in GROUPS])
c_arr = np.array([contrast_weights[g] for g in GROUPS])
c_sum = float(np.sum(ns_arr * c_arr))
c_sq_weighted = float(np.sum(ns_arr * c_arr ** 2))
# Contrast over unweighted group means (standard one-way contrast):
# psi = sum c_j * mean_j, Var(psi) = MSE * sum(c_j^2 / n_j)
psi = float(np.sum(c_arr * means_arr))
se_psi = float(np.sqrt(anova["ms_within"] * np.sum(c_arr ** 2 / ns_arr)))
t_trend = psi / se_psi
p_trend = float(2.0 * stats.t.sf(abs(t_trend), anova["df2"]))
r_contrast = float(np.sqrt(t_trend ** 2 / (t_trend ** 2 + anova["df2"])))

# --------------------------------------------------------------------------
# 6. Sensitivity analysis
# --------------------------------------------------------------------------
sens = sensitivity_anova(n_total, len(GROUPS), ALPHA, 0.80)

# --------------------------------------------------------------------------
# Print a complete machine-readable summary
# --------------------------------------------------------------------------
results = {
    "data": {"file": str(DATA_PATH), "rows": n_total, "groups": GROUPS},
    "descriptives": desc,
    "assumptions": {
        "shapiro_per_group": shapiro,
        "shapiro_residuals": {"W": float(W_res), "p": float(p_res)},
        "levene_median": {"stat": float(levene_med.statistic), "p": float(levene_med.pvalue)},
        "levene_mean": {"stat": float(levene_mean.statistic), "p": float(levene_mean.pvalue)},
        "bartlett": {"stat": float(bartlett.statistic), "p": float(bartlett.pvalue)},
        "variance_ratio_max_min": float(variance_ratio),
        "outliers_iqr": outliers_iqr,
        "n_std_resid_gt3": n_z_out,
    },
    "anova": anova,
    "anova_eta2_ci95_bootstrap": list(eta2_ci),
    "welch_anova": welch,
    "kruskal_wallis": {"H": float(kw.statistic), "p": float(kw.pvalue)},
    "tukey_hsd": tukey,
    "games_howell": gh,
    "trend_test_exploratory": {"psi": psi, "se": se_psi, "t": float(t_trend),
                               "df": anova["df2"], "p": p_trend,
                               "r_contrast": r_contrast},
    "sensitivity": sens,
}
print(json.dumps(results, indent=2))
# (figures are written below; the JSON above remains the single stdout payload)

# --------------------------------------------------------------------------
# 7. Figure 1: publication-ready group comparison
# --------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(3.6, 3.35), layout="constrained")
xpos = np.arange(len(GROUPS))
bar_ylim = (25.0, 78.0)

# subtle horizontal grid behind data
ax.yaxis.grid(True, color="#D9D9D9", linewidth=0.6, zorder=0)
ax.set_axisbelow(True)

# individual observations with deterministic jitter
for i, g in enumerate(GROUPS):
    x = groups[g]
    jitter = rng_for_plot = np.random.default_rng(SEED + i).uniform(-0.09, 0.09, size=len(x))
    ax.scatter(xpos[i] + jitter, x, s=26, facecolor=COLORS[g], edgecolor="white",
               linewidth=0.5, marker=MARKERS[g], alpha=0.90, zorder=3,
               label=f"{g} (n = {len(x)})")

# mean and 95% CI of the mean
for i, g in enumerate(GROUPS):
    d = desc[g]
    ax.errorbar(xpos[i], d["mean"], yerr=[[d["mean"] - d["ci_lo"]], [d["ci_hi"] - d["mean"]]],
                fmt="D", markersize=6.5, color="black", ecolor="black",
                elinewidth=1.4, capsize=4.5, capthick=1.4, zorder=5)

# shortcut line for the mean marker in the legend
ax.errorbar([], [], yerr=[], fmt="D", color="black", markersize=6,
            label="Mean (95% CI)")

# Pairwise Tukey HSD annotations
def add_bracket(ax, x1, x2, y, text, h=1.2, lw=0.8):
    ax.plot([x1, x1, x2, x2], [y - h, y, y, y - h], color="#333333", lw=lw, zorder=4)
    ax.text((x1 + x2) / 2.0, y + 0.4, text, ha="center", va="bottom", fontsize=7.5)

max_high = desc["High"]["max"]
tukey_by_pair = {f"{r['g1']} - {r['g2']}": r for r in tukey}
y_top = 74.0
add_bracket(ax, xpos[0], xpos[2], y_top - 4.2,
            f"Low vs High: {formatted_p(tukey_by_pair['Low - High']['p'])}")
add_bracket(ax, xpos[1], xpos[2], y_top,
            f"Medium vs High: {formatted_p(tukey_by_pair['Medium - High']['p'])}")
add_bracket(ax, xpos[0], xpos[1], y_top - 8.4,
            f"Low vs Medium: {formatted_p(tukey_by_pair['Low - Medium']['p'])} (ns)")

ax.set_xticks(xpos)
ax.set_xticklabels([f"{g}\n(n = {desc[g]['n']})" for g in GROUPS])
ax.set_xlabel("Dose group")
ax.set_ylabel("Yield")
ax.set_ylim(*bar_ylim)
ax.set_xlim(-0.45, 2.45)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(loc="lower right", frameon=False, handletextpad=0.4, borderaxespad=0.3,
          labelspacing=0.35)

fig.savefig(OUTDIR / "figure1.png", dpi=600, bbox_inches=None)
fig.savefig(OUTDIR / "figure1.pdf", bbox_inches=None)
plt.close(fig)

# --------------------------------------------------------------------------
# 8. Figure 2: assumption diagnostics (QQ plots + boxplots)
# --------------------------------------------------------------------------
fig2, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), layout="constrained")

# Panel A: normal Q-Q plots per group
ax = axes[0]
for i, g in enumerate(GROUPS):
    x = np.sort(groups[g])
    probs = (np.arange(1, len(x) + 1) - 0.5) / len(x)
    theo = stats.norm.ppf(probs)
    ax.scatter(theo, x, s=22, facecolor=COLORS[g], edgecolor="white", linewidth=0.4,
               marker=MARKERS[g], alpha=0.9, label=g, zorder=3)
    # reference line through the 25th and 75th percentiles
    q25, q75 = np.percentile(x, [25, 75])
    t25, t75 = stats.norm.ppf([0.25, 0.75])
    slope = (q75 - q25) / (t75 - t25)
    intercept = q25 - slope * t25
    xx = np.linspace(theo.min() - 0.2, theo.max() + 0.2, 50)
    ax.plot(xx, intercept + slope * xx, color=COLORS[g], lw=0.7, alpha=0.65, zorder=1)
ax.set_xlabel("Theoretical quantiles (normal)")
ax.set_ylabel("Observed yield")
ax.set_title("A  Normal Q-Q plots by group", loc="left", fontweight="bold")
ax.legend(frameon=False, fontsize=7.5, handletextpad=0.3, loc="upper left")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(True, color="#E6E6E6", linewidth=0.5)
ax.set_axisbelow(True)

# Panel B: boxplots + raw points with mean (95% CI)
ax = axes[1]
bp = ax.boxplot([groups[g] for g in GROUPS], positions=xpos, widths=0.36,
                patch_artist=True, showfliers=False, medianprops={"color": "black", "lw": 1.1},
                whiskerprops={"color": "#555555", "lw": 0.9},
                capprops={"color": "#555555", "lw": 0.9},
                boxprops={"edgecolor": "#444444", "lw": 0.8})
for patch, g in zip(bp["boxes"], GROUPS):
    patch.set_facecolor(COLORS[g])
    patch.set_alpha(0.20)
for i, g in enumerate(GROUPS):
    jitter = np.random.default_rng(SEED + 100 + i).uniform(-0.07, 0.07, size=len(groups[g]))
    ax.scatter(xpos[i] + jitter, groups[g], s=16, facecolor=COLORS[g], edgecolor="white",
               linewidth=0.4, marker=MARKERS[g], alpha=0.9, zorder=3)
    d = desc[g]
    ax.errorbar(xpos[i], d["mean"], yerr=[[d["mean"] - d["ci_lo"]], [d["ci_hi"] - d["mean"]]],
                fmt="D", markersize=4.5, color="black", ecolor="black",
                elinewidth=1.0, capsize=3, capthick=1.0, zorder=5)
ax.set_xticks(xpos)
ax.set_xticklabels(GROUPS)
ax.set_xlabel("Dose group")
ax.set_ylabel("Yield")
ax.set_title("B  Group distributions", loc="left", fontweight="bold")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(True, color="#E6E6E6", linewidth=0.5, axis="y")
ax.set_axisbelow(True)

fig2.savefig(OUTDIR / "figure2.png", dpi=600, bbox_inches=None)
fig2.savefig(OUTDIR / "figure2.pdf", bbox_inches=None)
plt.close(fig2)
