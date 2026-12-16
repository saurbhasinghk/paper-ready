# -*- coding: utf-8 -*-
"""
Task t03: Two-group comparison of cortisol under right-skewed distributions
and outliers (Control vs. Stress).

Primary test   : two-sided Mann-Whitney U (Wilcoxon rank-sum) with
                 rank-biserial / Cliff's delta effect size.
Sensitivity    : Welch t, Yuen 20% trimmed-mean test, Welch t on log scale,
                 percentile bootstrap CIs, permutation tests,
                 Brown-Forsythe / Fligner variance tests.
Outputs        : figure1.png (main paper figure), figure2.png (diagnostics).
Run            : D:/Miniconda/python.exe analysis.py
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# --------------------------------------------------------------------------
# Paths and constants
# --------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496"
    r"\paper-ready\benchmark\tasks\t03_two_group_skewed_outliers\data.csv"
)
OUT = HERE
SEED = 20261216
B = 10000          # bootstrap / permutation resamples
ALPHA = 0.05

COL = {"Control": "#0072B2", "Stress": "#D55E00"}   # Okabe-Ito, colour-blind safe

# --------------------------------------------------------------------------
# Load data
# --------------------------------------------------------------------------
df = pd.read_csv(DATA)
assert list(df.columns) == ["group", "cortisol"], df.columns
assert df["cortisol"].notna().all() and df["group"].notna().all()
assert set(df["group"]) == {"Control", "Stress"}

control = df.loc[df["group"] == "Control", "cortisol"].to_numpy(float)
stress = df.loc[df["group"] == "Stress", "cortisol"].to_numpy(float)
a, b = control, stress
n1, n2 = len(a), len(b)
groups = [("Control", a), ("Stress", b)]

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def trim_mean(x, prop):
    g = int(np.floor(prop * len(x)))
    xs = np.sort(x)
    return xs[g:len(xs) - g].mean() if g > 0 else xs.mean()


def yuen_test(x, y, trim=0.20):
    """Yuen's two-sample trimmed-mean test (Welch-type df)."""
    xs, ys = np.sort(x), np.sort(y)
    gx, gy = int(np.floor(trim * len(x))), int(np.floor(trim * len(y)))
    hx, hy = len(x) - 2 * gx, len(y) - 2 * gy
    mx, my = xs[gx:len(xs) - gx].mean(), ys[gy:len(ys) - gy].mean()

    def win_var(z):
        zs = np.sort(z)
        g = int(np.floor(trim * len(z)))
        w = np.r_[np.repeat(zs[g], g), zs[g:len(zs) - g], np.repeat(zs[len(zs) - g - 1], g)]
        return np.var(w, ddof=1)

    vx, vy = win_var(x) / hx, win_var(y) / hy
    se = np.sqrt(vx + vy)
    t_stat = (my - mx) / se
    df_ = (vx + vy) ** 2 / (vx ** 2 / (hx - 1) + vy ** 2 / (hy - 1))
    p = 2 * stats.t.sf(abs(t_stat), df_)
    return dict(diff=my - mx, t=t_stat, df=df_, p=p, se=se,
                mean_x=mx, mean_y=my, trim=trim)


def welch_ci(x, y):
    """Welch t-test with y - x difference and 95% CI."""
    res = stats.ttest_ind(y, x, equal_var=False)
    diff = y.mean() - x.mean()
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = np.sqrt(vx + vy)
    df_ = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    tc = stats.t.ppf(1 - ALPHA / 2, df_)
    return dict(diff=diff, se=se, df=df_, t=res.statistic, p=res.pvalue,
                lo=diff - tc * se, hi=diff + tc * se)


def cliffs_delta(x, y):
    """P(y > x) - P(y < x)."""
    d = y[:, None] - x[None, :]
    return np.mean(d > 0) - np.mean(d < 0), np.mean(d > 0) + 0.5 * np.mean(d == 0)


def hodges_lehmann(x, y):
    """Median of all pairwise differences y - x."""
    return float(np.median((y[:, None] - x[None, :]).ravel()))


# --------------------------------------------------------------------------
# Descriptive statistics and distribution diagnostics
# --------------------------------------------------------------------------
print("=" * 78)
print("DESCRIPTIVES")
print("=" * 78)
desc = []
for name, x in groups:
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    iqr = q3 - q1
    lo_f, hi_f = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    out = np.sort(x[(x < lo_f) | (x > hi_f)])
    sw = stats.shapiro(x)
    cad = stats.shapiro(np.log(x))
    row = dict(
        group=name, n=len(x), mean=x.mean(), sd=x.std(ddof=1), se=stats.sem(x),
        min=x.min(), q1=q1, median=med, q3=q3, max=x.max(), iqr=iqr,
        mad=np.median(np.abs(x - med)), skew=stats.skew(x, bias=False),
        kurtosis=stats.kurtosis(x, bias=False),
        shapiro_W=sw.statistic, shapiro_p=sw.pvalue,
        shapiro_log_W=cad.statistic, shapiro_log_p=cad.pvalue,
        outliers=", ".join(f"{v:g}" for v in out) if len(out) else "none",
        n_outliers=len(out),
        n_gt10=int(np.sum(x > 10)), n_gt20=int(np.sum(x > 20)),
    )
    desc.append(row)
    print(f"{name}: n={row['n']}, mean={row['mean']:.3f}, SD={row['sd']:.3f}, "
          f"SE={row['se']:.3f}, median={row['median']:.3f}, "
          f"Q1={row['q1']:.3f}, Q3={row['q3']:.3f}, IQR={row['iqr']:.3f}, "
          f"range=[{row['min']:.2f}, {row['max']:.2f}], MAD={row['mad']:.3f}")
    print(f"   skew={row['skew']:.3f}, excess kurtosis={row['kurtosis']:.3f}, "
          f"Shapiro-Wilk W={row['shapiro_W']:.3f}, p={row['shapiro_p']:.3g}; "
          f"log-scale Shapiro p={row['shapiro_log_p']:.3f}")
    print(f"   Tukey 1.5*IQR outliers ({row['n_outliers']}): {row['outliers']}; "
          f"count >10: {row['n_gt10']}, >20: {row['n_gt20']}")
desc_df = pd.DataFrame(desc)

print("\nVariance / distribution-shape tests")
var_ratio = b.var(ddof=1) / a.var(ddof=1)
bf = stats.levene(a, b, center="median")
flig = stats.fligner(a, b)
ks = stats.ks_2samp(a, b)
print(f"SD ratio (Stress/Control) = {np.sqrt(var_ratio):.3f}, variance ratio = {var_ratio:.3f}")
print(f"Brown-Forsythe (median-centered Levene): F={bf.statistic:.3f}, p={bf.pvalue:.4f}")
print(f"Fligner-Killeen: chi2={flig.statistic:.3f}, p={flig.pvalue:.4f}")
print(f"Kolmogorov-Smirnov: D={ks.statistic:.3f}, p={ks.pvalue:.4f}")

# --------------------------------------------------------------------------
# Primary test: Mann-Whitney U (two-sided), stress vs control
# --------------------------------------------------------------------------
print("\n" + "=" * 78)
print("PRIMARY TEST: MANN-WHITNEY U (two-sided)")
print("=" * 78)
# U for Stress vs Control: P(stress > control) counting pairs
u_stress = stats.mannwhitneyu(b, a, alternative="two-sided")
u_control = n1 * n2 - u_stress.statistic
u_max = n1 * n2
rank_biserial = 2 * u_stress.statistic / u_max - 1
cliff, p_gt = cliffs_delta(a, b)
hl = hodges_lehmann(a, b)
mw_z = (u_stress.statistic - u_max / 2) / np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
print(f"U (Stress vs Control) = {u_stress.statistic:.1f}; "
      f"U (Control vs Stress) = {u_control:.1f}")
print(f"p (two-sided, asymptotic with continuity? scipy default) = {u_stress.pvalue:.4f}")
print(f"z approx = {mw_z:.3f}")
print(f"rank-biserial r = Cliff's delta = {cliff:.4f} (P(Stress>Control) = {p_gt:.4f})")
print(f"Hodges-Lehmann median difference (Stress - Control) = {hl:.3f}")
print(f"Median difference = {np.median(b) - np.median(a):.3f}")

# --------------------------------------------------------------------------
# Bootstrap CIs
# --------------------------------------------------------------------------
print("\n" + "=" * 78)
print(f"BOOTSTRAP (percentile, B={B}, seed={SEED})")
print("=" * 78)
rng = np.random.default_rng(SEED)
idx_a = rng.integers(0, n1, size=(B, n1))
idx_b = rng.integers(0, n2, size=(B, n2))
ba, bb = a[idx_a], b[idx_b]

boot = {}
boot["mean_diff"] = bb.mean(axis=1) - ba.mean(axis=1)
boot["median_diff"] = np.median(bb, axis=1) - np.median(ba, axis=1)
trim = 0.20
ga, gb = int(np.floor(trim * n1)), int(np.floor(trim * n2))
boot["trim20_diff"] = (np.sort(bb, axis=1)[:, gb:n2 - gb].mean(axis=1)
                       - np.sort(ba, axis=1)[:, ga:n1 - ga].mean(axis=1))

# pairwise-based statistics in chunks
hl_boot = np.empty(B)
cliff_boot = np.empty(B)
chunk = 250
for start in range(0, B, chunk):
    end = min(start + chunk, B)
    diff = bb[start:end, :, None] - ba[start:end, None, :]  # (chunk, n2, n1)
    flat = diff.reshape(end - start, -1)
    hl_boot[start:end] = np.median(flat, axis=1)
    cliff_boot[start:end] = (np.mean(flat > 0, axis=1)
                             - np.mean(flat < 0, axis=1))
boot["hl"] = hl_boot
boot["cliff"] = cliff_boot

boot_ci = {}
for key, vals in boot.items():
    lo, hi = np.percentile(vals, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    boot_ci[key] = (lo, hi)
    print(f"{key:12s}: point={ {'mean_diff': b.mean()-a.mean(), 'median_diff': np.median(b)-np.median(a), 'trim20_diff': trim_mean(b, trim)-trim_mean(a, trim), 'hl': hl, 'cliff': cliff}[key]: .4f}  "
          f"95% CI [{lo:.4f}, {hi:.4f}]")

# --------------------------------------------------------------------------
# Sensitivity analyses
# --------------------------------------------------------------------------
print("\n" + "=" * 78)
print("SENSITIVITY ANALYSES")
print("=" * 78)
welch = welch_ci(a, b)
print(f"Welch t (raw): diff={welch['diff']:.3f}, SE={welch['se']:.3f}, "
      f"t={welch['t']:.3f}, df={welch['df']:.2f}, p={welch['p']:.4f}, "
      f"95% CI [{welch['lo']:.3f}, {welch['hi']:.3f}]")

yuen10 = yuen_test(a, b, 0.10)
yuen20 = yuen_test(a, b, 0.20)
print(f"Yuen 10% trimmed: mean Control={yuen10['mean_x']:.3f}, Stress={yuen10['mean_y']:.3f}, "
      f"diff={yuen10['diff']:.3f}, t={yuen10['t']:.3f}, df={yuen10['df']:.2f}, p={yuen10['p']:.4f}")
print(f"Yuen 20% trimmed: mean Control={yuen20['mean_x']:.3f}, Stress={yuen20['mean_y']:.3f}, "
      f"diff={yuen20['diff']:.3f}, t={yuen20['t']:.3f}, df={yuen20['df']:.2f}, p={yuen20['p']:.4f}")

log_welch = welch_ci(np.log(a), np.log(b))
ratio = np.exp(log_welch["diff"])
print(f"Welch t (log scale): log diff={log_welch['diff']:.3f}, t={log_welch['t']:.3f}, "
      f"df={log_welch['df']:.2f}, p={log_welch['p']:.4f}; "
      f"geometric mean ratio={ratio:.3f}, 95% CI [{np.exp(log_welch['lo']):.3f}, {np.exp(log_welch['hi']):.3f}]")
print(f"Geometric means: Control={np.exp(np.log(a).mean()):.3f}, Stress={np.exp(np.log(b).mean()):.3f}")

# Permutation tests (two-sided)
z = np.r_[a, b]
NZ = len(z)
obs = {
    "mean": b.mean() - a.mean(),
    "median": np.median(b) - np.median(a),
    "trim20": trim_mean(b, 0.20) - trim_mean(a, 0.20),
}
perm = {k: 0 for k in obs}
rngp = np.random.default_rng(SEED + 1)
for start in range(0, B, 500):
    m = min(500, B - start)
    order = np.argsort(rngp.random((m, NZ)), axis=1)
    permuted = z[order]
    s1, s2 = permuted[:, :n2], permuted[:, n2:]
    stats_perm = {
        "mean": s1.mean(axis=1) - s2.mean(axis=1),
        "median": np.median(s1, axis=1) - np.median(s2, axis=1),
        "trim20": (np.sort(s1, axis=1)[:, gb:n2 - gb].mean(axis=1)
                   - np.sort(s2, axis=1)[:, ga:n1 - ga].mean(axis=1)),
    }
    for k in perm:
        perm[k] += int(np.sum(np.abs(stats_perm[k]) >= abs(obs[k])))
print(f"\nPermutation tests (B={B}, two-sided):")
for k in perm:
    print(f"  {k:7s}: observed diff={obs[k]: .3f}, p={(perm[k] + 1) / (B + 1):.4f}")

# Kruskal-Wallis (equivalent to MWU for two groups)
kw = stats.kruskal(a, b)
print(f"\nKruskal-Wallis: H={kw.statistic:.3f}, p={kw.pvalue:.4f}")

# --------------------------------------------------------------------------
# FIGURE 1: main publication figure (two panels)
# --------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10.5,
    "axes.linewidth": 0.8,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.2,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
})

fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.15))
ax = axes[0]
positions = [1, 2]
rngj = np.random.default_rng(7)

# Boxplots
bp = ax.boxplot([a, b], positions=positions, widths=0.44, patch_artist=True,
                showfliers=False, whis=1.5, medianprops=dict(color="black", linewidth=1.8),
                whiskerprops=dict(linewidth=1.1), capprops=dict(linewidth=1.1),
                boxprops=dict(linewidth=1.1))
for patch, (name, _) in zip(bp["boxes"], groups):
    patch.set_facecolor(COL[name])
    patch.set_alpha(0.12)
    patch.set_edgecolor(COL[name])
for i, (name, x) in enumerate(groups):
    for part in ("whiskers", "caps"):
        for j in range(2):
            bp[part][2 * i + j].set_color(COL[name])
# median lines colored
for i, (name, _) in enumerate(groups):
    bp["medians"][i].set_color(COL[name])

# Jittered observations
for i, (name, x) in enumerate(groups, start=1):
    jit = rngj.uniform(-0.105, 0.105, size=len(x))
    ax.scatter(i + jit, x, s=26, color=COL[name], alpha=0.78,
               edgecolor="white", linewidth=0.5, zorder=3)

# Means as open diamonds
for i, (name, x) in enumerate(groups, start=1):
    ax.scatter(i, x.mean(), marker="D", s=52, facecolor="white",
               edgecolor=COL[name], linewidth=1.6, zorder=5)

ax.set_xticks(positions)
ax.set_xticklabels([f"Control\n(n = {n1})", f"Stress\n(n = {n2})"])
ax.set_ylabel("Cortisol")
ax.set_xlim(0.45, 2.55)
ax.set_ylim(0, 63)
ax.set_yticks(np.arange(0, 61, 10))
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("A  Group distributions", loc="left", fontweight="bold")

# Annotations
ax.text(0.035, 0.965,
        "Mann–Whitney U: p = 0.252\nBrown–Forsythe: p = 0.023",
        transform=ax.transAxes, va="top", ha="left", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white",
                  edgecolor="0.82", linewidth=0.6))

handles = [
    Line2D([0], [0], marker="o", linestyle="none", markersize=5,
           markerfacecolor=COL["Control"], markeredgecolor="white", label="Control"),
    Line2D([0], [0], marker="o", linestyle="none", markersize=5,
           markerfacecolor=COL["Stress"], markeredgecolor="white", label="Stress"),
    Line2D([0], [0], color="0.25", linewidth=1.8, label="Median"),
    Line2D([0], [0], marker="D", linestyle="none", markersize=5.2,
           markerfacecolor="white", markeredgecolor="0.25", markeredgewidth=1.3,
           label="Mean"),
]
ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 0.80),
          frameon=False, handletextpad=0.6, borderaxespad=0.2, ncol=2,
          columnspacing=1.0)

# Panel B: direct Q-Q plot Stress vs Control quantiles
ax2 = axes[1]
qs = np.linspace(0.5 / n1, 1 - 0.5 / n1, n1)
qa = np.quantile(a, qs)
qb = np.quantile(b, qs)
ax2.plot([0, 60], [0, 60], linestyle="--", color="0.55", linewidth=1.0, zorder=1)
ax2.scatter(qa, qb, s=30, color=COL["Stress"], alpha=0.85,
            edgecolor="white", linewidth=0.55, zorder=3)
ax2.set_xlim(0, 60)
ax2.set_ylim(0, 60)
ax2.set_xticks(np.arange(0, 61, 10))
ax2.set_yticks(np.arange(0, 61, 10))
ax2.set_aspect("equal", adjustable="box")
ax2.set_xlabel("Control quantiles")
ax2.set_ylabel("Stress quantiles")
ax2.spines[["top", "right"]].set_visible(False)
ax2.set_title("B  Quantile–quantile comparison", loc="left", fontweight="bold")
ax2.text(0.965, 0.06, "y = x", transform=ax2.transAxes, ha="right",
         va="bottom", fontsize=8.2, color="0.4")
ax2.annotate("Upper tail:\nStress > Control",
             xy=(17.5, 55.93), xytext=(31, 43),
             fontsize=8.1, color="0.25",
             arrowprops=dict(arrowstyle="-|>", color="0.4", lw=0.8,
                             shrinkA=2, shrinkB=3))
ax2.annotate("Central 50% close\nto the identity line",
             xy=(4.6, 4.6), xytext=(19, 7),
             fontsize=8.1, color="0.25",
             arrowprops=dict(arrowstyle="-|>", color="0.4", lw=0.8,
                             shrinkA=2, shrinkB=3))

fig.tight_layout(w_pad=2.2)
fig.savefig(OUT / "figure1.png", dpi=300)
fig.savefig(OUT / "figure1.pdf")
plt.close(fig)

# --------------------------------------------------------------------------
# FIGURE 2: diagnostics (normal Q-Q plots and mean/median sensitivity)
# --------------------------------------------------------------------------
fig2, axs = plt.subplots(1, 2, figsize=(8.4, 3.7))
for axx, (name, x) in zip(axs, groups):
    (osm, osr), (slope, intercept, r) = stats.probplot(x, dist="norm")
    axx.scatter(osm, osr, s=26, color=COL[name], alpha=0.85,
                edgecolor="white", linewidth=0.5, zorder=3)
    xx = np.linspace(osm.min() - 0.2, osm.max() + 0.2, 50)
    axx.plot(xx, slope * xx + intercept, color="0.35", linewidth=1.0, linestyle="--")
    axx.set_title(f"{name}: normal Q–Q", loc="left", fontweight="bold")
    axx.set_xlabel("Theoretical quantiles")
    axx.set_ylabel("Observed cortisol")
    axx.spines[["top", "right"]].set_visible(False)
    axx.text(0.04, 0.955,
             f"Skewness = {stats.skew(x, bias=False):.2f}\n"
             f"Shapiro–Wilk W = {stats.shapiro(x).statistic:.2f}, "
             f"p {'< 0.001' if stats.shapiro(x).pvalue < 0.001 else '= %.3f' % stats.shapiro(x).pvalue}",
             transform=axx.transAxes, va="top", ha="left", fontsize=8.1,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                       edgecolor="0.82", linewidth=0.6))
fig2.tight_layout(w_pad=2.2)
fig2.savefig(OUT / "figure2.png", dpi=300)
plt.close(fig2)

print("\nSaved:", OUT / "figure1.png", OUT / "figure1.pdf", OUT / "figure2.png")
