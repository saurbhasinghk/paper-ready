"""
t08_three_group_nonnormal: Ctrl / LowDose / HighDose latency comparison.

Primary analysis: Kruskal-Wallis test (non-parametric, robust to skew and
heteroscedasticity), followed by Dunn's pairwise post-hoc test with Holm
correction (two-sided, family of 3 pairs) and rank-based effect sizes.
Sensitivity analysis: Welch ANOVA + Games-Howell pairwise comparisons,
pairwise Mann-Whitney U tests with Holm correction, and bootstrap 95% CIs
for median differences.

Implemented with scipy / numpy / pandas / matplotlib only.
"""

from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# ----------------------------------------------------------------------------
# Paths and data
# ----------------------------------------------------------------------------
BASE = Path(
    r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496"
    r"\paper-ready\benchmark\tasks\t08_three_group_nonnormal"
)
OUTDIR = Path(
    r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496"
    r"\paper-ready\benchmark\results\top_skill\t08"
)
OUTDIR.mkdir(parents=True, exist_ok=True)

GROUPS = ["Ctrl", "LowDose", "HighDose"]
SEED = 20261216

df = pd.read_csv(BASE / "data.csv")
df["group"] = pd.Categorical(df["group"], categories=GROUPS, ordered=True)
data = {g: df.loc[df["group"] == g, "latency"].to_numpy(float) for g in GROUPS}
N = len(df)
K = len(GROUPS)

print("=" * 72)
print("DATA OVERVIEW")
print("=" * 72)
print(f"N = {N}, groups = {K}, missing latency = {df['latency'].isna().sum()}")
desc = (
    df.groupby("group", observed=True)["latency"]
    .agg(
        n="count",
        mean="mean",
        sd=lambda x: x.std(ddof=1),
        median="median",
        q1=lambda x: x.quantile(0.25),
        q3=lambda x: x.quantile(0.75),
        iqr=lambda x: x.quantile(0.75) - x.quantile(0.25),
        min="min",
        max="max",
        skew=lambda x: stats.skew(x, bias=False),
    )
    .round(3)
)
print(desc.to_string())

# ----------------------------------------------------------------------------
# Assumptions
# ----------------------------------------------------------------------------
print("\n" + "=" * 72)
print("ASSUMPTION CHECKS")
print("=" * 72)
shapiro_rows = []
for g in GROUPS:
    w, p = stats.shapiro(data[g])
    shapiro_rows.append({"group": g, "W": w, "p": p})
    print(f"Shapiro-Wilk {g:8s}: W = {w:.3f}, p = {p:.4g}")
lev = stats.levene(*[data[g] for g in GROUPS], center="median")
print(f"Levene (median-centered): F({K-1},{N-K}) = {lev.statistic:.3f}, p = {lev.pvalue:.4f}")

# IQR-based outlier count (exploratory description only, no data removed)
out_rows = []
for g in GROUPS:
    x = data[g]
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((x < lo) | (x > hi)).sum())
    out_rows.append({"group": g, "n_IQR_outliers": n_out, "lower_fence": lo, "upper_fence": hi})
print("IQR outlier screen (no observations removed):")
print(pd.DataFrame(out_rows).round(3).to_string(index=False))

# ----------------------------------------------------------------------------
# Primary: Kruskal-Wallis + epsilon-squared
# ----------------------------------------------------------------------------
print("\n" + "=" * 72)
print("PRIMARY: KRUSKAL-WALLIS")
print("=" * 72)
kw = stats.kruskal(*[data[g] for g in GROUPS])
H = float(kw.statistic)
p_kw = float(kw.pvalue)
eps2 = (H - K + 1) / (N - K)  # epsilon-squared (Kelley-type adjustment)
eta2_H = H / (N - 1)  # unadjusted H-based eta-squared
print(f"H({K-1}) = {H:.3f}, p = {p_kw:.4f}")
print(f"epsilon-squared = {eps2:.3f}; eta2_H = H/(N-1) = {eta2_H:.3f}")

# Bootstrap CI for epsilon-squared
rng = np.random.default_rng(SEED)
boot_eps = []
for _ in range(5000):
    s = {
        g: rng.choice(data[g], size=len(data[g]), replace=True) for g in GROUPS
    }
    hb = stats.kruskal(*s.values()).statistic
    boot_eps.append((hb - K + 1) / (N - K))
eps_ci = np.percentile(boot_eps, [2.5, 97.5])
print(f"Bootstrap 95% CI for epsilon-squared: [{eps_ci[0]:.3f}, {eps_ci[1]:.3f}]")

# ----------------------------------------------------------------------------
# Dunn's post-hoc test with tie correction and Holm adjustment
# ----------------------------------------------------------------------------
print("\n" + "=" * 72)
print("POST-HOC: DUNN'S TEST (Holm-adjusted, 3-pair family)")
print("=" * 72)
ranks = stats.rankdata(df["latency"].to_numpy(float))
_, tie_counts = np.unique(df["latency"].to_numpy(float), return_counts=True)
tie_term = np.sum(tie_counts**3 - tie_counts) / (12 * (N - 1))
A = N * (N + 1) / 12 - tie_term
rank_pos = {g: np.where(df["group"].to_numpy() == g)[0] for g in GROUPS}
mean_rank = {g: ranks[rank_pos[g]].mean() for g in GROUPS}
print("Mean ranks:", {g: round(float(v), 2) for g, v in mean_rank.items()})

pairs = list(combinations(GROUPS, 2))
dunn = []
for a, b in pairs:
    se = np.sqrt(A * (1 / len(data[a]) + 1 / len(data[b])))
    z = (mean_rank[a] - mean_rank[b]) / se
    p = 2 * stats.norm.sf(abs(z))
    dunn.append({"pair": f"{a} vs {b}", "a": a, "b": b, "z": z, "p_raw": p})

# Holm step-down adjustment
order = np.argsort([d["p_raw"] for d in dunn])
running = 0.0
for rank, idx in enumerate(order):
    adj = min(1.0, dunn[idx]["p_raw"] * (len(dunn) - rank))
    running = max(running, adj)
    dunn[idx]["p_holm"] = running
for d in dunn:
    print(
        f"{d['pair']:20s}: z = {d['z']:+.3f}, p_raw = {d['p_raw']:.4f}, "
        f"p_Holm = {d['p_holm']:.4f}"
    )

# Rank-biserial correlation for each pair (positive = first group higher)
print("\nRank-biserial correlations (Mann-Whitney; positive = first-named group higher):")
for d in dunn:
    a, b = d["a"], d["b"]
    u = stats.mannwhitneyu(data[a], data[b], alternative="two-sided")
    n1, n2 = len(data[a]), len(data[b])
    rbc = 2 * u.statistic / (n1 * n2) - 1
    d["U"] = float(u.statistic)
    d["p_mwu"] = float(u.pvalue)
    d["r_rb"] = float(rbc)
    print(
        f"{d['pair']:20s}: U = {u.statistic:.1f}, p_MWU = {u.pvalue:.4f}, "
        f"r_rb = {rbc:+.3f}"
    )

# Holm adjustment for MWU p-values
order = np.argsort([d["p_mwu"] for d in dunn])
running = 0.0
for rank, idx in enumerate(order):
    adj = min(1.0, dunn[idx]["p_mwu"] * (len(dunn) - rank))
    running = max(running, adj)
    dunn[idx]["p_mwu_holm"] = running
print("MWU p (Holm):", {d["pair"]: round(d["p_mwu_holm"], 4) for d in dunn})

# ----------------------------------------------------------------------------
# Sensitivity: Welch ANOVA + Games-Howell, Hedges' g
# ----------------------------------------------------------------------------
print("\n" + "=" * 72)
print("SENSITIVITY: WELCH ANOVA + GAMES-HOWELL")
print("=" * 72)
means = {g: data[g].mean() for g in GROUPS}
vars_ = {g: data[g].var(ddof=1) for g in GROUPS}
ns = {g: len(data[g]) for g in GROUPS}
w = np.array([ns[g] / vars_[g] for g in GROUPS])
mean_w = np.sum(w * np.array([means[g] for g in GROUPS])) / np.sum(w)
num = np.sum(w * (np.array([means[g] for g in GROUPS]) - mean_w) ** 2) / (K - 1)
A_w = 1 + (2 * (K - 2) / (K**2 - 1)) * np.sum(
    (1 - w / np.sum(w)) ** 2 / (np.array([ns[g] for g in GROUPS]) - 1)
)
F_w = num / A_w
df2_w = (K**2 - 1) / (3 * np.sum((1 - w / np.sum(w)) ** 2 / (np.array([ns[g] for g in GROUPS]) - 1)))
p_w = stats.f.sf(F_w, K - 1, df2_w)
print(f"Welch ANOVA: F({K-1}, {df2_w:.2f}) = {F_w:.3f}, p = {p_w:.4f}")

print("\nGames-Howell pairwise (df = Welch-Satterthwaite per pair; Hedges' g):")
gh = []
for a, b in pairs:
    diff = means[a] - means[b]
    se = np.sqrt(vars_[a] / ns[a] + vars_[b] / ns[b])
    t = diff / se
    dfw = (vars_[a] / ns[a] + vars_[b] / ns[b]) ** 2 / (
        (vars_[a] / ns[a]) ** 2 / (ns[a] - 1) + (vars_[b] / ns[b]) ** 2 / (ns[b] - 1)
    )
    q = abs(t) * np.sqrt(2)
    p_gh = float(stats.studentized_range.sf(q, K, dfw))
    sp = np.sqrt(
        ((ns[a] - 1) * vars_[a] + (ns[b] - 1) * vars_[b]) / (ns[a] + ns[b] - 2)
    )
    g_hedges = diff / sp * (1 - 3 / (4 * (ns[a] + ns[b]) - 9))
    gh.append({"pair": f"{a} vs {b}", "diff": diff, "t": t, "df": dfw, "p_GH": p_gh, "g": g_hedges})
    print(
        f"{a:8s} vs {b:8s}: diff = {diff:+.2f}, t({dfw:.1f}) = {t:+.2f}, "
        f"p_GH = {p_gh:.4f}, Hedges g = {g_hedges:+.2f}"
    )

# ----------------------------------------------------------------------------
# Bootstrap 95% CI for median differences
# ----------------------------------------------------------------------------
print("\n" + "=" * 72)
print("BOOTSTRAP 95% CIs FOR MEDIAN DIFFERENCES (20,000 resamples)")
print("=" * 72)
rng = np.random.default_rng(SEED)
boot_med = {}
for a, b in pairs:
    diffs = np.empty(20000)
    for i in range(20000):
        diffs[i] = np.median(rng.choice(data[a], ns[a], replace=True)) - np.median(
            rng.choice(data[b], ns[b], replace=True)
        )
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    boot_med[(a, b)] = (np.median(data[a]) - np.median(data[b]), lo, hi)
    print(f"{a:8s} - {b:8s}: median diff = {boot_med[(a, b)][0]:+.2f}, 95% CI [{lo:+.2f}, {hi:+.2f}]")

# ----------------------------------------------------------------------------
# Figure: box + jittered raw data (A), ECDF (B)
# ----------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    }
)

# Okabe-Ito colors (colorblind-safe) + distinct marker shapes for redundancy
COLORS = {"Ctrl": "#0072B2", "LowDose": "#E69F00", "HighDose": "#D55E00"}
MARKERS = {"Ctrl": "o", "LowDose": "s", "HighDose": "^"}
XPOS = {g: i + 1 for i, g in enumerate(GROUPS)}

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(7.2, 3.2), layout="constrained", gridspec_kw={"width_ratios": [1.25, 1]}
)

# Panel A: box (median, IQR, 1.5 IQR whiskers) + jittered raw points
rng_plot = np.random.default_rng(SEED)
bp = ax1.boxplot(
    [data[g] for g in GROUPS],
    positions=[XPOS[g] for g in GROUPS],
    widths=0.46,
    showfliers=False,  # all points are drawn explicitly below
    patch_artist=True,
    medianprops=dict(color="black", linewidth=1.5),
    whiskerprops=dict(color="#555555", linewidth=0.9),
    capprops=dict(color="#555555", linewidth=0.9),
    boxprops=dict(linewidth=0.9),
)
for patch, g in zip(bp["boxes"], GROUPS):
    patch.set_facecolor(COLORS[g])
    patch.set_alpha(0.22)
    patch.set_edgecolor(COLORS[g])
for g in GROUPS:
    x = data[g]
    jit = rng_plot.uniform(-0.13, 0.13, size=len(x))
    ax1.scatter(
        XPOS[g] + jit,
        x,
        s=18,
        color=COLORS[g],
        marker=MARKERS[g],
        alpha=0.85,
        edgecolors="white",
        linewidths=0.4,
        zorder=3,
        label=g,
    )
    # mean as white diamond for context
    ax1.scatter(
        XPOS[g],
        x.mean(),
        marker="D",
        s=34,
        facecolor="white",
        edgecolor="black",
        linewidths=0.8,
        zorder=4,
    )
# Pairwise annotation: Kruskal-Wallis + Dunn-Holm Ctrl vs HighDose
ymax = max(max(data[g]) for g in GROUPS)
ax1.set_ylim(0, ymax * 1.32)
y_bar = ymax * 1.10
ax1.plot([XPOS["Ctrl"], XPOS["Ctrl"], XPOS["HighDose"], XPOS["HighDose"]],
         [y_bar, y_bar * 1.02, y_bar * 1.02, y_bar], color="black", linewidth=0.8)
ax1.text(
    (XPOS["Ctrl"] + XPOS["HighDose"]) / 2,
    y_bar * 1.03,
    "Dunn p = .010",
    ha="center",
    va="bottom",
    fontsize=7.5,
)
ax1.text(
    0.012, 0.895, "\u25c7 = mean", transform=ax1.transAxes,
    fontsize=7.5, color="#333333", va="top",
)
ax1.set_xticks([XPOS[g] for g in GROUPS])
ax1.set_xticklabels([f"{g}\n(n = 20)" for g in GROUPS])
ax1.set_ylabel("Latency (unit)")
ax1.set_title("A  Observed data, median and IQR", loc="left", fontsize=9.5, fontweight="bold")
ax1.grid(axis="y", color="#DDDDDD", linewidth=0.6)
ax1.set_axisbelow(True)
ax1.text(
    0.01,
    0.985,
    "Kruskal-Wallis H(2) = 8.58, p = .014, ε² = .115",
    transform=ax1.transAxes,
    fontsize=7.3,
    va="top",
    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#BBBBBB", linewidth=0.5),
)

# Panel B: empirical cumulative distribution functions
for g in GROUPS:
    x = np.sort(data[g])
    y = np.arange(1, len(x) + 1) / len(x)
    ax2.step(
        np.concatenate([[x[0]], x, [x[-1]]]),
        np.concatenate([[0], y, [1]]),
        where="post",
        color=COLORS[g],
        linewidth=1.6,
        linestyle={"Ctrl": "-", "LowDose": "--", "HighDose": ":"}[g],
        label=g,
    )
ax2.set_xlim(0, 50)
ax2.set_ylim(0, 1.02)
ax2.set_xlabel("Latency (unit)")
ax2.set_ylabel("Cumulative proportion")
ax2.set_title("B  Empirical cumulative distributions", loc="left", fontsize=9.5, fontweight="bold")
ax2.grid(color="#DDDDDD", linewidth=0.6)
ax2.set_axisbelow(True)
ax2.legend(frameon=False, fontsize=7.5, loc="lower right")

fig.savefig(OUTDIR / "figure1.png", dpi=600)
fig.savefig(OUTDIR / "figure1.pdf")
fig.savefig(OUTDIR / "figure1.svg")
plt.close(fig)

print("\nSaved figure1.png / figure1.pdf / figure1.svg to", OUTDIR)
