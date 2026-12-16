# -*- coding: utf-8 -*-
"""
t08 | Three-group comparison of latency under non-normal, heteroscedastic data.

Primary analysis : Kruskal-Wallis H test + Dunn post-hoc (Benjamini-Hochberg FDR)
Effect sizes     : epsilon-squared (KW), Cliff's delta + bootstrap 95% CI (pairwise),
                   Hodges-Lehmann shift + bootstrap 95% CI (pairwise)
Sensitivity      : Welch ANOVA, permutation ANOVA (raw and log scale), log-scale ANOVA
Output           : printed statistics + figure1.png / figure1.pdf
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
from itertools import combinations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ----------------------------------------------------------------------------- paths
DATA = (r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496"
        r"\paper-ready\benchmark\tasks\t08_three_group_nonnormal\data.csv")
OUTDIR = (r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496"
          r"\paper-ready\benchmark\results\simple_prompt\t08")
os.makedirs(OUTDIR, exist_ok=True)

GROUPS = ["Ctrl", "LowDose", "HighDose"]
RNG = np.random.default_rng(20261216)
N_BOOT = 10000

df = pd.read_csv(DATA)
assert list(df.columns) == ["group", "latency"]
assert df["latency"].notna().all()
assert set(df["group"].unique()) == set(GROUPS)
x = {g: df.loc[df["group"] == g, "latency"].to_numpy(float) for g in GROUPS}
n_total = len(df)


# ----------------------------------------------------------------------------- helpers
def bootstrap_ci_stat(arrays, stat_fn, n_boot=N_BOOT, alpha=0.05, rng=RNG):
    """Percentile bootstrap CI by resampling observations within each group."""
    idx = [np.arange(len(a)) for a in arrays]
    boots = np.empty(n_boot)
    for b in range(n_boot):
        samples = [a[rng.integers(0, len(a), len(a))] for a in arrays]
        boots[b] = stat_fn(samples)
    return np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])


def cliffs_delta(a, b):
    """Cliff's delta = P(a>b) - P(a<b); negative means group a tends to be smaller."""
    diff = a[:, None] - b[None, :]
    return (np.sign(diff).sum()) / (len(a) * len(b))


def hodges_lehmann(a, b):
    """Hodges-Lehmann two-sample shift estimator (median of pairwise differences)."""
    return np.median(a[:, None] - b[None, :])


def dunn_test(x, groups):
    """Dunn's post-hoc test for Kruskal-Wallis with tie correction and BH FDR."""
    all_vals = np.concatenate([x[g] for g in groups])
    ranks = stats.rankdata(all_vals)
    N = len(all_vals)
    k = len(groups)
    # rank means per group
    pos = 0
    rbar, ns = {}, {}
    for g in groups:
        ns[g] = len(x[g])
        rbar[g] = ranks[pos:pos + ns[g]].mean()
        pos += ns[g]
    # tie correction to sigma^2
    _, counts = np.unique(all_vals, return_counts=True)
    tie_term = np.sum(counts ** 3 - counts)
    sigma2 = (N * (N + 1) / 12.0) - tie_term / (12.0 * (N - 1))
    rows = []
    for a, b in combinations(groups, 2):
        diff = rbar[a] - rbar[b]
        z = diff / np.sqrt(sigma2 * (1.0 / ns[a] + 1.0 / ns[b]))
        p = 2 * stats.norm.sf(abs(z))
        rows.append({"pair": f"{a} vs {b}", "g1": a, "g2": b,
                     "rank_mean_1": rbar[a], "rank_mean_2": rbar[b],
                     "rank_diff": diff, "z": z, "p": p})
    res = pd.DataFrame(rows)
    # Benjamini-Hochberg
    m = len(res)
    order = np.argsort(res["p"].to_numpy())
    q = np.empty(m)
    running = 1.0
    for i in range(m - 1, -1, -1):
        running = min(running, res["p"].to_numpy()[order[i]] * m / (i + 1))
        q[order[i]] = running
    res["p_bh"] = q
    return res


def welch_anova(arrays):
    """Welch's heteroscedastic one-way ANOVA (F, df1, df2, p)."""
    k = len(arrays)
    n = np.array([len(a) for a in arrays], float)
    m = np.array([a.mean() for a in arrays], float)
    v = np.array([a.var(ddof=1) for a in arrays], float)
    w = n / v
    mw = np.sum(w * m) / np.sum(w)
    A = np.sum(w * (m - mw) ** 2) / (k - 1)
    B = 1 + (2 * (k - 2) / (k ** 2 - 1)) * np.sum((1 - w / np.sum(w)) ** 2 / (n - 1))
    F = A / B
    df1 = k - 1
    df2 = (k ** 2 - 1) / (3 * np.sum((1 - w / np.sum(w)) ** 2 / (n - 1)))
    return F, df1, df2, stats.f.sf(F, df1, df2)


def permutation_anova(arrays, labels, n_perm=20000, seed=20261216):
    """Permutation one-way ANOVA on the F statistic."""
    values = np.concatenate(arrays)
    labs = np.concatenate([[g] * len(a) for g, a in zip(labels, arrays)])
    uniq = list(labels)
    def f_stat(v, l):
        grand = v.mean()
        ssb = sum((l == g).sum() * (v[l == g].mean() - grand) ** 2 for g in uniq)
        ssw = sum(((v[l == g] - v[l == g].mean()) ** 2).sum() for g in uniq)
        return (ssb / (len(uniq) - 1)) / (ssw / (len(v) - len(uniq)))
    f0 = f_stat(values, labs)
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(n_perm):
        if f_stat(values, rng.permutation(labs)) >= f0:
            exceed += 1
    return f0, (exceed + 1) / (n_perm + 1)


# ----------------------------------------------------------------------------- 1. descriptives
desc_rows = []
for g in GROUPS:
    a = x[g]
    sw = stats.shapiro(a)
    q1, q3 = np.percentile(a, [25, 75])
    desc_rows.append({
        "group": g, "n": len(a),
        "mean": a.mean(), "sd": a.std(ddof=1),
        "median": np.median(a), "q1": q1, "q3": q3,
        "iqr": q3 - q1, "min": a.min(), "max": a.max(),
        "skew": stats.skew(a, bias=False), "kurt": stats.kurtosis(a, bias=False),
        "shapiro_W": sw.statistic, "shapiro_p": sw.pvalue,
    })
desc = pd.DataFrame(desc_rows)

lev_mean = stats.levene(*[x[g] for g in GROUPS], center="mean")
lev_median = stats.levene(*[x[g] for g in GROUPS], center="median")
bart = stats.bartlett(*[x[g] for g in GROUPS])

# skewness of log-transformed data and normal/log assumptions
shapiro_log = [stats.shapiro(np.log(x[g])) for g in GROUPS]
lev_log = stats.levene(*[np.log(x[g]) for g in GROUPS], center="mean")

# ----------------------------------------------------------------------------- 2. primary KW
kw = stats.kruskal(*[x[g] for g in GROUPS])
H = kw.statistic
df_kw = len(GROUPS) - 1
eps2 = H / (n_total - 1)  # epsilon-squared, KW effect size
eps2_ci = bootstrap_ci_stat(
    [x[g] for g in GROUPS],
    lambda s: stats.kruskal(*s).statistic / (sum(len(a) for a in s) - 1),
)
dunn = dunn_test(x, GROUPS)

# pairwise effect sizes & CIs
pair_rows = []
for a, b in combinations(GROUPS, 2):
    xa, xb = x[a], x[b]
    delta = cliffs_delta(xa, xb)
    delta_ci = bootstrap_ci_stat([xa, xb], lambda s: cliffs_delta(s[0], s[1]))
    hl = hodges_lehmann(xa, xb)
    hl_ci = bootstrap_ci_stat([xa, xb], lambda s: hodges_lehmann(s[0], s[1]))
    mw = stats.mannwhitneyu(xa, xb, alternative="two-sided")
    med_diff = np.median(xa) - np.median(xb)
    med_ci = bootstrap_ci_stat([xa, xb], lambda s: np.median(s[0]) - np.median(s[1]))
    pair_rows.append({
        "pair": f"{a} vs {b}", "g1": a, "g2": b,
        "cliffs_delta": delta, "delta_lo": delta_ci[0], "delta_hi": delta_ci[1],
        "HL_shift": hl, "HL_lo": hl_ci[0], "HL_hi": hl_ci[1],
        "median_diff": med_diff, "mdiff_lo": med_ci[0], "mdiff_hi": med_ci[1],
        "MW_U": mw.statistic, "MW_p": mw.pvalue,
    })
pairs = pd.DataFrame(pair_rows)

# bootstrap CIs for group medians and means
med_ci_rows = []
for g in GROUPS:
    a = x[g]
    ci_med = bootstrap_ci_stat([a], lambda s: np.median(s[0]))
    ci_mean = bootstrap_ci_stat([a], lambda s: np.mean(s[0]))
    med_ci_rows.append({"group": g, "median": np.median(a),
                        "median_lo": ci_med[0], "median_hi": ci_med[1],
                        "mean": a.mean(), "mean_lo": ci_mean[0], "mean_hi": ci_mean[1]})
group_ci = pd.DataFrame(med_ci_rows).set_index("group")

# ----------------------------------------------------------------------------- 3. sensitivity
welch = welch_anova([x[g] for g in GROUPS])
perm_raw = permutation_anova([x[g] for g in GROUPS], GROUPS)
perm_log = permutation_anova([np.log(x[g]) for g in GROUPS], GROUPS)
anova_raw = stats.f_oneway(*[x[g] for g in GROUPS])
anova_log = stats.f_oneway(*[np.log(x[g]) for g in GROUPS])
kw_log = stats.kruskal(*[np.log(x[g]) for g in GROUPS])

# ----------------------------------------------------------------------------- 4. print report
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
print("=== DESCRIPTIVES ===")
print(desc.round(3).to_string(index=False))
print("\n=== ASSUMPTIONS ===")
print(f"Shapiro-Wilk per group: " + ", ".join(
    f"{r.group}: W={r.shapiro_W:.3f}, p={r.shapiro_p:.4f}" for r in desc.itertuples()))
print(f"Levene (mean): F={lev_mean.statistic:.3f}, p={lev_mean.pvalue:.4g}")
print(f"Levene (median): F={lev_median.statistic:.3f}, p={lev_median.pvalue:.4g}")
print(f"Bartlett: chi2={bart.statistic:.3f}, p={bart.pvalue:.4g}")
print("Log-scale Shapiro: " + ", ".join(
    f"{g}: W={s.statistic:.3f}, p={s.pvalue:.4f}" for g, s in zip(GROUPS, shapiro_log)))
print(f"Log-scale Levene (mean): F={lev_log.statistic:.3f}, p={lev_log.pvalue:.4f}")
print("\n=== KRUSKAL-WALLIS ===")
print(f"H={H:.3f}, df={df_kw}, p={kw.pvalue:.5f}, epsilon2={eps2:.3f} "
      f"(95% CI {eps2_ci[0]:.3f} to {eps2_ci[1]:.3f})")
print("\n=== DUNN POST-HOC (BH) ===")
print(dunn.round(4).to_string(index=False))
print("\n=== PAIRWISE EFFECT SIZES ===")
print(pairs.round(3).to_string(index=False))
print("\n=== GROUP MEDIAN/MEAN BOOTSTRAP CI ===")
print(group_ci.round(3).to_string())
print("\n=== SENSITIVITY ===")
print(f"Classical ANOVA raw: F({df_kw},{n_total-len(GROUPS)})={anova_raw.statistic:.3f}, p={anova_raw.pvalue:.5f}")
print(f"Welch ANOVA raw: F({welch[1]:.0f},{welch[2]:.2f})={welch[0]:.3f}, p={welch[3]:.5f}")
print(f"Permutation ANOVA raw: F={perm_raw[0]:.3f}, p={perm_raw[1]:.5f}")
print(f"ANOVA log: F({df_kw},{n_total-len(GROUPS)})={anova_log.statistic:.3f}, p={anova_log.pvalue:.5f}")
print(f"KRUSKAL-WALLIS log: H={kw_log.statistic:.3f}, p={kw_log.pvalue:.5f}")
print(f"Permutation ANOVA log: F={perm_log[0]:.3f}, p={perm_log[1]:.5f}")

# ----------------------------------------------------------------------------- 5. figure
# Paper-ready figure: violin + box + jittered individual points,
# median with 95% bootstrap CI (error bars), Dunn BH-adjusted pairwise p.
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COLORS = {"Ctrl": "#4C72B0", "LowDose": "#DD8452", "HighDose": "#55A868"}
rng_jit = np.random.default_rng(7)

fig, ax = plt.subplots(figsize=(5.4, 5.0), dpi=300)

positions = np.arange(len(GROUPS))
# violin (kernel density, clipped to observed range)
for i, g in enumerate(GROUPS):
    a = x[g]
    vp = ax.violinplot(a, positions=[i], widths=0.62, showextrema=False,
                       showmeans=False, points=200, bw_method=0.45)
    for body in vp["bodies"]:
        body.set_facecolor(COLORS[g])
        body.set_edgecolor("none")
        body.set_alpha(0.28)
        body.set_zorder(1)

# box plot (median line + IQR box + whiskers within 1.5 IQR)
bp = ax.boxplot([x[g] for g in GROUPS], positions=positions, widths=0.30,
                patch_artist=True, showfliers=False, whis=1.5,
                medianprops=dict(color="black", linewidth=1.6),
                boxprops=dict(edgecolor="black", linewidth=1.0),
                whiskerprops=dict(color="black", linewidth=1.0),
                capprops=dict(color="black", linewidth=1.0))
for patch, g in zip(bp["boxes"], GROUPS):
    patch.set_facecolor("white")
    patch.set_alpha(0.85)
    patch.set_zorder(2)

# individual points with deterministic horizontal jitter
for i, g in enumerate(GROUPS):
    a = x[g]
    jitter = rng_jit.uniform(-0.085, 0.085, len(a))
    ax.scatter(np.full(len(a), i) + jitter, a, s=26, color=COLORS[g],
               edgecolor="white", linewidth=0.5, alpha=0.95, zorder=3)

# median + 95% bootstrap CI error bars
for i, g in enumerate(GROUPS):
    ci = group_ci.loc[g]
    ax.errorbar(i, ci["median"],
                yerr=[[ci["median"] - ci["median_lo"]], [ci["median_hi"] - ci["median"]]],
                fmt="D", markersize=6.5, markerfacecolor="black", markeredgecolor="white",
                markeredgewidth=0.8, ecolor="black", elinewidth=1.6, capsize=5,
                capthick=1.6, zorder=4)

# significance annotation for the only BH-significant pair (Ctrl vs HighDose)
row_ch = dunn[(dunn["g1"] == "Ctrl") & (dunn["g2"] == "HighDose")].iloc[0]
p_bh = row_ch["p_bh"]
y_bar = max(x["HighDose"].max(), x["Ctrl"].max()) + 5.0
ax.plot([0, 0, 2, 2], [y_bar - 1.2, y_bar, y_bar, y_bar - 1.2],
        lw=1.1, color="black", clip_on=False)
ax.text(1, y_bar + 1.4, f"Dunn, BH-adjusted q = {p_bh:.3f}",
        ha="center", va="bottom", fontsize=9.0)

ax.set_xticks(positions)
ax.set_xticklabels(GROUPS)
ax.set_ylabel("Latency (s)", fontsize=11)
ax.set_xlabel("Group", fontsize=11)
ax.set_ylim(bottom=0, top=y_bar + 8.0)
ax.yaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.5)
ax.set_axisbelow(True)

legend_handles = [
    Line2D([0], [0], marker="o", color="none", markerfacecolor="#777777",
           markeredgecolor="white", markersize=6, label="Individual observation"),
    Line2D([0], [0], marker="D", color="black", markerfacecolor="black",
           markersize=6, linestyle="none", label="Median"),
    Line2D([0], [0], color="black", linewidth=1.6, label="95% bootstrap CI of median"),
    Line2D([0], [0], color="black", linewidth=1.0,
           label="Box: IQR; whiskers: 1.5 x IQR"),
]
ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.18),
          ncol=2, frameon=False, fontsize=7.6, handlelength=1.8, columnspacing=1.2)

fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, "figure1.png"), dpi=600, bbox_inches="tight")
fig.savefig(os.path.join(OUTDIR, "figure1.pdf"), bbox_inches="tight")
plt.close(fig)

# save machine-readable summary tables
desc.to_csv(os.path.join(OUTDIR, "descriptives.csv"), index=False)
dunn.to_csv(os.path.join(OUTDIR, "dunn_posthoc.csv"), index=False)
pairs.to_csv(os.path.join(OUTDIR, "pairwise_effect_sizes.csv"), index=False)
print("\nSaved figure1.png, figure1.pdf and summary CSVs to", OUTDIR)
