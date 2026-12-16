#!/usr/bin/env python3
"""
t08: Three-group comparison of skewedly distributed latency data
(Ctrl vs LowDose vs HighDose).

Primary analysis : Kruskal-Wallis H test + Dunn post-hoc (Holm) + epsilon^2
Ordered trend    : Jonckheere-Terpstra test (permutation p-value, ties handled)
Robustness       : Welch ANOVA (raw and log scale), permutation ANOVA,
                   permutation Kruskal-Wallis, pairwise Mann-Whitney (Holm)
Effect sizes     : Hodges-Lehmann pairwise shift with bootstrap 95% CI,
                   group medians with bootstrap 95% CI
Figure           : Figure 1 (A: box + jittered points, log y; B: ECDF, log x)

Run:  D:/Miniconda/python.exe analysis.py
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
from scipy import stats

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "tasks" / "t08_three_group_nonnormal" / "data.csv"
GROUPS = ["Ctrl", "LowDose", "HighDose"]
SEED = 20261216
B_BOOT = 10_000
B_PERM = 100_000


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def holm_adjust(pvals):
    """Holm-Bonferroni step-down adjusted p-values (preserves input order)."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(running, (m - rank) * p[idx]))
        adj[idx] = val
        running = val
    return adj


def p_text(p: float, digits: int = 3) -> str:
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.{digits}f}"


def perm_labels(n_perms: int, sizes, rng):
    """Rows are random permutations of the group-label multiset."""
    base = np.repeat(np.arange(len(sizes)), sizes).astype(np.int8)
    n = base.size
    out = np.empty((n_perms, n), dtype=np.int8)
    chunk = 20_000
    for start in range(0, n_perms, chunk):
        b = min(chunk, n_perms - start)
        order = rng.random((b, n)).argsort(axis=1)
        out[start:start + b] = base[order]
    return out


def describe(x):
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return {
        "n": int(len(x)),
        "mean": float(np.mean(x)),
        "sd": float(np.std(x, ddof=1)),
        "se": float(stats.sem(x)),
        "min": float(np.min(x)),
        "q1": float(q1),
        "median": float(med),
        "q3": float(q3),
        "max": float(np.max(x)),
        "iqr": float(q3 - q1),
        "skew": float(stats.skew(x, bias=False)),
        "geom_mean": float(np.exp(np.mean(np.log(x)))),
    }


def dunn_test(groups: dict):
    """Dunn's test (1964) with tie correction; returns list of pairwise dicts."""
    names = list(groups)
    all_values = np.concatenate([groups[n] for n in names])
    ranks = stats.rankdata(all_values)
    N = all_values.size
    _, tie_counts = np.unique(all_values, return_counts=True)
    tie_term = np.sum(tie_counts ** 3 - tie_counts)
    A = N * (N + 1) / 12.0 - tie_term / (12.0 * (N - 1))

    mean_ranks = {}
    pos = 0
    for n in names:
        x = groups[n]
        mean_ranks[n] = float(ranks[pos:pos + len(x)].mean())
        pos += len(x)

    rows = []
    for a, b in combinations(names, 2):
        se = np.sqrt(A * (1.0 / len(groups[a]) + 1.0 / len(groups[b])))
        z = (mean_ranks[a] - mean_ranks[b]) / se
        p = 2.0 * stats.norm.sf(abs(z))
        rows.append({"pair": f"{a} vs {b}", "a": a, "b": b,
                     "mean_rank_a": mean_ranks[a], "mean_rank_b": mean_ranks[b],
                     "z": float(z), "p_raw": float(p)})
    adj = holm_adjust([r["p_raw"] for r in rows])
    for r, pa in zip(rows, adj):
        r["p_holm"] = float(pa)
    return rows, mean_ranks, A


def hodges_lehmann_ci(xi, xj, rng, B=B_BOOT):
    """HL shift (xj - xi) and percentile bootstrap CI (resample within groups)."""
    diffs = (xj[:, None] - xi[None, :]).ravel()
    hl = float(np.median(diffs))
    ni, nj = len(xi), len(xj)
    boots = np.empty(B, dtype=float)
    chunk = 2_000
    for start in range(0, B, chunk):
        b = min(chunk, B - start)
        xs = xi[rng.integers(0, ni, size=(b, ni))]
        ys = xj[rng.integers(0, nj, size=(b, nj))]
        d = ys[:, :, None] - xs[:, None, :]
        boots[start:start + b] = np.median(d.reshape(b, -1), axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return hl, float(lo), float(hi)


def welch_anova(groups: list):
    """Welch (1951) one-way ANOVA for unequal variances."""
    k = len(groups)
    n = np.array([len(g) for g in groups], dtype=float)
    m = np.array([np.mean(g) for g in groups], dtype=float)
    v = np.array([np.var(g, ddof=1) for g in groups], dtype=float)
    w = n / v
    W = w.sum()
    mbar = (w * m).sum() / W
    A = np.sum(w * (m - mbar) ** 2) / (k - 1)
    term = np.sum((1.0 - w / W) ** 2 / (n - 1.0))
    B = 1.0 + 2.0 * (k - 2) / (k ** 2 - 1.0) * term
    F = A / B
    df1 = k - 1
    df2 = (k ** 2 - 1.0) / (3.0 * term)
    p = stats.f.sf(F, df1, df2)
    return {"F": float(F), "df1": float(df1), "df2": float(df2), "p": float(p)}


# --------------------------------------------------------------------------
# load data
# --------------------------------------------------------------------------
df = pd.read_csv(DATA)
df["group"] = pd.Categorical(df["group"], categories=GROUPS, ordered=True)
df = df.sort_values("group", kind="stable").reset_index(drop=True)
groups = {g: df.loc[df["group"] == g, "latency"].to_numpy(dtype=float) for g in GROUPS}
sizes = [len(groups[g]) for g in GROUPS]
N = sum(sizes)
k = len(GROUPS)

print("=" * 78)
print("DATA")
print("=" * 78)
print(f"file: {DATA}")
print(f"N = {N}; group sizes = {dict(zip(GROUPS, sizes))}")
print("missing values:", int(df.isna().sum().sum()))

# --------------------------------------------------------------------------
# descriptives
# --------------------------------------------------------------------------
desc = {g: describe(groups[g]) for g in GROUPS}
desc_df = pd.DataFrame(desc).T
print("\n" + "=" * 78)
print("DESCRIPTIVES")
print("=" * 78)
print(desc_df.round(3).to_string())

# --------------------------------------------------------------------------
# assumption checks
# --------------------------------------------------------------------------
print("\n" + "=" * 78)
print("ASSUMPTION CHECKS")
print("=" * 78)
shapiro = {}
for g in GROUPS:
    W, p = stats.shapiro(groups[g])
    shapiro[g] = {"W": float(W), "p": float(p)}
    print(f"Shapiro-Wilk {g:9s}: W = {W:.4f}, p = {p:.4g}")
lev = stats.levene(*[groups[g] for g in GROUPS], center="median")
flig = stats.fligner(*[groups[g] for g in GROUPS])
print(f"Levene (median-centred): F = {lev.statistic:.3f}, p = {lev.pvalue:.4g}")
print(f"Fligner-Killeen        : chi2 = {flig.statistic:.3f}, p = {flig.pvalue:.4g}")

# --------------------------------------------------------------------------
# primary: Kruskal-Wallis
# --------------------------------------------------------------------------
H, p_kw = stats.kruskal(*[groups[g] for g in GROUPS])
eps2 = (H - k + 1.0) / (N - k)
eta2_H = H / (N - 1.0)
print("\n" + "=" * 78)
print("PRIMARY: KRUSKAL-WALLIS")
print("=" * 78)
print(f"H({k-1}) = {H:.4f}, df = {k-1}, p = {p_kw:.6g}")
print(f"epsilon^2 = (H-k+1)/(N-k) = {eps2:.4f};  eta^2_H = H/(N-1) = {eta2_H:.4f}")

# Dunn post-hoc
dunn_rows, mean_ranks, dunn_A = dunn_test(groups)
print("\nDunn post-hoc (tie-corrected, Holm-adjusted):")
print(f"mean ranks: { {g: round(mean_ranks[g], 2) for g in GROUPS} }")
for r in dunn_rows:
    print(f"  {r['pair']:20s} z = {r['z']:7.3f}  p_raw = {r['p_raw']:.4g}  p_holm = {r['p_holm']:.4g}")

# pairwise Mann-Whitney as cross-check
mw_rows = []
for a, b in combinations(GROUPS, 2):
    res = stats.mannwhitneyu(groups[a], groups[b], alternative="two-sided", method="asymptotic")
    # scipy U = #(a > b) + 0.5 * ties, so positive rank-biserial => a tends larger
    U_ab = res.statistic
    rb = 2.0 * U_ab / (len(groups[a]) * len(groups[b])) - 1.0
    mw_rows.append({"pair": f"{a} vs {b}", "U": float(U_ab),
                    "p_raw": float(res.pvalue), "rank_biserial_a_minus_b": float(rb)})
mw_adj = holm_adjust([r["p_raw"] for r in mw_rows])
for r, pa in zip(mw_rows, mw_adj):
    r["p_holm"] = float(pa)
print("\nPairwise Mann-Whitney U (two-sided, asymptotic with ties, Holm-adjusted):")
for r in mw_rows:
    print(f"  {r['pair']:20s} U = {r['U']:6.1f}  p_raw = {r['p_raw']:.4g}  p_holm = {r['p_holm']:.4g}"
          f"  rank-biserial(a-b) = {r['rank_biserial_a_minus_b']:+.3f}")

# --------------------------------------------------------------------------
# Hodges-Lehmann shifts + bootstrap CIs; bootstrap median CIs
# --------------------------------------------------------------------------
rng = np.random.default_rng(SEED)
hl_rows = {}
print("\nHodges-Lehmann shift (second minus first group) with bootstrap 95% CI:")
for a, b in combinations(GROUPS, 2):
    hl, lo, hi = hodges_lehmann_ci(groups[a], groups[b], rng)
    hl_rows[f"{a} vs {b}"] = {"hl": hl, "ci_low": lo, "ci_high": hi}
    print(f"  {a:8s} -> {b:8s}: HL = {hl:7.3f}  95% CI [{lo:7.3f}, {hi:7.3f}]")

med_ci = {}
print("\nGroup medians with bootstrap 95% CI:")
for g in GROUPS:
    x = groups[g]
    boots = np.median(x[rng.integers(0, len(x), size=(B_BOOT, len(x)))], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    med_ci[g] = {"median": float(np.median(x)), "ci_low": float(lo), "ci_high": float(hi)}
    print(f"  {g:9s}: median = {np.median(x):7.3f}  95% CI [{lo:7.3f}, {hi:7.3f}]")

# --------------------------------------------------------------------------
# ordered trend: Jonckheere-Terpstra (permutation p)
# --------------------------------------------------------------------------
x_all = np.concatenate([groups[g] for g in GROUPS])
obs_labels = np.repeat(np.arange(k), sizes)
M = (x_all[:, None] < x_all[None, :]).astype(float) + 0.5 * (x_all[:, None] == x_all[None, :]).astype(float)
np.fill_diagonal(M, 0.0)


def jt_stat(labels_1d):
    J = 0.0
    for i in range(k):
        for j in range(i + 1, k):
            mask_i = labels_1d == i
            mask_j = labels_1d == j
            J += M[np.ix_(mask_i, mask_j)].sum()
    return float(J)


J_obs = jt_stat(obs_labels)
E_J = (N ** 2 - sum(n ** 2 for n in sizes)) / 4.0

labels = perm_labels(B_PERM, sizes, rng)
# sanity check: vectorised J for the observed labels must equal the naive J
L_obs = obs_labels[None, :]
_A0 = (L_obs == 0).astype(float)
_A1 = (L_obs == 1).astype(float)
_A2 = (L_obs == 2).astype(float)
_S0 = _A0 @ M
_S1 = _A1 @ M
J_obs_vec = ((_S0 * _A1).sum(axis=1) + (_S0 * _A2).sum(axis=1) + (_S1 * _A2).sum(axis=1))[0]
assert abs(J_obs_vec - J_obs) < 1e-9, (J_obs_vec, J_obs)

J_perm = np.empty(B_PERM, dtype=float)
for start in range(0, B_PERM, 20_000):
    L = labels[start:start + 20_000]
    A0 = (L == 0).astype(float)
    A1 = (L == 1).astype(float)
    A2 = (L == 2).astype(float)
    S0 = A0 @ M
    S1 = A1 @ M
    J_perm[start:start + len(L)] = (S0 * A1).sum(axis=1) + (S0 * A2).sum(axis=1) + (S1 * A2).sum(axis=1)

p_inc = (np.sum(J_perm >= J_obs) + 1) / (B_PERM + 1)
p_dec = (np.sum(J_perm <= J_obs) + 1) / (B_PERM + 1)
p_jt_two = min(1.0, 2.0 * min(p_inc, p_dec))
jt_mean = float(J_perm.mean())
jt_sd = float(J_perm.std(ddof=1))
print("\n" + "=" * 78)
print("ORDERED TREND: JONCKHEERE-TERPSTRA")
print("=" * 78)
print(f"J = {J_obs:.1f}; E[J] = {E_J:.1f}; permutation SD = {jt_sd:.3f}; z = {(J_obs - E_J)/jt_sd:.3f}")
print(f"one-sided (increasing Ctrl < LowDose < HighDose) p = {p_inc:.5g}")
print(f"two-sided p = {p_jt_two:.5g}  ({B_PERM} permutations, ties handled)")

# --------------------------------------------------------------------------
# robustness: Welch ANOVA raw / log, permutation ANOVA, permutation KW
# --------------------------------------------------------------------------
welch_raw = welch_anova([groups[g] for g in GROUPS])
welch_log = welch_anova([np.log(groups[g]) for g in GROUPS])
print("\n" + "=" * 78)
print("ROBUSTNESS / SENSITIVITY")
print("=" * 78)
print(f"Welch ANOVA (raw):      F({welch_raw['df1']:.0f}, {welch_raw['df2']:.2f}) = {welch_raw['F']:.3f}, p = {welch_raw['p']:.5g}")
print(f"Welch ANOVA (log):      F({welch_log['df1']:.0f}, {welch_log['df2']:.2f}) = {welch_log['F']:.3f}, p = {welch_log['p']:.5g}")
geom_df = pd.DataFrame({g: [desc[g]["geom_mean"]] for g in GROUPS}, index=["geometric mean"])
print(geom_df.round(3).to_string())

# permutation ANOVA F (raw)
grand_mean = x_all.mean()
ss_total = float(np.sum((x_all - grand_mean) ** 2))
x2 = x_all ** 2
F_perm = np.empty(B_PERM, dtype=float)
H_perm = np.empty(B_PERM, dtype=float)
ranks_all = stats.rankdata(x_all)
for start in range(0, B_PERM, 20_000):
    L = labels[start:start + 20_000].astype(np.int8)
    b = len(L)
    ss_between = np.empty((b, k), dtype=float)
    ss_within_num = np.empty((b, k), dtype=float)
    rank_sums = np.empty((b, k), dtype=float)
    for gidx in range(k):
        m = (L == gidx).astype(float)
        s = m @ x_all
        sq = m @ x2
        ss_within_num[:, gidx] = sq - s ** 2 / sizes[gidx]
        ss_between[:, gidx] = s ** 2 / sizes[gidx]
        rank_sums[:, gidx] = m @ ranks_all
    ss_within = ss_within_num.sum(axis=1)
    ss_b = ss_between.sum(axis=1) - float(np.sum(x_all)) ** 2 / N
    F_perm[start:start + b] = (ss_b / (k - 1)) / (ss_within / (N - k))
    H_perm[start:start + b] = 12.0 / (N * (N + 1.0)) * np.sum(rank_sums ** 2 / np.array(sizes), axis=1) - 3.0 * (N + 1.0)

F_obs = stats.f_oneway(*[groups[g] for g in GROUPS]).statistic
p_perm_anova = (np.sum(F_perm >= F_obs) + 1) / (B_PERM + 1)
p_perm_kw = (np.sum(H_perm >= H) + 1) / (B_PERM + 1)
print(f"Permutation ANOVA F:    F({k-1},{N-k}) = {F_obs:.3f}, permutation p = {p_perm_anova:.5g}")
print(f"Permutation KW:         H = {H:.3f}, permutation p = {p_perm_kw:.5g}")

# --------------------------------------------------------------------------
# figure
# --------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 9.5,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

colors = {"Ctrl": "#0072B2", "LowDose": "#E69F00", "HighDose": "#009E73"}
positions = [1, 2, 3]
xvals = [groups[g] for g in GROUPS]

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6),
                         gridspec_kw={"width_ratios": [1.0, 1.05]})

# ---- Panel A: box + jittered points, log y ----
axA = axes[0]
bp = axA.boxplot(xvals, positions=positions, widths=0.46, patch_artist=True,
                 showfliers=False, whis=1.5,
                 medianprops=dict(color="#222222", linewidth=1.5),
                 whiskerprops=dict(color="#555555", linewidth=1.0),
                 capprops=dict(color="#555555", linewidth=1.0),
                 boxprops=dict(linewidth=1.2))
for patch, med, name in zip(bp["boxes"], bp["medians"], GROUPS):
    patch.set_facecolor(to_rgba(colors[name], 0.18))
    patch.set_edgecolor(colors[name])
    med.set_color(colors[name])

rng_plot = np.random.default_rng(2026)
for pos, name in zip(positions, GROUPS):
    x = groups[name]
    jit = np.clip(rng_plot.normal(0.0, 0.06, len(x)), -0.15, 0.15)
    axA.scatter(pos + jit, x, s=15, color=colors[name], edgecolor="white",
                linewidth=0.4, alpha=0.9, zorder=3)
    axA.scatter([pos], [x.mean()], s=36, marker="D", facecolor="white",
                edgecolor="#111111", linewidth=0.9, zorder=4)

axA.set_yscale("log")
axA.set_ylim(0.42, 240)
yticks = [0.5, 1, 2, 5, 10, 20, 50]
axA.yaxis.set_major_locator(FixedLocator(yticks))
axA.yaxis.set_major_formatter(ScalarFormatter())
axA.yaxis.set_minor_locator(NullLocator())
axA.set_yticks(yticks)
axA.set_yticklabels(["0.5", "1", "2", "5", "10", "20", "50"])
axA.set_xlim(0.45, 3.55)
axA.set_xticks(positions)
axA.set_xticklabels(GROUPS)
axA.set_xlabel("")
axA.set_ylabel("Latency (log scale)")


def add_bracket(ax, x1, x2, y, text, drop=0.86, text_scale=1.16):
    ax.plot([x1, x1, x2, x2], [y * drop, y, y, y * drop],
            color="#333333", linewidth=0.8, clip_on=False)
    ax.text((x1 + x2) / 2.0, y * text_scale, text, ha="center", va="bottom",
            fontsize=7.0, color="#222222")


dunn_map = {frozenset((r["a"], r["b"])): r["p_holm"] for r in dunn_rows}
bracket_y = {frozenset(("Ctrl", "LowDose")): 76,
             frozenset(("LowDose", "HighDose")): 108,
             frozenset(("Ctrl", "HighDose")): 154}
for (a, b), y in bracket_y.items():
    xa = GROUPS.index(a) + 1
    xb = GROUPS.index(b) + 1
    add_bracket(axA, xa, xb, y, p_text(dunn_map[frozenset((a, b))]))

axA.set_title("A", loc="left", fontsize=11, fontweight="bold", pad=6)

# ---- Panel B: ECDF, log x ----
axB = axes[1]
for name in GROUPS:
    x = np.sort(groups[name])
    y = np.arange(1, len(x) + 1) / len(x)
    axB.step(x, y, where="post", color=colors[name], linewidth=1.8, label=name)

axB.set_xscale("log")
axB.set_xlim(0.45, 60)
axB.xaxis.set_major_locator(FixedLocator(yticks))
axB.xaxis.set_major_formatter(ScalarFormatter())
axB.xaxis.set_minor_locator(NullLocator())
axB.set_xticks(yticks)
axB.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "50"])
axB.set_ylim(0, 1.03)
axB.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
axB.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.00"])
axB.set_xlabel("Latency (log scale)")
axB.set_ylabel("Cumulative probability")
axB.legend(loc="lower right", frameon=False, handlelength=1.4)
axB.text(0.035, 0.97, f"Kruskal-Wallis\n$H({k-1})$ = {H:.2f}, {p_text(p_kw, 3)}",
         transform=axB.transAxes, ha="left", va="top", fontsize=8.2, color="#222222")
axB.set_title("B", loc="left", fontsize=11, fontweight="bold", pad=6)

fig.tight_layout(w_pad=1.8)
fig.savefig(HERE / "figure1.png", bbox_inches="tight")
fig.savefig(HERE / "figure1.pdf", bbox_inches="tight")
plt.close(fig)
print("\nSaved figure1.png and figure1.pdf")
print("DONE")
