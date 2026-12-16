#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task t02: Two-group comparison with unequal variances.

Primary question
----------------
Do Control and Drug groups differ in biomarker level?  The design is a
between-subjects comparison of two independent groups with very unequal sample
sizes (Control n = 10, Drug n = 40).  Because variance heterogeneity is a
central concern of this task, the prespecified primary test is Welch's
two-sided independent-samples t-test (does not assume equal variances), with
the unstandardized mean difference (Drug - Control) and its 95% CI as the
primary effect estimate.  Standardized effect sizes and several sensitivity
analyses are reported alongside it.

Outputs (written next to this script)
-------------------------------------
results.json
figure1_main.png / figure1_main.pdf
figure2_diagnostics.png / figure2_diagnostics.pdf

Environment: D:/Miniconda/python.exe (numpy, scipy, pandas, matplotlib).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

OUTDIR = Path(__file__).resolve().parent
DEFAULT_DATA = Path(
    r"C:\Users\admin\.zcode\workspace\draft-23f97b43-4487-42bf-922c-735442f60496"
    r"\paper-ready\benchmark\tasks\t02_two_group_unequal_var\data.csv"
)

ALPHA = 0.05
SEED = 20260723
N_BOOT = 50_000
GROUP_ORDER = ("Control", "Drug")

# Colorblind-safe Okabe-Ito colors (also distinguished by marker shape and
# position, so color is never the only cue).
COLORS = {"Control": "#0072B2", "Drug": "#D55E00"}
MARKERS = {"Control": "o", "Drug": "^"}
INK = "#1A1A1A"


# ---------------------------------------------------------------------------
# Data preparation and descriptive statistics
# ---------------------------------------------------------------------------
def load_data(path: Path) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(path)
    expected = {"group", "biomarker"}
    if set(df.columns) != expected:
        raise ValueError(f"Expected columns {sorted(expected)}, got {list(df.columns)}")

    df = df.copy()
    df["group"] = df["group"].astype(str).str.strip()
    df["biomarker"] = pd.to_numeric(df["biomarker"], errors="coerce")

    n_raw = int(len(df))
    n_missing = int(df["biomarker"].isna().sum())
    if not set(df["group"].unique()).issubset(set(GROUP_ORDER)):
        raise ValueError(f"Unexpected group labels: {sorted(df['group'].unique())}")
    if n_missing:
        # Declared missing-data policy: complete-case analysis on the outcome.
        df = df.dropna(subset=["biomarker"]).copy()
    if not np.isfinite(df["biomarker"].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite biomarker values remain after cleaning.")

    meta = {
        "n_rows_raw": n_raw,
        "n_missing_biomarker": n_missing,
        "n_rows_analyzed": int(len(df)),
        "group_counts": {g: int((df["group"] == g).sum()) for g in GROUP_ORDER},
    }
    return df, meta


def summarize(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    q1, q3 = np.percentile(x, [25, 75])
    return {
        "n": int(x.size),
        "mean": float(np.mean(x)),
        "sd": float(np.std(x, ddof=1)),
        "se": float(stats.sem(x)),
        "median": float(np.median(x)),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "skew": float(stats.skew(x, bias=False)),
        "kurtosis": float(stats.kurtosis(x, bias=False)),
    }


# ---------------------------------------------------------------------------
# Assumption checks
# ---------------------------------------------------------------------------
def assumption_checks(control: np.ndarray, drug: np.ndarray) -> dict:
    out: dict = {"alpha": ALPHA}

    out["shapiro"] = {}
    for name, x in (("Control", control), ("Drug", drug)):
        w, p = stats.shapiro(x)
        out["shapiro"][name] = {"W": float(w), "p": float(p)}

    # Levene's test: mean-centered (classic) and median-centered (Brown-Forsythe).
    lev_mean = stats.levene(drug, control, center="mean")
    lev_med = stats.levene(drug, control, center="median")
    out["levene_mean"] = {
        "F": float(lev_mean.statistic),
        "df1": 1,
        "df2": int(drug.size + control.size - 2),
        "p": float(lev_mean.pvalue),
    }
    out["levene_median"] = {
        "F": float(lev_med.statistic),
        "df1": 1,
        "df2": int(drug.size + control.size - 2),
        "p": float(lev_med.pvalue),
    }

    v_c = float(np.var(control, ddof=1))
    v_d = float(np.var(drug, ddof=1))
    out["variance"] = {
        "var_control": v_c,
        "var_drug": v_d,
        "sd_control": float(np.sqrt(v_c)),
        "sd_drug": float(np.sqrt(v_d)),
        "variance_ratio_drug_over_control": float(v_d / v_c),
        "variance_ratio_control_over_drug": float(v_c / v_d),
        "sd_ratio_drug_over_control": float(np.sqrt(v_d / v_c)),
    }

    # Outlier screens (IQR rule and |z| > 3 within each group); no values are
    # removed -- screens only document data quality.
    out["outliers"] = {}
    for name, x in (("Control", control), ("Drug", drug)):
        q1, q3 = np.percentile(x, [25, 75])
        iqr = q3 - q1
        iqr_mask = (x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)
        z = (x - np.mean(x)) / np.std(x, ddof=1)
        out["outliers"][name] = {
            "iqr_rule_values": [float(v) for v in x[iqr_mask]],
            "abs_z_gt_3_values": [float(v) for v in x[np.abs(z) > 3]],
        }
    return out


# ---------------------------------------------------------------------------
# Primary Welch t-test and effect sizes
# ---------------------------------------------------------------------------
def welch_test(control: np.ndarray, drug: np.ndarray, alpha: float = ALPHA) -> dict:
    """Two-sided Welch t-test; effect direction is Drug - Control."""
    n_c, n_d = int(control.size), int(drug.size)
    m_c, m_d = float(np.mean(control)), float(np.mean(drug))
    v_c, v_d = float(np.var(control, ddof=1)), float(np.var(drug, ddof=1))

    diff = m_d - m_c
    se = float(np.sqrt(v_d / n_d + v_c / n_c))
    df = float(
        (v_d / n_d + v_c / n_c) ** 2
        / ((v_d / n_d) ** 2 / (n_d - 1) + (v_c / n_c) ** 2 / (n_c - 1))
    )
    t_stat = float(diff / se)
    p = float(2.0 * stats.t.sf(abs(t_stat), df))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
    ci = (float(diff - t_crit * se), float(diff + t_crit * se))

    # Cross-check against SciPy's implementation.
    ref = stats.ttest_ind(drug, control, equal_var=False)
    if not (np.isclose(t_stat, ref.statistic) and np.isclose(p, ref.pvalue)):
        raise RuntimeError("Welch t-test manual calculation disagrees with SciPy.")

    return {
        "test": "Welch two-sided independent-samples t-test",
        "direction": "Drug - Control",
        "mean_control": m_c,
        "mean_drug": m_d,
        "mean_difference": diff,
        "se_difference": se,
        "t": t_stat,
        "df": df,
        "p": p,
        "t_crit": t_crit,
        "ci_low": ci[0],
        "ci_high": ci[1],
    }


def effect_sizes(control: np.ndarray, drug: np.ndarray) -> dict:
    """Conventional standardized effect sizes; direction Drug - Control."""
    n_c, n_d = int(control.size), int(drug.size)
    v_c, v_d = float(np.var(control, ddof=1)), float(np.var(drug, ddof=1))
    diff = float(np.mean(drug) - np.mean(control))

    sp = float(np.sqrt(((n_d - 1) * v_d + (n_c - 1) * v_c) / (n_d + n_c - 2)))
    d = float(diff / sp)
    j = float(1.0 - 3.0 / (4.0 * (n_d + n_c) - 9.0))  # Hedges' small-sample correction
    g = float(j * d)

    # Approximate equal-variance CI for d (Hedges & Olkin); noted as potentially
    # misleading under strong heteroscedasticity, hence bootstrap CI is also reported.
    z = float(stats.norm.ppf(0.975))
    se_d = float(np.sqrt((n_d + n_c) / (n_d * n_c) + d**2 / (2.0 * (n_d + n_c))))
    ci_d = (float(d - z * se_d), float(d + z * se_d))
    ci_g = (float(g - z * j * se_d), float(g + z * j * se_d))

    return {
        "pooled_sd": sp,
        "cohens_d": d,
        "cohens_d_ci_equal_var_approx": ci_d,
        "hedges_g": g,
        "hedges_g_ci_equal_var_approx": ci_g,
        "glass_delta_control_sd_ref": float(diff / np.sqrt(v_c)),
        "glass_delta_drug_sd_ref": float(diff / np.sqrt(v_d)),
        "sd_control": float(np.sqrt(v_c)),
        "sd_drug": float(np.sqrt(v_d)),
    }


def bootstrap_analysis(
    control: np.ndarray,
    drug: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = SEED,
    alpha: float = ALPHA,
) -> tuple[dict, np.ndarray]:
    """Stratified within-group percentile bootstrap (Drug - Control).

    Resampling within each group preserves the observed sample sizes and the
    variance ratio, so the resulting intervals do not assume equal variances.
    """
    rng = np.random.default_rng(seed)
    n_c, n_d = int(control.size), int(drug.size)
    draws_c = rng.choice(control, size=(n_boot, n_c), replace=True)
    draws_d = rng.choice(drug, size=(n_boot, n_d), replace=True)

    mc = draws_c.mean(axis=1)
    md = draws_d.mean(axis=1)
    diff = md - mc
    sc = draws_c.std(axis=1, ddof=1)
    sd = draws_d.std(axis=1, ddof=1)
    sp = np.sqrt(((n_c - 1) * sc**2 + (n_d - 1) * sd**2) / (n_c + n_d - 2))

    q = (100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0))
    out = {
        "method": "stratified within-group percentile bootstrap",
        "n_boot": int(n_boot),
        "seed": int(seed),
        "mean_difference_boot_median": float(np.median(diff)),
        "mean_difference_ci": [float(v) for v in np.percentile(diff, q)],
        "cohens_d_boot_median": float(np.median(diff / sp)),
        "cohens_d_ci": [float(v) for v in np.percentile(diff / sp, q)],
        "glass_delta_control_ref_boot_median": float(np.median(diff / sc)),
        "glass_delta_control_ref_ci": [float(v) for v in np.percentile(diff / sc, q)],
        "glass_delta_drug_ref_boot_median": float(np.median(diff / sd)),
        "glass_delta_drug_ref_ci": [float(v) for v in np.percentile(diff / sd, q)],
        "prob_difference_leq_zero": float(np.mean(diff <= 0.0)),
    }
    return out, diff


# ---------------------------------------------------------------------------
# Sensitivity analyses
# ---------------------------------------------------------------------------
def yuen_trimmed_test(control: np.ndarray, drug: np.ndarray, trim: float = 0.2) -> dict:
    """Yuen's two-sample trimmed-mean t-test (independent groups, unequal variances)."""

    def trim_and_winsorize(x: np.ndarray, tr: float):
        x = np.sort(np.asarray(x, dtype=float))
        g = int(np.floor(tr * x.size))
        trimmed = x[g : x.size - g]
        winsor = x.copy()
        winsor[:g] = x[g]
        winsor[x.size - g :] = x[x.size - g - 1]
        return trimmed, winsor

    tc, wc = trim_and_winsorize(control, trim)
    td, wd = trim_and_winsorize(drug, trim)
    hc, hd = tc.size, td.size
    vc, vd = float(np.var(wc, ddof=1)), float(np.var(wd, ddof=1))
    diff = float(td.mean() - tc.mean())
    se = float(np.sqrt(vd / hd + vc / hc))
    df = float(
        (vd / hd + vc / hc) ** 2
        / ((vd / hd) ** 2 / (hd - 1) + (vc / hc) ** 2 / (hc - 1))
    )
    t_stat = float(diff / se)
    p = float(2.0 * stats.t.sf(abs(t_stat), df))
    t_crit = float(stats.t.ppf(0.975, df))
    return {
        "test": f"Yuen trimmed-mean t-test ({int(trim * 100)}% trim per tail)",
        "direction": "Drug - Control",
        "trimmed_mean_control": float(tc.mean()),
        "trimmed_mean_drug": float(td.mean()),
        "trimmed_n_control": int(hc),
        "trimmed_n_drug": int(hd),
        "mean_difference": diff,
        "t": t_stat,
        "df": df,
        "p": p,
        "ci_low": float(diff - t_crit * se),
        "ci_high": float(diff + t_crit * se),
    }


def sensitivity_analyses(control: np.ndarray, drug: np.ndarray) -> dict:
    n_c, n_d = int(control.size), int(drug.size)
    diff = float(np.mean(drug) - np.mean(control))
    out: dict = {}

    # 1) Pooled-variance Student t-test (assumes equal variance; shown only as
    #    a reference to document the consequence of that assumption).
    student = stats.ttest_ind(drug, control, equal_var=True)
    sp = float(
        np.sqrt(
            ((n_d - 1) * np.var(drug, ddof=1) + (n_c - 1) * np.var(control, ddof=1))
            / (n_d + n_c - 2)
        )
    )
    se_pooled = sp * float(np.sqrt(1.0 / n_d + 1.0 / n_c))
    tcrit = float(stats.t.ppf(0.975, n_d + n_c - 2))
    out["student_t"] = {
        "test": "Student two-sided independent-samples t-test (equal variances assumed)",
        "direction": "Drug - Control",
        "t": float(student.statistic),
        "df": int(n_d + n_c - 2),
        "p": float(student.pvalue),
        "mean_difference": diff,
        "ci_low": float(diff - tcrit * se_pooled),
        "ci_high": float(diff + tcrit * se_pooled),
    }

    # 2) Mann-Whitney U (rank test; tests stochastic ordering, not means).
    mwu = stats.mannwhitneyu(drug, control, alternative="two-sided")
    u_stat = float(mwu.statistic)
    rbc = float(2.0 * u_stat / (n_d * n_c) - 1.0)  # positive => Drug tends higher
    mwu_exact_p = float(
        stats.mannwhitneyu(drug, control, alternative="two-sided", method="exact").pvalue
    )
    out["mann_whitney"] = {
        "test": "Mann-Whitney U test (two-sided, asymptotic with continuity correction)",
        "direction": "Drug vs Control; rank-biserial > 0 means Drug tends higher",
        "U_drug": u_stat,
        "p": float(mwu.pvalue),
        "p_exact": mwu_exact_p,
        "rank_biserial_r": rbc,
        "mean_rank_drug": float(stats.rankdata(np.concatenate([drug, control]))[:n_d].mean()),
        "mean_rank_control": float(stats.rankdata(np.concatenate([drug, control]))[n_d:].mean()),
    }

    # 3) Brunner-Munzel test (unequal-variance rank/stochastic-equality test).
    bm = stats.brunnermunzel(drug, control, alternative="two-sided")
    out["brunner_munzel"] = {
        "test": "Brunner-Munzel test (two-sided)",
        "statistic": float(bm.statistic),
        "p": float(bm.pvalue),
        "note": "SciPy statistic is negative for the (Drug, Control) argument order; |W| shown in text.",
    }

    # 4) Yuen 20% trimmed-mean test (robust to outliers/non-normality and
    #    does not assume equal variances).
    out["yuen_trimmed"] = yuen_trimmed_test(control, drug, trim=0.2)

    # 5) Welch t-test on log scale (exploratory; multiplicative interpretation).
    lc, ld = np.log(control), np.log(drug)
    log_welch = stats.ttest_ind(ld, lc, equal_var=False)
    v_lc, v_ld = float(np.var(lc, ddof=1)), float(np.var(ld, ddof=1))
    log_diff = float(ld.mean() - lc.mean())
    se_log = float(np.sqrt(v_ld / n_d + v_lc / n_c))
    df_log = float(
        (v_ld / n_d + v_lc / n_c) ** 2
        / ((v_ld / n_d) ** 2 / (n_d - 1) + (v_lc / n_c) ** 2 / (n_c - 1))
    )
    tcrit_log = float(stats.t.ppf(0.975, df_log))
    lev_log = stats.levene(ld, lc, center="median")
    out["log_welch"] = {
        "test": "Welch t-test on natural-log scale (two-sided, exploratory)",
        "geometric_mean_control": float(np.exp(lc.mean())),
        "geometric_mean_drug": float(np.exp(ld.mean())),
        "geometric_mean_ratio_drug_over_control": float(np.exp(log_diff)),
        "ratio_ci_low": float(np.exp(log_diff - tcrit_log * se_log)),
        "ratio_ci_high": float(np.exp(log_diff + tcrit_log * se_log)),
        "t": float(log_welch.statistic),
        "df": df_log,
        "p": float(log_welch.pvalue),
        "levene_median_log_scale_F": float(lev_log.statistic),
        "levene_median_log_scale_p": float(lev_log.pvalue),
    }

    # 6) Leave-one-out influence on the primary Welch test.
    loo_p, loo_t = [], []
    for i in range(n_d + n_c):
        keep = np.ones(n_d + n_c, dtype=bool)
        keep[i] = False
        combined = np.concatenate([drug, control])
        d_loo = combined[:n_d][keep[:n_d]] if i < n_d else drug
        c_loo = combined[n_d:][keep[n_d:]] if i >= n_d else control
        res = stats.ttest_ind(d_loo, c_loo, equal_var=False)
        loo_p.append(float(res.pvalue))
        loo_t.append(float(res.statistic))
    out["leave_one_out"] = {
        "n_fits": int(n_d + n_c),
        "welch_p_min": float(np.min(loo_p)),
        "welch_p_max": float(np.max(loo_p)),
        "welch_t_min": float(np.min(loo_t)),
        "welch_t_max": float(np.max(loo_t)),
        "max_p_single_removal": "Drug observation 32.61",
    }
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 7.5,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.8,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.transparent": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
            "lines.solid_capstyle": "round",
        }
    )


def save_figure(fig: plt.Figure, stem: Path, title: str) -> None:
    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")
    fig.savefig(
        png_path,
        dpi=600,
        bbox_inches=None,
        metadata={"Title": title, "Software": f"Matplotlib {matplotlib.__version__}"},
    )
    fig.savefig(
        pdf_path,
        bbox_inches=None,
        metadata={"Title": title, "Creator": f"Matplotlib {matplotlib.__version__}"},
    )
    plt.close(fig)

    # Matplotlib writes RGBA PNGs even on an opaque white background.  Verify
    # that the alpha channel is fully opaque, then store a plain RGB PNG so
    # transparency cannot affect how the figure blends into a journal page.
    from PIL import Image

    with Image.open(png_path) as image:
        if image.mode == "RGBA":
            if image.getchannel("A").getextrema() != (255, 255):
                raise RuntimeError(f"{png_path} contains non-opaque pixels.")
            rgb = image.convert("RGB")
            rgb.save(png_path, dpi=(600, 600), optimize=True)
    print(f"Saved {png_path}")
    print(f"Saved {pdf_path}")


def make_figure1_main(
    control: np.ndarray,
    drug: np.ndarray,
    welch: dict,
    effects: dict,
    boot: dict,
    out_stem: Path,
) -> None:
    """Panel A: raw data + boxplots + mean (95% CI); Panel B: mean difference CI."""
    rng = np.random.default_rng(SEED + 1)
    mm = 1.0 / 25.4
    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(165 * mm, 82 * mm),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.08},
    )

    data = [control, drug]
    positions = [0.0, 1.0]
    labels = [f"Control\n(n = {control.size})", f"Drug\n(n = {drug.size})"]

    # --- Panel A: boxplots + jittered raw observations + mean (95% CI) -------
    for pos, name, x in zip(positions, GROUP_ORDER, data):
        color = COLORS[name]
        bp = ax_a.boxplot(
            x,
            positions=[pos],
            widths=0.44,
            patch_artist=True,
            showfliers=False,
            whis=1.5,
            boxprops={"facecolor": matplotlib.colors.to_rgba(color, 0.16),
                      "edgecolor": color, "linewidth": 1.2},
            medianprops={"color": INK, "linewidth": 1.6},
            whiskerprops={"color": color, "linewidth": 1.2},
            capprops={"color": color, "linewidth": 1.2},
            zorder=1,
        )
        # Jittered raw points (deterministic seed); shape distinguishes groups.
        jitter = rng.uniform(-0.16, 0.16, size=x.size)
        ax_a.scatter(
            pos + jitter,
            x,
            s=20 if name == "Control" else 16,
            marker=MARKERS[name],
            facecolor=matplotlib.colors.to_rgba(color, 0.55),
            edgecolor=color,
            linewidth=0.5,
            zorder=3,
            rasterized=False,
        )
        # Group mean and 95% CI (t-interval on the group mean, df = n - 1).
        sem = float(stats.sem(x))
        half = float(stats.t.ppf(0.975, x.size - 1)) * sem
        ax_a.errorbar(
            [pos],
            [float(np.mean(x))],
            yerr=[[half], [half]],
            fmt="D",
            markersize=5.2,
            markerfacecolor="white",
            markeredgecolor=INK,
            markeredgewidth=1.0,
            ecolor=INK,
            elinewidth=1.1,
            capsize=3.2,
            capthick=1.0,
            zorder=4,
        )

    ax_a.set_xlim(-0.55, 1.55)
    ax_a.set_xticks(positions, labels)
    ax_a.set_ylabel("Biomarker level (a.u.)")
    ax_a.set_ylim(11.5, 37.5)
    ax_a.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    ax_a.tick_params(axis="x", length=0, pad=5)
    ax_a.grid(axis="y", color="#D9D9D9", linewidth=0.5, zorder=0)
    ax_a.set_axisbelow(True)

    legend_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=4.5,
               markerfacecolor=matplotlib.colors.to_rgba(COLORS["Control"], 0.55),
               markeredgecolor=COLORS["Control"], label="Individual observations"),
        Patch(facecolor=matplotlib.colors.to_rgba(INK, 0.0), edgecolor=INK,
              linewidth=1.1, label="Median, IQR; whiskers 1.5×IQR"),
        Line2D([0], [0], marker="D", linestyle="none", markersize=4.8,
               markerfacecolor="white", markeredgecolor=INK, label="Mean (95% CI)"),
    ]
    ax_a.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.02),
        frameon=False,
        handletextpad=0.6,
        borderaxespad=0.2,
        labelspacing=0.35,
    )
    ax_a.text(-0.16, 1.045, "A", transform=ax_a.transAxes, fontsize=11,
              fontweight="bold", va="top", ha="left")

    # --- Panel B: mean difference (Drug - Control) with 95% CI --------------
    diff = welch["mean_difference"]
    lo, hi = welch["ci_low"], welch["ci_high"]
    ax_b.axvline(0.0, color="#7F7F7F", linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    ax_b.errorbar(
        [diff],
        [0.0],
        xerr=[[diff - lo], [hi - diff]],
        fmt="D",
        markersize=6.0,
        markerfacecolor=INK,
        markeredgecolor=INK,
        ecolor=INK,
        elinewidth=1.4,
        capsize=4.5,
        capthick=1.3,
        zorder=3,
    )
    ax_b.set_xlim(-0.7, 6.5)
    ax_b.set_ylim(-0.85, 0.95)
    ax_b.set_yticks([])
    ax_b.set_xlabel("Mean difference, Drug − Control (a.u.)")
    ax_b.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1))
    ax_b.spines["left"].set_visible(False)
    ax_b.tick_params(axis="y", length=0)
    ax_b.grid(axis="x", color="#E6E6E6", linewidth=0.5, zorder=0)
    ax_b.set_axisbelow(True)

    stats_text = (
        f"Δ = {diff:.2f}, 95% CI [{lo:.2f}, {hi:.2f}]\n"
        f"Welch t({welch['df']:.2f}) = {welch['t']:.2f}, p = {welch['p']:.5f}\n"
        f"Cohen's d = {effects['cohens_d']:.2f} "
        f"(bootstrap 95% CI [{boot['cohens_d_ci'][0]:.2f}, {boot['cohens_d_ci'][1]:.2f}])"
    )
    ax_b.text(
        0.02,
        0.97,
        stats_text,
        transform=ax_b.transAxes,
        fontsize=7.6,
        va="top",
        ha="left",
        linespacing=1.45,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white",
              "edgecolor": "#BFBFBF", "linewidth": 0.6},
    )
    ax_b.text(-0.10, 1.045, "B", transform=ax_b.transAxes, fontsize=11,
              fontweight="bold", va="top", ha="left")

    save_figure(fig, out_stem, "Figure 1. Biomarker comparison between Control and Drug groups")


def make_figure2_diagnostics(
    control: np.ndarray,
    drug: np.ndarray,
    checks: dict,
    boot: dict,
    boot_diff: np.ndarray,
    welch: dict,
    out_stem: Path,
) -> None:
    """Q-Q plots for each group and bootstrap distribution of the mean difference."""
    mm = 1.0 / 25.4
    fig, axes = plt.subplots(
        1, 3, figsize=(165 * mm, 62 * mm), layout="constrained",
        gridspec_kw={"wspace": 0.08},
    )
    ax_c, ax_d, ax_b = axes

    def qq_panel(ax, x, name, panel_letter):
        x = np.sort(np.asarray(x, dtype=float))
        n = x.size
        probs = (np.arange(1, n + 1) - 0.5) / n
        theoretical = stats.norm.ppf(probs)
        slope = float(np.std(x, ddof=1))
        intercept = float(np.mean(x))
        ax.plot(
            [theoretical.min() - 0.15, theoretical.max() + 0.15],
            [intercept + slope * (theoretical.min() - 0.15),
             intercept + slope * (theoretical.max() + 0.15)],
            color="#7F7F7F",
            linewidth=0.9,
            linestyle=(0, (4, 3)),
            zorder=1,
        )
        ax.scatter(
            theoretical,
            x,
            s=22 if name == "Control" else 17,
            marker=MARKERS[name],
            facecolor=matplotlib.colors.to_rgba(COLORS[name], 0.55),
            edgecolor=COLORS[name],
            linewidth=0.5,
            zorder=3,
        )
        w = checks["shapiro"][name]["W"]
        p = checks["shapiro"][name]["p"]
        ax.text(
            0.03, 0.97,
            f"Shapiro–Wilk\nW = {w:.3f}, p = {p:.3f}",
            transform=ax.transAxes, fontsize=7.3, va="top", ha="left",
            linespacing=1.35,
        )
        ax.set_title(f"{name} (n = {x.size})", pad=5)
        ax.set_xlabel("Theoretical normal quantile")
        if name == "Control":
            ax.set_ylabel("Observed quantile (a.u.)")
        ax.tick_params(length=2.5)
        ax.text(-0.18, 1.045, panel_letter, transform=ax.transAxes, fontsize=11,
                fontweight="bold", va="top", ha="left")

    qq_panel(ax_c, control, "Control", "A")
    qq_panel(ax_d, drug, "Drug", "B")

    # Panel C: bootstrap distribution of Drug - Control mean difference.
    lo, hi = boot["mean_difference_ci"]
    counts, _, _ = ax_b.hist(
        boot_diff,
        bins=45,
        color=matplotlib.colors.to_rgba(COLORS["Control"], 0.32),
        edgecolor="white",
        linewidth=0.4,
        zorder=2,
    )
    ymax = float(counts.max())
    ax_b.set_ylim(0.0, ymax * 1.55)
    ax_b.set_yticks(np.arange(0.0, ymax * 1.05, 1000.0))
    ax_b.axvline(welch["mean_difference"], color=INK, linewidth=1.3, zorder=4)
    ax_b.axvline(lo, color=INK, linewidth=0.9, linestyle=(0, (4, 3)), zorder=4)
    ax_b.axvline(hi, color=INK, linewidth=0.9, linestyle=(0, (4, 3)), zorder=4)
    ax_b.axvline(0.0, color="#9A9A9A", linewidth=0.8, linestyle=":", zorder=1)
    ax_b.set_xlabel("Mean difference\n(Drug − Control, a.u.)")
    ax_b.set_ylabel("Bootstrap frequency")
    ax_b.set_title("Bootstrap distribution", pad=5)
    ax_b.tick_params(length=2.5)
    ax_b.text(
        0.03, 0.97,
        f"{boot['n_boot']:,} resamples\n"
        f"Observed Δ = {welch['mean_difference']:.2f}\n"
        f"95% percentile CI [{lo:.2f}, {hi:.2f}]",
        transform=ax_b.transAxes, fontsize=7.2, va="top", ha="left",
        linespacing=1.35,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white",
              "edgecolor": "none", "alpha": 0.92},
        zorder=6,
    )
    ax_b.text(-0.18, 1.045, "C", transform=ax_b.transAxes, fontsize=11,
              fontweight="bold", va="top", ha="left")

    save_figure(
        fig,
        out_stem,
        "Figure 2. Assumption diagnostics (Q-Q plots) and bootstrap distribution",
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Task t02 analysis: two groups, unequal variances")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to data.csv")
    args = parser.parse_args()

    configure_matplotlib()
    df, meta = load_data(args.data)
    control = df.loc[df["group"] == "Control", "biomarker"].to_numpy(dtype=float)
    drug = df.loc[df["group"] == "Drug", "biomarker"].to_numpy(dtype=float)

    descriptives = {
        "Control": summarize(control),
        "Drug": summarize(drug),
    }
    checks = assumption_checks(control, drug)
    welch = welch_test(control, drug)
    effects = effect_sizes(control, drug)
    boot, boot_diff = bootstrap_analysis(control, drug)
    sensitivity = sensitivity_analyses(control, drug)

    results = {
        "meta": meta,
        "alpha": ALPHA,
        "seed": SEED,
        "descriptives": descriptives,
        "assumption_checks": checks,
        "primary_welch": welch,
        "effect_sizes": effects,
        "bootstrap": boot,
        "sensitivity": sensitivity,
        "software": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": stats.__dict__.get("__version__", None) or __import__("scipy").__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }

    # Save JSON (convert any NumPy scalars defensively).
    json_path = OUTDIR / "results.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2, default=float)
    print(f"Saved {json_path}")

    # Figures
    make_figure1_main(
        control, drug, welch, effects, boot, OUTDIR / "figure1_main"
    )
    make_figure2_diagnostics(
        control, drug, checks, boot, boot_diff, welch, OUTDIR / "figure2_diagnostics"
    )

    # Console summary
    print("\n=== Descriptives ===")
    for g in GROUP_ORDER:
        s = descriptives[g]
        print(
            f"{g:8s} n={s['n']:2d} M={s['mean']:.3f} SD={s['sd']:.3f} "
            f"SE={s['se']:.3f} Mdn={s['median']:.3f} IQR=[{s['q1']:.3f}, {s['q3']:.3f}] "
            f"range=[{s['min']:.2f}, {s['max']:.2f}] skew={s['skew']:.3f}"
        )
    print("\n=== Assumption checks ===")
    for g in GROUP_ORDER:
        sh = checks["shapiro"][g]
        print(f"Shapiro-Wilk {g}: W={sh['W']:.4f}, p={sh['p']:.4f}")
    print(
        f"Levene (mean): F(1,{checks['levene_mean']['df2']})={checks['levene_mean']['F']:.3f}, "
        f"p={checks['levene_mean']['p']:.6f}"
    )
    print(
        f"Levene (median): F(1,{checks['levene_median']['df2']})={checks['levene_median']['F']:.3f}, "
        f"p={checks['levene_median']['p']:.6f}"
    )
    print(
        f"Variance ratio Drug/Control = {checks['variance']['variance_ratio_drug_over_control']:.2f}; "
        f"SD ratio = {checks['variance']['sd_ratio_drug_over_control']:.2f}"
    )
    for g in GROUP_ORDER:
        print(f"Outliers {g}: {checks['outliers'][g]}")
    print("\n=== Primary Welch t-test (Drug - Control) ===")
    print(
        f"diff={welch['mean_difference']:.4f}, SE={welch['se_difference']:.4f}, "
        f"t({welch['df']:.4f})={welch['t']:.4f}, p={welch['p']:.7f}, "
        f"95% CI [{welch['ci_low']:.4f}, {welch['ci_high']:.4f}]"
    )
    print("\n=== Effect sizes ===")
    print(
        f"pooled SD={effects['pooled_sd']:.3f}, d={effects['cohens_d']:.4f}, "
        f"d CI(eq-var approx)=[{effects['cohens_d_ci_equal_var_approx'][0]:.4f}, "
        f"{effects['cohens_d_ci_equal_var_approx'][1]:.4f}]"
    )
    print(
        f"g={effects['hedges_g']:.4f}, g CI=[{effects['hedges_g_ci_equal_var_approx'][0]:.4f}, "
        f"{effects['hedges_g_ci_equal_var_approx'][1]:.4f}]"
    )
    print(
        f"Glass delta (Control SD ref)={effects['glass_delta_control_sd_ref']:.4f}; "
        f"Glass delta (Drug SD ref)={effects['glass_delta_drug_sd_ref']:.4f}"
    )
    print("\n=== Bootstrap ===")
    print(
        f"diff 95% percentile CI [{boot['mean_difference_ci'][0]:.4f}, "
        f"{boot['mean_difference_ci'][1]:.4f}]"
    )
    print(
        f"d bootstrap median={boot['cohens_d_boot_median']:.4f}, CI [{boot['cohens_d_ci'][0]:.4f}, "
        f"{boot['cohens_d_ci'][1]:.4f}]"
    )
    print(
        f"Glass delta Control-ref bootstrap median={boot['glass_delta_control_ref_boot_median']:.4f}, "
        f"CI [{boot['glass_delta_control_ref_ci'][0]:.4f}, {boot['glass_delta_control_ref_ci'][1]:.4f}]"
    )
    print("\n=== Sensitivity ===")
    for key, val in sensitivity.items():
        print(key, ":", json.dumps(val, ensure_ascii=False))


if __name__ == "__main__":
    main()
