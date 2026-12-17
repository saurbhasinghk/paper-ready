"""Smoke/regression tests for the paper-ready CLI and all 12 benchmark tasks."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import pr_stats  # noqa: E402
import pr_verify  # noqa: E402

TASK_ARGS = {
    "t01_two_group_normal_equal": ["--unit", "分"],
    "t02_two_group_unequal_var": [],
    "t03_two_group_skewed_outliers": [],
    "t04_paired_before_after": [],
    "t05_paired_nonnormal": [],
    "t06_three_group_anova": ["--unit", "kg"],
    "t07_three_group_unequal_var": ["--unit", "ms"],
    "t08_three_group_nonnormal": ["--unit", "s"],
    "t09_correlation_outlier": [],
    "t10_categorical_fisher": [],
    "t11_small_n": ["--unit", "分"],
    "t12_multiple_outcomes": ["--group", "group", "--outcomes", "il6,tnf,crp,bmi,heart_rate"],
}

EXPECTED_TEST = {
    "t01": "Student",
    "t02": "Welch",
    "t03": "Mann-Whitney",
    "t04": "Paired",
    "t05": "Wilcoxon",
    "t06": "One-way ANOVA",
    "t07": "Welch's ANOVA",
    "t08": "Kruskal-Wallis",
    "t09": "Spearman",
    "t10": "Fisher",
    "t11": "t-test",
    "t12": "multi_outcomes",
}


def run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPTS / "paper_ready.py"), *args],
        capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(ROOT),
    )


def test_version_flag():
    proc = run_cli("--version")
    assert proc.returncode == 0
    assert "paper-ready" in (proc.stdout + proc.stderr)


def test_doctor_command(tmp_path: Path):
    proc = run_cli("doctor", "--outdir", str(tmp_path / "doctor"))
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["ok"] is True
    assert any(c["name"] == "outdir_writable" for c in data["checks"])


def test_list_designs_command():
    proc = run_cli("list-designs")
    assert proc.returncode == 0
    for key in ("two_independent", "multi_independent", "two_paired", "paired_long", "correlation",
                "linear_regression", "logistic_regression", "categorical", "multi_outcomes"):
        assert key in proc.stdout


@pytest.mark.parametrize("task_dir", sorted((ROOT / "benchmark" / "tasks").iterdir()), ids=lambda p: p.name)
def test_all_benchmark_tasks(task_dir: Path, tmp_path: Path):
    if not task_dir.is_dir():
        pytest.skip("not a task dir")
    tid = task_dir.name.split("_")[0]
    outdir = tmp_path / tid
    proc = run_cli("analyze", "--data", str(task_dir / "data.csv"), "--outdir", str(outdir),
                   "--no-figures", *TASK_ARGS.get(task_dir.name, []))
    assert proc.returncode == 0, proc.stderr[-1000:]
    result = json.loads((outdir / "results.json").read_text(encoding="utf-8"))
    if tid == "t12":
        assert result["design"]["type"] == "multi_outcomes"
        assert len(result["outcomes"]) == 5
    else:
        assert EXPECTED_TEST[tid] in result["primary_test"]["name"]
    assert result["traceability"]["rate"] == 1.0
    assert (outdir / "report.md").exists()


def test_demo_cli_with_figure_and_traceability(tmp_path: Path):
    outdir = tmp_path / "demo"
    proc = run_cli("analyze", "--data", str(ROOT / "examples" / "demo" / "data.csv"),
                   "--outdir", str(outdir), "--unit", "分", "--title", "Test Demo")
    assert proc.returncode == 0, proc.stderr[-1000:]
    result = json.loads((outdir / "results.json").read_text(encoding="utf-8"))
    assert result["traceability"]["rate"] == 1.0
    assert result["figure"]["audit_summary"]["compliance"] == 1.0
    assert (outdir / "figure1.png").exists()
    assert (outdir / "report.md").exists()
    html = (outdir / "report.html").read_text(encoding="utf-8")
    assert "data:image/png;base64," in html and "<table>" in html and "目录" in html


def test_excel_input_and_missing_values(tmp_path: Path):
    df = pd.read_csv(ROOT / "benchmark" / "tasks" / "t03_two_group_skewed_outliers" / "data.csv")
    df.loc[0, "cortisol"] = None
    path = tmp_path / "input.xlsx"
    df.to_excel(path, index=False)
    outdir = tmp_path / "xlsx_out"
    proc = run_cli("analyze", "--data", str(path), "--outdir", str(outdir), "--design", "two_independent",
                   "--group", "group", "--outcome", "cortisol", "--no-figures")
    assert proc.returncode == 0, proc.stderr[-1000:]
    result = json.loads((outdir / "results.json").read_text(encoding="utf-8"))
    assert result["primary_test"]["name"].startswith("Mann-Whitney")


def test_traceability_rejects_fabricated_number():
    tr = pr_verify.trace_check("Hedges' g = 9.99", {"value": 0.57})
    assert tr["matched"] == 0
    assert "9.99" in tr["unmatched"]


def test_paired_long_format_end_to_end(tmp_path: Path):
    rng = np.random.default_rng(7)
    n = 20
    pre = rng.normal(100, 10, n)
    post = pre - 6 + rng.normal(0, 4, n)
    data = tmp_path / "long.csv"
    pd.DataFrame({"sid": [f"S{i}" for i in range(n)] * 2,
                  "time": ["pre"] * n + ["post"] * n,
                  "y": np.r_[pre, post]}).to_csv(data, index=False)
    outdir = tmp_path / "long_out"
    proc = run_cli("analyze", "--data", str(data), "--subject-col", "sid", "--condition-col", "time",
                   "--outcome", "y", "--unit", "unit", "--outdir", str(outdir))
    assert proc.returncode == 0, proc.stderr[-1000:]
    result = json.loads((outdir / "results.json").read_text(encoding="utf-8"))
    assert result["design"]["type"] == "two_paired"
    assert "Paired" in result["primary_test"]["name"]
    assert result["traceability"]["rate"] == 1.0
    assert result["figure"]["audit_summary"]["compliance"] == 1.0


def test_linear_regression_end_to_end(tmp_path: Path):
    rng = np.random.default_rng(42)
    n = 60
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    y = 2 + 1.5 * x1 - 0.8 * x2 + rng.normal(0, 1, n)
    data = tmp_path / "lr.csv"
    pd.DataFrame({"x1": x1, "x2": x2, "y": y}).to_csv(data, index=False)
    outdir = tmp_path / "lr_out"
    proc = run_cli("analyze", "--data", str(data), "--design", "linear_regression",
                   "--outcome", "y", "--predictors", "x1,x2", "--outdir", str(outdir), "--unit", "unit")
    assert proc.returncode == 0, proc.stderr[-1000:]
    result = json.loads((outdir / "results.json").read_text(encoding="utf-8"))
    assert result["design"]["type"] == "linear_regression"
    assert "OLS linear regression" in result["primary_test"]["name"]
    terms = {c["term"]: c for c in result["coefficients"]}
    assert terms["x1"]["estimate"] > 1.0 and terms["x2"]["estimate"] < -0.3
    assert result["effect_size"]["value"] > 0.4
    assert result["traceability"]["rate"] == 1.0
    assert result["figure"]["audit_summary"]["compliance"] == 1.0


def test_logistic_regression_end_to_end(tmp_path: Path):
    rng = np.random.default_rng(11)
    n = 240
    x1 = rng.normal(0, 1, n)
    sex = rng.choice(["F", "M"], size=n)
    eta = -0.5 + 1.3 * x1 + 0.8 * (sex == "M")
    event = rng.random(n) < 1 / (1 + np.exp(-eta))
    data = tmp_path / "logit.csv"
    pd.DataFrame({"x1": x1, "sex": sex, "event": np.where(event, "yes", "no")}).to_csv(data, index=False)
    outdir = tmp_path / "logit_out"
    proc = run_cli("analyze", "--data", str(data), "--design", "logistic_regression",
                   "--outcome", "event", "--predictors", "x1,sex", "--title", "Logistic Demo",
                   "--outdir", str(outdir))
    assert proc.returncode == 0, proc.stderr[-1000:]
    result = json.loads((outdir / "results.json").read_text(encoding="utf-8"))
    assert result["design"]["type"] == "logistic_regression"
    assert result["design"]["event_level"] == "yes"
    assert result["design"]["encoded_predictors"]["sex"] == {"F": 0.0, "M": 1.0}
    assert "Logistic regression" in result["primary_test"]["name"]
    coefs = {c["term"]: c for c in result["coefficients"]}
    assert coefs["x1"]["odds_ratio"] > 2.0
    assert coefs["sex"]["odds_ratio"] > 1.0
    assert 0.5 <= result["effect_size"]["auc"] <= 1.0
    assert result["traceability"]["rate"] == 1.0
    assert result["figure"]["audit_summary"]["fail"] == 0
    md = (outdir / "report.md").read_text(encoding="utf-8")
    assert "Logistic 回归" in md and "OR" in md and "AUC" in md
    html = (outdir / "report.html").read_text(encoding="utf-8")
    assert "Logistic" in html and "data:image/png;base64," in html


def test_auto_detects_binary_outcome_as_logistic():
    rng = np.random.default_rng(5)
    n = 80
    x = rng.normal(0, 1, n)
    y = (x + rng.normal(0, 0.5, n) > 0).astype(int)
    df = pd.DataFrame({"x": x, "y": y})
    spec = pr_stats.infer_columns_and_design(df, outcome="y", predictors=["x"])
    assert spec["design"] == "logistic_regression"


def test_batch_manifest(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"analyses": [
        {"data": str(ROOT / "benchmark" / "tasks" / "t01_two_group_normal_equal" / "data.csv"),
         "group": "treatment", "outcome": "score", "title": "Batch t01"},
        {"data": str(ROOT / "benchmark" / "tasks" / "t12_multiple_outcomes" / "data.csv"),
         "group": "group", "outcomes": "il6,tnf,crp,bmi,heart_rate", "title": "Batch t12"},
    ]}, ensure_ascii=False), encoding="utf-8")
    outdir = tmp_path / "batch_out"
    proc = run_cli("batch", "--manifest", str(manifest), "--outdir", str(outdir), "--no-figures")
    assert proc.returncode == 0, proc.stderr[-1000:]
    summary = json.loads((outdir / "batch_summary.json").read_text(encoding="utf-8"))
    assert summary["total"] == 2 and summary["failed"] == 0
    assert all(item["ok"] and item["traceability_rate"] == 1.0 for item in summary["items"])
    first_report_path = Path(summary["items"][0]["report"])
    first_report = first_report_path.read_text(encoding="utf-8")
    assert "--group treatment" in first_report and "--outcome score" in first_report
    assert first_report_path.with_name("report.html").exists()


def test_infer_design_requires_explicit_columns_when_ambiguous():
    df = pd.DataFrame({"a": [1, 2, 3], "b": [2, 3, 4], "c": [3, 4, 5]})
    with pytest.raises(ValueError):
        pr_stats.infer_columns_and_design(df)

def test_linear_regression_hc3_robust_se(tmp_path: Path):
    rng = np.random.default_rng(123)
    n = 140
    x = rng.uniform(1, 10, n)
    y = 2.0 + 0.7 * x + rng.normal(0, 0.3 + 0.25 * x, n)
    data = tmp_path / "hetero.csv"
    pd.DataFrame({"x": x, "y": y}).to_csv(data, index=False)
    outdir = tmp_path / "hc3_out"
    proc = run_cli("analyze", "--data", str(data), "--design", "linear_regression",
                   "--outcome", "y", "--predictors", "x", "--robust-se", "hc3",
                   "--outdir", str(outdir), "--unit", "unit", "--title", "HC3 Demo")
    assert proc.returncode == 0, proc.stderr[-1000:]
    result = json.loads((outdir / "results.json").read_text(encoding="utf-8"))
    assert result["assumptions"]["covariance_method"] == "hc3"
    rw = result["assumptions"]["robust_wald"]
    assert rw["df"] == 1 and rw["p_value"] < 0.05
    coef = next(c for c in result["coefficients"] if c["term"] == "x")
    assert coef["se"] > 0 and coef["classical_se"] > 0
    assert coef["se"] != coef["classical_se"]
    assert coef["classical_p_value"] is not None
    assert result["traceability"]["rate"] == 1.0
    assert result["figure"]["audit_summary"]["fail"] == 0
    md = (outdir / "report.md").read_text(encoding="utf-8")
    assert "HC3" in md and "稳健" in md
    assert (outdir / "report.html").exists()
    with pytest.raises(ValueError):
        pr_stats.analyze_linear_regression(pd.DataFrame({"x": x, "y": y}), "y", ["x"], robust_se="hc4")

def test_logistic_regression_hc3_robust_se(tmp_path: Path):
    rng = np.random.default_rng(21)
    n = 320
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    eta = -0.2 + 0.9 * x1 - 0.5 * x2
    y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
    data = tmp_path / "logit_hc3.csv"
    pd.DataFrame({"x1": x1, "x2": x2, "y": y}).to_csv(data, index=False)
    outdir = tmp_path / "logit_hc3_out"
    proc = run_cli("analyze", "--data", str(data), "--design", "logistic_regression",
                   "--outcome", "y", "--predictors", "x1,x2", "--robust-se", "hc3",
                   "--outdir", str(outdir), "--title", "Logistic HC3")
    assert proc.returncode == 0, proc.stderr[-1000:]
    result = json.loads((outdir / "results.json").read_text(encoding="utf-8"))
    assert result["assumptions"]["covariance_method"] == "hc3"
    rw = result["assumptions"]["robust_wald"]
    assert rw["df"] == 2 and rw["p_value"] < 0.05
    coef = next(c for c in result["coefficients"] if c["term"] == "x1")
    assert coef["se"] > 0 and coef["classical_se"] > 0
    assert coef["se"] != coef["classical_se"]
    assert coef["classical_z"] is not None
    assert coef["classical_or_ci_low"] is not None
    assert result["traceability"]["rate"] == 1.0
    assert result["figure"]["audit_summary"]["fail"] == 0
    md = (outdir / "report.md").read_text(encoding="utf-8")
    assert "HC3" in md and "稳健" in md
    assert (outdir / "report.html").exists()
    with pytest.raises(ValueError):
        pr_stats.analyze_logistic_regression(pd.DataFrame({"x": x1, "y": y}), "y", ["x"], robust_se="hc4")

def test_regression_extension_tasks_suite(tmp_path: Path):
    out = tmp_path / "regression_suite.json"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "benchmark" / "run_regression_suite.py"), "--out", str(out)],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert proc.returncode == 0, proc.stdout[-1000:] + proc.stderr[-1000:]
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert summary["total"] == 3 and summary["failed"] == 0
    assert all(item["ok"] and item["score"] == item["max"] for item in summary["tasks"])

def test_robust_se_rejected_for_non_regression_design(tmp_path: Path):
    proc = run_cli("analyze", "--data", str(ROOT / "benchmark" / "tasks" / "t01_two_group_normal_equal" / "data.csv"),
                   "--group", "treatment", "--outcome", "score", "--robust-se", "hc3",
                   "--outdir", str(tmp_path / "bad_robust"), "--no-figures")
    assert proc.returncode != 0
    assert "robust-se" in (proc.stderr + proc.stdout)


def test_paths_are_portable_and_redactable(tmp_path: Path):
    src = tmp_path / "private_user_data.csv"
    pd.read_csv(ROOT / "examples" / "demo" / "data.csv").to_csv(src, index=False)
    outdir = tmp_path / "private_out"
    proc = run_cli("analyze", "--data", str(src), "--outdir", str(outdir), "--unit", "分")
    assert proc.returncode == 0, proc.stderr[-1000:]
    result_text = (outdir / "results.json").read_text(encoding="utf-8")
    result = json.loads(result_text)
    assert result["meta"]["input_file"] == "private_user_data.csv"
    assert result["meta"]["input_file_name"] == "private_user_data.csv"
    assert len(result["meta"]["input_sha256"]) == 64
    assert result["meta"]["input_path_redacted"] is True
    assert str(tmp_path) not in result_text
    md = (outdir / "report.md").read_text(encoding="utf-8")
    assert str(tmp_path) not in md
    assert "--data private_user_data.csv" in md
    assert "路径已脱敏" in md and "SHA-256" in md
    html = (outdir / "report.html").read_text(encoding="utf-8")
    assert str(tmp_path) not in html

    outdir2 = tmp_path / "redacted_out"
    proc = run_cli("analyze", "--data", str(src), "--outdir", str(outdir2), "--unit", "分",
                   "--redact-paths", "--no-figures")
    assert proc.returncode == 0, proc.stderr[-1000:]
    md2 = (outdir2 / "report.md").read_text(encoding="utf-8")
    assert "--redact-paths" in md2
    assert str(tmp_path) not in md2

def test_logistic_event_level_controls_positive_class(tmp_path: Path):
    rng = np.random.default_rng(31)
    n = 160
    x = rng.normal(0, 1, n)
    prob = 1 / (1 + np.exp(-(0.2 + 1.1 * x)))
    y = np.where(rng.random(n) < prob, "good", "bad")
    data = tmp_path / "event.csv"
    pd.DataFrame({"x": x, "y": y}).to_csv(data, index=False)
    outdir = tmp_path / "event_out"
    proc = run_cli("analyze", "--data", str(data), "--design", "logistic_regression",
                   "--outcome", "y", "--predictors", "x", "--event-level", "good",
                   "--outdir", str(outdir), "--title", "Event level demo")
    assert proc.returncode == 0, proc.stderr[-1000:]
    result = json.loads((outdir / "results.json").read_text(encoding="utf-8"))
    assert result["design"]["event_level"] == "good"
    assert result["design"]["events"] == int((y == "good").sum())
    md = (outdir / "report.md").read_text(encoding="utf-8")
    assert "事件水平 = good" in md
    assert result["traceability"]["rate"] == 1.0


def test_regression_complete_case_accounting_and_nonnumeric_guard(tmp_path: Path):
    rng = np.random.default_rng(32)
    n = 40
    x = rng.normal(size=n)
    y = 1.0 + 0.8 * x + rng.normal(0, 0.2, n)
    df = pd.DataFrame({"x": x, "y": y})
    df.loc[[0, 1], "x"] = np.nan
    data = tmp_path / "missing.csv"
    df.to_csv(data, index=False)
    outdir = tmp_path / "missing_out"
    proc = run_cli("analyze", "--data", str(data), "--design", "linear_regression",
                   "--outcome", "y", "--predictors", "x", "--outdir", str(outdir), "--no-figures")
    assert proc.returncode == 0, proc.stderr[-1000:]
    result = json.loads((outdir / "results.json").read_text(encoding="utf-8"))
    assert result["design"]["n_input"] == 40
    assert result["design"]["n_complete"] == 38
    assert result["design"]["n_excluded"] == 2
    assert any("完整案例" in step for step in result["decision_path"])
    assert result["traceability"]["rate"] == 1.0

    bad = pd.DataFrame({"x": [1.0, 2.0, "oops", 4.0], "y": [1.0, 2.0, 3.0, 4.0]})
    with pytest.raises(ValueError, match="非数值"):
        pr_stats.analyze_linear_regression(bad, "y", ["x"])
