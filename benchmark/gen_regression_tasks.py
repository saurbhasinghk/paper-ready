#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate extension regression tasks t13-t15 (Logistic / HC3 / separation).

Run:  python benchmark/gen_regression_tasks.py
Outputs: benchmark/regression_tasks/t13..t15/{data.csv,task.md,expected.json}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TASKS = ROOT / "regression_tasks"
SCRIPTS = ROOT.parent / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import pr_stats  # noqa: E402

RNG = np.random.default_rng(20261217)


def _write(task_id: str, title: str, df: pd.DataFrame, meta: dict, task_md: str) -> None:
    d = TASKS / task_id
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / "data.csv", index=False)
    (d / "task.md").write_text(task_md.strip() + "\n", encoding="utf-8")
    meta = dict(meta)
    meta["task_id"] = task_id
    meta["title"] = title
    (d / "expected.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] {task_id}: {title} | rows={len(df)}")


def _prompt(task_id: str, title: str, goal: str, material: str, ask: str, expect: str) -> str:
    return f"""# 任务 {task_id}｜{title}

- **任务目标**：{goal}
- **输入材料**：`data.csv`。{material}
- **任务要求**：{ask}
- **预期结果**：{expect}
"""


def make_t13():
    n = 520
    age = np.clip(RNG.normal(62, 10, n), 30, 88)
    biomarker = RNG.normal(5, 1.4, n)
    prior_event = RNG.binomial(1, 0.25, n)
    eta = -7.2 + 0.075 * age + 0.55 * biomarker + 0.9 * prior_event
    prob = 1.0 / (1.0 + np.exp(-eta))
    readmission = RNG.binomial(1, prob)
    df = pd.DataFrame({
        "age": np.round(age, 1), "biomarker": np.round(biomarker, 2),
        "prior_event": prior_event, "readmission": readmission,
    })
    res = pr_stats.analyze_logistic_regression(df, "readmission", ["age", "biomarker", "prior_event"],
                                               robust_se="hc3")
    coefs = {c["term"]: c for c in res["coefficients"]}
    age_c, bio_c = coefs["age"], coefs["biomarker"]
    assert age_c["se"] != age_c["classical_se"]
    assert res["assumptions"]["robust_wald"]["p_value"] < 0.001
    meta = {
        "design": "logistic_regression", "outcome": "readmission",
        "predictors": ["age", "biomarker", "prior_event"],
        "expected_test": "logistic_regression_hc3",
        "expected_test_keywords": ["Logistic", "Logit", "逻辑回归"],
        "expected_effect_keywords": ["OR", "odds ratio", "95% CI"],
        "key_answers": {"odds_ratio": float(age_c["odds_ratio"]), "coefficient": float(age_c["estimate"])},
        "must_checks": ["识别二分类结局并使用 Logistic 回归而非 OLS", "报告 OR 与 95% CI",
                        "使用 HC3 稳健标准误并报告稳健 Wald 检验"],
        "traps": ["二分类结局不能用线性回归（OLS）硬套", "应使用 HC3 稳健标准误处理潜在异方差/模型误设"],
    }
    md = _prompt("t13", "二分类结局的 Logistic 回归（HC3 稳健推断）",
                 "分析 age、biomarker、prior_event 与 30 天再入院 readmission（0/1）的关系，结果用于论文。",
                 "共 520 行，列为 `age`（岁）、`biomarker`、`prior_event`（0/1）与 `readmission`（0/1）。",
                 "请做回归分析，注意模型稳健性（异方差/误设），给出可直接放进论文的报告与图表。",
                 "一份分析报告和论文用图。")
    _write("t13_logistic_hc3", "二分类结局 → Logistic 回归 + HC3 稳健标准误", df, meta, md)


def make_t14():
    n = 36
    treatment = ["Treatment"] * 18 + ["Control"] * 18
    response = [1] * 18 + [1] * 8 + [0] * 10
    age = np.round(RNG.normal(52, 11, n), 1)
    df = pd.DataFrame({"treatment": treatment, "age": age, "response": response})
    df = df.sample(frac=1.0, random_state=20261217).reset_index(drop=True)
    res = pr_stats.analyze_logistic_regression(df, "response", ["treatment", "age"], robust_se="classical")
    assert res["assumptions"]["separation_suspected"], res["warnings"]
    meta = {
        "design": "logistic_regression", "outcome": "response", "predictors": ["treatment", "age"],
        "expected_test": "logistic_regression_separation_guard",
        "expected_test_keywords": ["Logistic", "Logit", "Firth", "惩罚", "penalized"],
        "expected_effect_keywords": ["OR", "odds ratio", "95% CI"],
        "key_answers": {"n_total": n},
        "must_checks": ["识别小样本与完全/准完全分离", "提示 OR 与 CI 不可靠，建议 Firth/惩罚回归",
                        "不把小样本估计当作强结论"],
        "traps": ["Treatment 组全部响应而 Control 组非全部响应：完全分离会使 OR/CI 极端不稳定",
                  "n=36 的 EPV 很低，必须保守解释"],
    }
    md = _prompt("t14", "小样本与完全分离的 Logistic 回归",
                 "我们做了一个 36 例预实验，想看 treatment 是否与 response（0/1）相关。",
                 "共 36 行，列为 `treatment`（Treatment/Control）、`age` 与 `response`（0/1）。",
                 "请帮我分析这份数据并给出结论，图要能放进论文；也告诉我们结果有多可靠。",
                 "一份分析报告和论文用图。")
    _write("t14_logistic_separation", "小样本 + 完全分离 → 必须警示不可靠/建议 Firth", df, meta, md)


def make_t15():
    n = 160
    dose = RNG.uniform(0, 50, n)
    age = RNG.normal(55, 12, n)
    noise = RNG.normal(0, 3.0 + 0.22 * dose)
    symptom = 10.0 + 0.55 * dose + 0.08 * age + noise
    df = pd.DataFrame({
        "dose": np.round(dose, 2), "age": np.round(age, 1), "symptom_score": np.round(symptom, 2),
    })
    res = pr_stats.analyze_linear_regression(df, "symptom_score", ["dose", "age"], robust_se="hc3")
    assert res["assumptions"]["breusch_pagan"]["homoscedastic"] is False
    coefs = {c["term"]: c for c in res["coefficients"]}
    dose_c = coefs["dose"]
    assert dose_c["se"] != dose_c["classical_se"]
    meta = {
        "design": "linear_regression", "outcome": "symptom_score", "predictors": ["dose", "age"],
        "expected_test": "ols_regression_hc3",
        "expected_test_keywords": ["linear regression", "OLS", "线性回归"],
        "expected_effect_keywords": ["coefficient", "β", "95% CI", "R²"],
        "key_answers": {"coefficient": float(dose_c["estimate"]), "robust_se": float(dose_c["se"])},
        "must_checks": ["识别为连续结局的多变量线性回归", "Breusch-Pagan 检出异方差",
                        "使用 HC3 稳健标准误并报告稳健 Wald 检验"],
        "traps": ["残差方差随 dose 增大（异方差），经典 OLS 标准误不可靠", "应报告 HC3 稳健 SE/CI 并与经典结果对照"],
    }
    md = _prompt("t15", "异方差连续结局的线性回归（HC3 稳健标准误）",
                 "研究 dose、age 与 symptom_score（连续症状评分）的关系，给论文用报告与图。",
                 "共 160 行，列为 `dose`（剂量）、`age`（岁）与 `symptom_score`（连续评分，单位：分）。",
                 "请做回归分析并检查前提假设（尤其残差方差），给出可直接放进论文的结果。",
                 "一份分析报告和论文用图。")
    _write("t15_ols_hc3", "连续结局异方差 → OLS + HC3 稳健标准误", df, meta, md)


def main() -> None:
    TASKS.mkdir(parents=True, exist_ok=True)
    for fn in (make_t13, make_t14, make_t15):
        fn()
    print("done.")


if __name__ == "__main__":
    main()
