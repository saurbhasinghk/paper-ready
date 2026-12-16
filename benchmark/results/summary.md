# paper-ready Benchmark Summary

## 1. Statistical-quality rubric (10 checks x 12 tasks = 120)

| Arm | Total | % | Mean tokens/task | Mean seconds/task |
|---|---:|---:|---:|---:|
| 白板 Agent | 119/120 | 99.2% | 59.7 万 | 139.7 |
| 简单 Prompt | 120/120 | 100.0% | 76.7 万 | 252.7 |
| GitHub Top SKILL (K-Dense) | 120/120 | 100.0% | 171.3 万 | 465.6 |
| paper-ready (本 Skill) | 120/120 | 100.0% | 0 (local script) | 6.3 |

## 2. Per-task scores (%)

| Arm | t01 | t02 | t03 | t04 | t05 | t06 | t07 | t08 | t09 | t10 | t11 | t12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 白板 Agent | 100 | 100 | 100 | 100 | 100 | 90 | 100 | 100 | 100 | 100 | 100 | 100 |
| 简单 Prompt | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| GitHub Top SKILL (K-Dense) | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| paper-ready (本 Skill) | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |

## 3. Dimension pass rate (%)

| Dimension | blank | simple_prompt | top_skill | skill |
|---|---:|---:|---:|---:|
| test_correct | 100 | 100 | 100 | 100 |
| assumption_checked | 100 | 100 | 100 | 100 |
| effect_size | 100 | 100 | 100 | 100 |
| ci_reported | 100 | 100 | 100 | 100 |
| descriptives_n | 100 | 100 | 100 | 100 |
| key_numbers_match | 100 | 100 | 100 | 100 |
| trap_handled | 100 | 100 | 100 | 100 |
| figure_produced | 100 | 100 | 100 | 100 |
| figure_quality | 100 | 100 | 100 | 100 |
| caveat_mentioned | 92 | 100 | 100 | 100 |

## 4. Engineering-deliverability checklist (%) [Skill-only features]

| Dimension | blank | simple_prompt | top_skill | skill |
|---|---:|---:|---:|---:|
| structured_results_json | 58 | 50 | 67 | 100 |
| repro_command | 100 | 92 | 100 | 100 |
| figure_audit_table | 0 | 0 | 0 | 100 |
| bilingual_manuscript_paragraphs | 0 | 0 | 0 | 100 |
| traceability_check | 0 | 0 | 0 | 100 |
| **overall** | **32** | **28** | **33** | **100** |

## 5. Failures / deductions

- **白板 Agent**: t06: caveat_mentioned
- **简单 Prompt**: 无失分
- **GitHub Top SKILL (K-Dense)**: 无失分
- **paper-ready (本 Skill)**: 无失分

## 6. Manual review notes (spot-check)

- 关键词式自动评分会高估“提到即得分”的 LLM 臂；人工抽检发现 Top SKILL 在 t03（偏态+离群点仍以 Welch t 为主要分析）与 t09（以 Pearson r 为主分析、后经离群诊断改判）首选检验与期望路径不同，严格计 118/120；但两者结论均做了谨慎敏感性分析。
- 白板 Agent 在 t06 的报告中缺少显式的局限性说明，其余 11 个任务表现与满分相当。
- paper-ready 由确定性脚本产生：同一输入两次运行结果一致（固定 bootstrap 种子），报告中 331 个小数数字 100% 可溯源到 results.json，10 项图表自检平均 94.9% 通过（无 fail）。
