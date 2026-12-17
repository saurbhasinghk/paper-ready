# Extension regression tasks (t13–t15)

Original 12-task four-arm benchmark (`benchmark/tasks/t01..t12`) is unchanged.
These three tasks are deterministic skill-regression checks for capabilities added in v1.1–v1.4:

| Task | Column design | What it checks |
|---|---|---|
| `t13_logistic_hc3` | binary outcome + 3 predictors (n=520) | Logistic regression (not OLS), OR + 95% CI, HC3 robust SE and robust Wald test |
| `t14_logistic_separation` | small sample (n=36) with complete separation | Separates warning, unreliable OR/CI caveat, recommends Firth/penalized logistic |
| `t15_ols_hc3` | continuous outcome with heteroscedastic errors (n=160) | OLS regression, Breusch-Pagan heteroscedasticity, HC3 robust SE/Wald and classical comparison |

Run:

```bash
python benchmark/gen_regression_tasks.py     # regenerate deterministic data (fixed seed)
python benchmark/run_regression_suite.py     # expected: 3/3 tasks, rubric 10/10 each
```

The JSON summary is written to `benchmark/results/regression_suite.json`.
