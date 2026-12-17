## [1.5.0] - 2026-12-17

### Added
- Logistic `--event-level` / positive-class selection; report clearly states the event level.
- Complete-case accounting for OLS/Logistic (`n_input`, `n_complete`, `n_excluded`) in results, decision path, caveats and manuscript text.
- Input metadata now includes `input_file_name`, `input_sha256`, `input_path_redacted` and a reproduction note when paths are sanitized.

### Fixed
- Linear regression now rejects non-numeric predictor/outcome content instead of silently coercing/dropping rows.
- Portable path fallback also handles relative paths that resolve outside cwd.

### Tests
- 31 tests passing locally and in GitHub Actions CI.

## [1.4.1] - 2026-12-17

### Fixed
- `--robust-se hc3` now errors clearly when used with non-regression designs instead of being silently ignored.
- Reports/results no longer store machine-specific absolute paths by default: paths inside cwd are relative, external paths use basename; new `--redact-paths` keeps only filenames. Figure file paths in results are portable too and HTML embeds still resolve.

### Tests
- Added robust-se rejection and portable/redacted path tests (29 tests total).

## [1.4.0] - 2026-12-17

### Added
- Extension regression tasks t13–t15 (`benchmark/regression_tasks/`): Logistic + HC3, small-sample complete separation guard, and heteroscedastic OLS + HC3.
- `benchmark/gen_regression_tasks.py` deterministic generator and `benchmark/run_regression_suite.py` runner with rubric + contract checks (3/3 tasks, 10/10 each).
- `score.py` keyword/trap configs and numeric targets (`coefficient`, `robust_se`) for regression tasks.

### Tests
- 27 tests passing locally and in GitHub Actions CI.

## [1.3.0] - 2026-12-17

### Added
- HC3 heteroscedasticity-robust standard errors for binary logistic regression (`--robust-se hc3`): robust SE/z/p/OR 95% CI, robust Wald chi-square test, classical MLE inference preserved in `classical_*` coefficient fields, report/HTML/figure captions updated.

### Fixed
- Logistic HC3 sandwich covariance matrix shape (validated against heteroscedastic binary simulation).

### Tests
- 26 tests passing locally and in GitHub Actions CI.

## [1.2.0] - 2026-12-17

### Added
- HC3 heteroscedasticity-robust standard errors for OLS linear regression (`--robust-se hc3`): robust SE/t/p/CI, robust Wald chi-square test, classical OLS inference preserved in `classical_*` coefficient fields, and report/figure captions.
- Figure audit now ignores out-of-range tick labels when checking text overlap.

### Fixed
- Batch manifest reproducibility command includes `--robust-se` when set; README/SKILL/CHANGELOG synced.

### Tests
- 25 tests passing locally and in GitHub Actions CI.

## [1.1.0] - 2026-12-17

### Added
- Binary logistic regression (`--design logistic_regression --outcome Y --predictors X1,X2`): likelihood-ratio test, OR with 95% CI, McFadden pseudo-R², AUC, Brier score, VIF/EPV/separation diagnostics, forest figure and bilingual manuscript paragraphs.
- Standalone offline HTML report (`report.html`) with embedded figure and table of contents.
- Feedback issue template.

### Fixed
- README/SKILL coverage wording now correctly states that OLS and binary logistic regression are supported (Cox/survival, mixed models, multiclass/ordinal logistic, Bayesian, multiple imputation remain out of scope).
- Batch manifests now serialize the full reproducible `analyze` command and accept list-valued column fields.
- README trimmed to stay within the 2000-Chinese-character submission guideline.

### Tests
- 24 tests passing locally and in GitHub Actions CI.

## [1.0.1] - 2026-12-16

- Packaged CLI (`pip install -e .`), `doctor` / `list-designs` commands, lazy matplotlib import, OLS regression, 12-task benchmark and documentation polish.
