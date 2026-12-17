# Changelog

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
