# Demo｜两组独立样本比较

`data.csv`：60 行，`treatment`（Control / Treated）与 `score`。

```bash
python scripts/paper_ready.py analyze --data examples/demo/data.csv --outdir examples/demo/out --unit "分" --title "示例：两组独立样本比较"
```

产物（`out/`）：

- `report.md`：完整统计报告（数据画像、检验选择路径、前提检查、结果、图表自检、中英文 Methods/Results、审稿人自查、复现命令）
- `results.json`：所有数字的唯一来源
- `figure1.pdf` / `figure1.png` / `figure1.svg`：投稿级点图（均值 ± SD，n=30/30）

在本例中 paper-ready 判定：两组独立、Shapiro-Wilk 正态（p=0.83 / 0.08）、Brown-Forsythe 方差齐（p=0.33）→ **Student t**，
t(58) = −2.24，p = 0.029，Hedges' g = −0.57（bootstrap 95% CI [−1.05, −0.107]）。
