# 修订稿专项实验

本目录包含论文修订阶段新增的同源数据审计、配对协议比较、特征组对照、邻域诊断、GBDT 学习率扫描与插图重建脚本。所有脚本只读取本仓库内的聚合数据和小型逐程序 CSV，不依赖论文源文件或本机绝对路径。

## 目录

```
revision/
├── README.md
├── inputs/
│   ├── holdout_per_program.csv      # 同源 held-out 逐程序 APE（Fig. 5 输入）
│   └── dtw_per_program_rich.csv     # rich159 DTW 逐程序相关性（Fig. 6 输入）
├── experiments/
│   ├── analyze_matched.py           # 配对跨协议统计与 bootstrap
│   ├── make_revision_figures.py     # 重建 Fig. 1/2/5/6/8
│   ├── density_check.py             # 局部邻域几何诊断
│   ├── gbdt_lr_sweep.py             # 54 组 GBDT 学习率/深度/树数扫描
│   ├── run_controls.py              # placebo、LOSO 与训练池对照
│   ├── nested_loso.py               # 五外层套件折 × 五内层程序折的嵌套验证
│   └── *.csv / *.json / *.log       # 归档结果与运行日志
└── figures/                         # make_revision_figures.py 生成
```

## 依赖

- Python 3（脚本已在 Python 3.10+ 运行）
- numpy、pandas、scikit-learn、matplotlib

主数据为仓库内的 `data/phase_rich.csv.gz`（159 程序、33 特征预聚合表）；原始 phase 轨迹（约 16 GB）不入库。

## 复现命令

在仓库根目录 `openlab/` 下执行：

```bash
# 1. 配对跨协议统计（约数秒）
python3 revision/experiments/analyze_matched.py
#    → matched_protocol_summary.json
#    → n=30, held-out 20.37%→14.51%, A=+4.1637 pp, 95% CI [-0.7008,+9.6854]

# 2. 重建修订稿插图（约数秒）
python3 revision/experiments/make_revision_figures.py
#    → revision/figures/{fig1_why_lacross_fails,fig2_approach_overview,
#      fig4b_heldout,fig5_dtw_scatter,fig7_density}.png

# 3. 邻域诊断（k=1000 约 3 秒）
python3 revision/experiments/density_check.py --k 1000 --jobs 4
#    → density_per_program.csv, density_summary.json, fig_density.png

# 4. GBDT 学习率扫描（54 组，约 21 分钟）
python3 revision/experiments/gbdt_lr_sweep.py
#    → gbdt_lr_sweep.csv, gbdt_lr_summary.json

# 5. placebo / LOSO / 训练池对照（约 19 分钟）
python3 revision/experiments/run_controls.py

# 6. Nested LOSO（5 个外层套件折、5 个内层程序折、54 组网格、两种特征集）
python3 revision/experiments/nested_loso.py --jobs 12 --inner-folds 5 --n-boot 5000
#    → nested_loso_inner_cv.csv：540 组内层 CV 汇总（共 2700 次拟合）
#    → nested_loso_per_program.csv：159 个外层测试程序的配对预测与 APE
#    → nested_loso_fold_summary.csv / nested_loso_aggregate.csv
#    → nested_loso_results.md / nested_loso_tables.tex / nested_loso_summary.json
```

`density_check.py` 的 `--k 200` 与 `--k 500` 敏感性结果已归档在 `experiments/density_k200/` 和 `experiments/density_k500/`。

## 结果口径

- 主对照统一使用 rich159（159 个程序）；held-out 训练 129、测试 30。
- held-out：20.3734% → 14.5052%，配对增益 5.8682 pp，95% CI [+2.0368,+10.7187]。
- full LOPO：17.9669% → 17.3793%，配对增益 0.5876 pp，95% CI [-1.0833,+2.2953]。
- same-query 跨协议差：A=+4.1637 pp，95% CI [-0.7008,+9.6854]，区间跨零。
- DTW 仅报告轨迹相关性（159 程序，均值 0.318642→0.353741，83 提升/76 未提升）；不同 ARM 真值下的 MAPE 对比已撤回，未在本目录中复现。
- 上述固定划分估计均为探索性结果，条件于调参/选择过程；`nested_loso.py` 另行提供训练集内调参、套件外测试的嵌套验证，两者不得混为同一估计。
