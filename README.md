# 可靠性感知的收入预测：分组双风险保形校准

本仓库是《机器学习》课程项目报告的完整可复现代码。研究对象是 UCI Adult 收入二分类：在保持基模型简单、透明的条件下，不仅报告平均准确率，还审计**预测集合的覆盖率、群体间的可靠性差距、高收入人群的漏保风险，以及集合大小（效率）**。

## 方法一览

记 `p1(x)` 为模型估计的 `P(Y=1|x)`，非负整数分数为 `s(x,y)=1-p_y(x)`。对阈值 `λ∈[0,1]`，预测集合定义为

`C_λ(x) = {0 : p1(x) ≤ λ} ∪ {1 : p1(x) ≥ 1-λ}`。

阈值越大，集合包含更多标签、风险越低、平均集合越大。对所有单调非增的 0–1 损失，使用保形风险控制（Conformal Risk Control, CRC）的有限样本阈值

`λ̂ = inf { λ : n/(n+1) · R̂_n(λ) + 1/(n+1) ≤ α }`，

无可行解时取 `λ=1`。项目比较四种方法：

| 缩写 | 含义 | 约束 |
|---|---|---|
| GCP | 全局 split conformal prediction | 总体误覆盖 ≤ 0.10 |
| MCP | Mondrian conformal prediction | 每个观测组误覆盖 ≤ 0.10 |
| G-DRC | 全局双风险 CRC | 总体误覆盖 ≤ 0.10 且总体高收入漏保 ≤ 0.05 |
| G-DRCC | 分组双风险 CRC（本文实现） | 每组误覆盖 ≤ 0.10 且每组高收入漏保 ≤ 0.05 |

其中“高收入漏保”是正类条件风险 `P(1∉C_λ(X) | Y=1)`；分组时再条件化到 `A=g`。G-DRCC 对每组取两个 CRC 阈值最大值：`λ_g=max(λ_g^cov, λ_g^pos)`。因集合随 `λ` 扩大，取最大值同时满足两个约束，无需并集界；代价是集合可能变大。

> 贡献定位：理论工具来自已有 CRC 与 Mondrian 保形预测。本文不声称提出新的通用定理；贡献在于把两类约束整合成可审计的分组程序，并在真实数据上给出重复划分、双模型、多分组、目标风险扫描、官方留出集与校准样本量敏感性证据。

## 目录

```
data/raw/                 UCI Adult 原始文件（含说明）
src/data.py               读取、标签清理、预注册分组、数据摘要
src/models.py             逻辑回归 / 直方图梯度提升树及训练集内预处理
src/conformal.py          CRC 阈值、双风险、集合构造与指标
src/run_experiments.py    主实验（20 次 60/20/20 划分）与官方留出集
src/run_cal_size.py       校准集规模敏感性（补充）
src/make_figures.py       从 CSV 生成报告图（不手填数值）
tests/                    核心公式、集合构造、数据完整性与划分测试
results/                  所有逐次结果、汇总表、运行清单、seed=0 测试预测
figures/                  从结果自动生成的矢量/位图
```

## 环境与复现

已在 Python 3.13.9、scikit-learn 1.7.2、NumPy 2.3.5、pandas 2.3.3、Matplotlib 3.10.6 下真实运行。安装依赖：

```bash
python -m pip install -r requirements.txt
```

建议先跑核心测试：

```bash
python -m unittest discover -s tests -v
```

全量复现实验（Windows 单线程环境设置见下）：

```bash
python -m src.run_experiments --mode all --seeds 0-19 --holdout-seeds 0-4
python -m src.run_cal_size --seeds 0-4 --draws 5
python -m src.make_figures
```

在 CPU 核数读取受限的 Windows 沙箱中，本次运行设置了 `OMP_NUM_THREADS=1` 与 `LOKY_MAX_CPU_COUNT=1`，以单线程运行直方图梯度提升树；这不改变算法或数据划分。其他环境可不设。随机种子、数据文件、超参数和汇总逻辑均在源码中公开。脚本仅写 `results/`，不会覆盖论文或手工文件。

## 实验设计（预注册）

1. **合并后的全集**：将 UCI 官方 `adult.data`（32,561 行）与 `adult.test`（16,281 行）按原文件顺序合并为 48,842 行，不另行去重；仅清理字段空格与测试标签末尾句点。`target=1` 表示收入 `>50K`。
2. **主协议**：以 `seed=0,…,19` 独立重复按 `性别×种族二分×标签` 分层的 60%/20%/20% 训练/校准/测试划分。训练集拟合模型与预处理器；校准集计算阈值；测试集只评估，不参与阈值或模型选择。
3. **基模型**：L2 逻辑回归（C=1，L-BFGS，最多 2000 次迭代）与 `HistGradientBoostingClassifier`（300 轮、学习率 0.06、31 叶、最小叶样本 30、L2=1.0、不早停）。超参数事先固定，未用测试集调参。特征只含五个数值字段与五个类别字段；不使用 `fnlwgt`、不重复使用 `education` 文本，也不把性别/种族输入模型。受保护属性只用于抽样分层与事后分组审计/校准。
4. **主要分组**：性别（2 组）、种族二分 White/Non-White（2 组）、年龄四段（4 组）、性别×种族二分交叉（4 组）。原始五种族裔（5 组）样本很小，作为**小样本压力测试**，不宣称其单独具有稳定的大样本结论。
5. **主要指标**：总体误覆盖、最差组误覆盖、总体高收入召回、最差组高收入召回、平均预测集合大小；另存空集/单集/双集比例。组均值先在每个测试集内对组计算，再对 20 个种子汇总；避免用样本占比大的组掩盖小组。
6. **验证**：双模型重复划分；五个分组定义；`α∈{.05,.10,.15,.20,.25,.30}` 风险–效率曲线；官方 `adult.test` 留出（仅用 `adult.data` 做 80/20 拟合与校准，重复 5 个拟合种子）；校准集从 100 到全量的敏感性。所有原始指标、逐次结果与主要汇总均由脚本写入 CSV；项目报告中的数值经逐项对照这些文件后写入，并明示均值、标准差、重复次数和实验协议。

## 统计边界（请与结果一起阅读）

CRC 保证是**对校准集与测试点联合分布取期望**的上界，由校准数据驱动的随机变量 `λ̂` 与新的测试点共同决定；它不表示每个固定测试集上观测到的错误率必小于 α，也不表示“有 95% 概率覆盖率≥1−α”。重复划分的测试集均值是程序期望风险的有限样本估计，仍有抽样误差。组越小、正类越少，测试波动越大；并且当正类校准样本数 `m` 满足 `(m+1)α_pos<1` 时，CRC 阈值保守地退化为 `λ=1`，该组预测集恒为 `{0,1}`，召回率虽为 1 但效率最差。报告同时展示召回与集合大小，避免把这种“平凡覆盖”误读成有效改进。

原始族裔五分类中的 `Other` 与 `Amer-Indian-Eskimo` 就属于这种情形；它们说明有限样本下分组双风险控制的可操作边界，也为未来按可用样本量选择分组粒度提供依据。完整逐组数字见 `results/summary_groups.csv`，不要只看某个总体均值。

## 数据来源与引用

- UCI Machine Learning Repository. **Adult**（Census Income）. 来源页面：<https://archive.ics.uci.edu/dataset/2/adult>，许可：CC BY 4.0。原始下载目录：<https://archive.ics.uci.edu/ml/machine-learning-databases/adult/>。
- A. N. Angelopoulos, S. Bates. *Conformal Prediction: A Gentle Introduction*. Foundations and Trends in Machine Learning, 16(4):494–591, 2023. DOI: 10.1561/2200000101.
- A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, T. Schuster. *Conformal Risk Control*. ICLR, 2024.
- R. F. Barber, E. J. Candès, A. Ramdas, R. J. Tibshirani. *The Limits of Distribution-Free Conditional Predictive Inference*. Information and Inference, 2021.

## 结果完整性

本目录的 `results/` 来自一次连续的本地真实运行；`manifest_main.json` 与 `manifest_holdout.json` 记录运行规模、软件版本与种子。不要用编辑后的 CSV 替换原始输出。若需复核某个组或某个种子，从对应的 `*_seeds.csv` 过滤 `seed`、`model`、`grouping` 即可。

## 代码托管状态

本目录的代码、原始数据、实验输出与图像已上传至公开 GitHub 仓库：<https://github.com/fireflyovo233/conformal-adult-risk-audit>。仓库保留 `src/`、`tests/`、`data/raw/`、`results/` 与 `figures/` 的原始目录结构；项目报告中的 GitHub 地址与提交状态已同步更新。

如需重新发布，请保留 `data/raw/`、`results/` 与 `figures/`，并逐项核对 README 的复现命令能在新的虚拟环境中运行。不要提交本地缓存、编辑器配置或任何临时凭据。
