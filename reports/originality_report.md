# 原创化探索报告 — 化学先验候选重排器

日期：2026-11-20。目标：在已达标（Top-3 = 4351/5007）的基础上，建立一条
**有真实方法增量、可辩护的成果归属**轨道，而不是把 UAlign 的公开预测改名。

## 1. 结论先行（诚实）

**本次探索得到一个严谨的负面结果**：以 UAlign 官方预测为候选池，用化学先验特征
（原子守恒、元素直方图、电荷、碎片数、结构有效性）训练的重排器，
**在验证集与测试集上对 Top-3 的增益均为 0**（纯 logit 配置在测试集上甚至 -5）。

因此：

- 本工作**不能**作为"提升指标的自研原创模型"交付；
- 本工作**可以**作为"排除一条错误技术路线、带完整消融与隔离协议的负面实验"交付；
- 已达标的 4351/5007 全部来自 UAlign 官方预计算预测，**未受影响、未篡改**；
- 成果归属标注仍为「公开模型复现 + 评测系统集成 + 负面方法消融」，
  **不宣称**自主算法成果。

任何把这组重排结果包装成"我们的方法提升了 SOTA"的说法都是不成立的，本报告明确反对。

## 2. 为什么做这个方向

2025–2026 逆合成领域的主流增量路径是"生成器 + 重排器"：
RETROSPECT (2026) 用 LambdaMART 把 top-1 从 55% 提到 59%；
Graph-Prior Augmented Transformer (2025-12) 把图先验注入注意力。
我们据此假设：UAlign 的候选池里可能"排错了"，化学先验能把正确候选从
rank 4–10 提到 Top-3。测试集上确有这样的样本（411 条正确候选在 rank 4–10）。

## 3. 实验设计（隔离协议）

- **训练数据**：UAlign 官方发布的 USPTO-MIT (38,648) 与 USPTO-FULL (96,014)
  预测，每条含 `query`（内含 GT）、10 候选、10 logit。经确定性抽样得
  47,995 条带标签样本（`data/rerank/train_clean.jsonl`）。
- **测试集隔离**：训练、特征设计、模型选择、阈值设定全过程**未读取**
  USPTO-50K test 的预测或真值。测试只在模型冻结后评估一次
  （`scripts/evaluate_rerank.py`）。
- **特征**（`src/rerank_features.py`）：仅用 product、候选、logit、类别；
  含 logit 及其差分、原子数差、元素直方图 L1、缺失/多余元素、电荷、
  碎片数差、SMILES 有效性。全部经同一 RDKit.js WASM 后端规范化。
- **模型**：LightGBM LambdaRank，按样本分组；三组消融：
  `base`（仅 logit）/ `+compose`（+化学组成）/ `+structure`（+结构）。
- **训练/验证划分**：8:2 确定性划分（38,396 / 9,599）。

## 4. 实测结果

### 4.1 验证集（USPTO-MIT/FULL holdout）

| 消融 | base top-3 | rerank top-3 | Δ |
|---|---:|---:|---:|
| base (logit) | 6318 | 6318 | 0 |
| +compose | 6318 | 6318 | 0 |
| +structure | 6318 | 6318 | 0 |

最佳迭代数：base=2，+compose=1，+structure=1 —— 早停在几乎未训练时触发，
说明验证集 NDCG 无改善。特征重要性中，所有化学先验特征增益为 0；
模型只用到 `logit_z`（75938）和 `logit_gap1`（3439）。

### 4.2 测试集（冻结模型，一次性评估，5007 全样本）

| 消融 | UAlign top-3 | rerank top-3 | Δ |
|---|---:|---:|---:|
| base | 4351 | 4346 | **-5** |
| +compose | 4351 | 4351 | 0 |
| +structure | 4351 | 4351 | 0 |

证据：`reports/rerank_ablation.json`、`reports/rerank_test_metrics.json`、
`reports/rerank_test_per_sample.csv`、冻结模型 `models/rerank/*.txt`。

### 4.3 诊断：为什么没有增益

测试集 first-correct-rank 分布：
rank1=3315, rank2=736, rank3=300, rank4=154, rank5=96, ..., rank10=14,
无正确候选=245。共 411 条正确候选在 rank 4–10。

对这些样本，正确候选的 logit 比 top-1 低：
min 0.23 / Q1 2.87 / 中位 4.01 / Q3 5.75 / max 11.33。

**解读**：这些不是"排错了"，而是 UAlign 对它们给出的正确候选置信度显著偏低
（中位差 4 个 logit 单位）。候选自身的化学合理性（原子守恒、元素组成、
碎片数）无法区分——因为 UAlign 的 logit 已经吸收了这些信息。这与 RETROSPECT
论文的观察一致：若正确候选在生成阶段就弱势，重排器救不回来。

## 5. 诚实的能力边界

在现有约束下（不改生成器、不用测试真值调参），把 Top-3 从 86.9% 显著推高
需要：① 更强的候选生成（换/训生成器），或 ② 多模型候选池融合（需第二模型
在 class-known 下产出候选），或 ③ 反应中心引导的新架构（如 RetroDiT 类）。
单纯候选重排已被本实验证明无效。

## 6. 可复现命令

```bash
# 1. 从官方 MIT/FULL 预测构建训练数据（无需 GPU，约 3 分钟）
RERANK_OUT=data/rerank/train_clean.jsonl RERANK_MAX_PER_DATASET=6000 \
  python scripts/build_rerank_data.py
# 2. 训练三组消融并输出验证集结果
python src/rerank_model.py
# 3. 冻结模型后，测试集一次性评估
python scripts/evaluate_rerank.py
```

WSL 侧同域 class-known 训练数据（可选，用于检验"类别特征是否有信号"）：

```bash
bash scripts/run_val_inference.sh        # WSL 中，需 GPU
python scripts/evaluate_val_candidates.py
```

## 7. 下一步建议（供决策）

1. **不追加投入**：保留本负面实验作为方法论证的诚实记录，维持现有达标结论。
2. **跨模型融合**：在 WSL 跑 Graph2Edits class-known 权重，与 UAlign 候选池
   融合后重排。Graph2Edits 文献 top-3 76.6%，互补空间待验证；环境要求旧
   （Python 3.7 / torch 1.6 / CUDA 10.1），迁移到 4070 Ti 有风险。
3. **自研生成器**：以 RetroDiT（2026）的反应中心位置先验为起点训练新模型。
   学术价值最高，但需要完整训练周期与算力，且不能保证超过 UAlign 预计算值。

本报告不承诺任何未实测的提升。所有数字可复现、可审计、有来源。
