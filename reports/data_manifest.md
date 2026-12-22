# 数据清单与哈希（P0 / P1）

所有官方资源来自 UAlign 作者发布目录，**未做任何再标注或筛选**。
数据下载时间 2026-11-09；`scripts/verify_upstream.py` 可一键复核 SHA256。

## 上游来源

| 项 | 值 |
|---|---|
| 仓库 | https://github.com/zengkaipeng/UAlign |
| 默认分支 | `newgnn`（当前**唯一**分支） |
| 固定 commit | `536f7a6055908e047e6b6e0b9663f5b162bb7491`（2026-05-08, "fix uspto-full eval and launcher"） |
| 发布资产 | https://drive.google.com/drive/folders/1hADgJ_Sga7xVao73ChlQy74bieS-5kYX?usp=drive_link |
| 下载方式 | `python -m gdown --folder "<上方链接>" -O data/upstream/ualign/drive` |
| 资产总量 | 约 2.6 GB（含 USPTO-50K / MIT / FULL 的数据、权重、预测） |
| LICENSE SHA256 | `a564ed18fed7bca9c2200c385b88e314e2a768b28885b6e301e8d495ac722acb`（CC BY 4.0） |
| README SHA256 | `264ba31615ffdeac48e3a1269d1c3327a756acc18f8536cf9e82974f2a8e7059` |
| 本包快照 git commit | `8c34a97808b769cd549e59de147870c2cad737bb`（`.gitignore` 排除 2.6 GB 上游资产与 node_modules，二者均由脚本按哈希/版本复现） |

## 验收必需的五个文件（全部实测通过哈希校验）

| 文件 | 字节 | SHA256 |
|---|---:|---|
| `Data/USPTO-50K/raw_test.csv` | 2 055 496 | `072775e19aa42b9c8ab6193f7bbf330c04afe64e0ac427590c610d9419610e2f` |
| `Data/USPTO-50K/canonicalized_raw_test.csv` | 2 035 444 | `d228d63cfd59d4b1e89f3095b3242ae0f4c99c7d9aeeaf53700e6a1c978ae794` |
| `predicted_results/USPTO-50K/answer-1711345359.2533984.json` | 8 265 925 | `360090803bf7b5e062d363f8a17b5fd674d6c4f892c80f8eb549febfd9cc832f` |
| `checkpoints/USPTO-50K/class_known.pth` | 228 916 647 | `4e68f21fa8d81c9b57ef70c455615dd237f88af633e7343ed4fa2a2e7c202cef` |
| `checkpoints/USPTO-50K/class_known.pkl` | 1 216 | `2223a4ee7c9ada06872655ef4cc1025380b72c4a55d03e6d66791b85709995dd` |

`class_known.pth` 经 `zipfile` 校验为合法 PyTorch 归档，含 298 个成员；`data.pkl` 的
pure-Python opcode 扫描读出 551 个 state-dict 键（`word_emb.weight`、`encoder.convs.0..7`、
`decoder.layers.0..7`、`output_layer.*`），与 README 的 `dim=512, n_layer=8, heads=8` 一致。

**类别判定**：另一个文件 `answer-1711345166.9484136.json` 的 `args.use_class=False`、
`checkpoint=class_unknown.pth`，是 class-unknown 结果；本项目只使用
`answer-1711345359.2533984.json`（`args.use_class=True`、`checkpoint=class_known.pth`、
`beams=10`、`max_len=400`、`seed=2023`、`data_path=canonicalized_raw_test.csv`）。

## 数据集与冻结的 5007 条

| split | 行数 |
|---|---:|
| `raw_train.csv` | 40 008 |
| `raw_val.csv` | 5 001 |
| `raw_test.csv` | **5 007** |

CSV 列为 `id, class, reactants>reagents>production`，反应串为 `反应物>>产物`（单个 `>>` 分隔符）。
反应类别分布（test）：1:1516, 2:1190, 3:567, 4:91, 5:68, 6:824, 7:462, 8:82, 9:184, 10:23。

- **专利 `id` 不唯一**：5007 行只有 4196 个不同 id，586 个 id 重复（最多 9 次）。
  因此本包 `test_id` 采用零填充 CSV 行号 `000000..005006`，**保留全部 5007 行**，
  并在 GT 与逐样本表中附带原始 `source_patent_id` / `source_row` 以便回溯。
- **重复产物**：5003 个不同产物串，8 行属于重复产物组；不做去重、不丢弃样本。
- 模型输入侧（canonicalized CSV）只重新分配原子映射编号；实测 5007/5007 行
  raw 与 canonicalized 的反应物、产物规范化结果完全相同（见 `reports/data_consistency_audit.json`）。

## 逐条对应关系审计（全部 5007/5007 通过）

| 检查 | 结果 |
|---|---|
| 预测 `idx` 顺序 0..5006 | 通过 |
| 预测 `query` 与 canonicalized_raw_test.csv 该行字符串完全相同 | 5007 |
| 预测 `rxn_class` 与 raw / canonicalized 的 `class` 相同 | 5007 |
| raw 与 canonicalized 的专利 id 相同 | 5007 |
| 每条 10 个候选、10 个 logit | 5007 |
| 候选中含原子映射 | 0 |
| GT（来自 raw_test.csv）与预测内嵌 `query` 的反应物规范化一致 | 5007 |

## 本包生成的冻结产物

| 文件 | 字节 | SHA256 |
|---|---:|---|
| `real/ground_truth.jsonl` | 2 242 000 | `5e8b5cb5fd79e961cf4529668ab807a7aa5051dd1e8a182fa8c5931af564a28a` |
| `predictions/ualign_class_known_normalized.jsonl` | 6 249 081 | `44b251004c13afbb37658f76d757ee9786e57fd6ade4d5227696f4b41e0235fc` |
| `predictions/ualign_class_known_raw.json` | 8 265 925 | `360090803bf7b5e062d363f8a17b5fd674d6c4f892c80f8eb549febfd9cc832f` |
| `reports/per_sample_top3.csv` | 2 919 511 | `ef8a495fb596a643de18567e81830b5abc906877fb9dd0474db80d388d8abebf` |

GT 的 `reactants` **取自原始 `raw_test.csv`**，不是取自预测文件内嵌的 `query`；内嵌 query 仅用于一致性审计。
`product` 字段取自 canonicalized 产物并去除原子映射，仅用于评测器交叉校验，不作为模型推理输入。

## 中期文件状态（重要）

工作区中**不存在**中期项目的以下文件：5007 test split 原始文件与其 hash、中期逐样本预测
（5007×TopK）、中期模型权重、中期 scorer 实现。接管时已扫描原始工作区，
未发现任何 `*.pth` / USPTO 数据文件。因此：

- 可以确认：样本数 5007、USPTO-50K 标准划分（40008/5001/5007）、reaction class known、论文对标口径；
- **不能确认**：本 5007 行与中期所用 5007 行逐行完全相同，也不能逐行对比中期 scorer 的规范化规则。

若用户手上有中期文件，请按以下确切路径放入，然后重跑 `bash scripts/run_eval.sh`：

```
data/midterm/test_split.csv                 # 中期 5007 行原始 split
data/midterm/ground_truth.jsonl            # 中期 GT
data/midterm/predictions.jsonl            # 中期 5007 x TopK 预测
data/midterm/checkpoint.pth               # 中期权重（可选）
```

