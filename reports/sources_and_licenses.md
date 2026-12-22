# 来源、许可证与备选方法审计

> 本文是早期上游审计记录。最终版本已从 UAlign 初始化并微调，仓库附有微调权重、分词器、适配器及上游许可证。最终实验见 [融合实验](fusion_experiment.md)。

## 主路径：UAlign（已采用）

| 项 | 值 |
|---|---|
| 论文 | UAlign: Pushing the Limit of Template-free Retrosynthesis Prediction with Unsupervised SMILES Alignment, J. Cheminform. (2024). https://pmc.ncbi.nlm.nih.gov/articles/PMC11247856/ |
| 官方仓库 | https://github.com/zengkaipeng/UAlign |
| 分支 / commit | `newgnn` / `536f7a6055908e047e6b6e0b9663f5b162bb7491` |
| 许可证 | 仓库 `LICENSE` 文件为 **CC BY 4.0 International**（SHA256 `a564ed18…acb`）；GitHub API 的 `license` 字段为 `NOASSERTION`/`Other`，以 LICENSE 文件为准。需按 CC BY 4.0 署名，商用另需核查。 |
| 数据/权重/预测 | https://drive.google.com/drive/folders/1hADgJ_Sga7xVao73ChlQy74bieS-5kYX?usp=drive_link |
| 使用范围 | 只使用 USPTO-50K class-known 的 test 数据、预计算预测、checkpoint/tokenizer 做**评测与溯源**；未训练、未再分发权重。 |

引用的官方源码（已落盘在 `data/upstream/ualign/src/` 供审计）：
`evaluate_answer.py`、`inference.py`、`inference_one.py`、`utils/chemistry_parse.py`、
`utils/Dataset.py`、`utils/graph_utils.py`、`utils/inference_tools.py`、`utils/rerank.py`、
`models/*`、`model_arch/uspto_50k.json`、`env_config/env_cu113.yml`、`LICENSE`。

**注意**：README 明确写明 2026 年的 `newgnn` 重构分支与 2024 年发布 checkpoint 的训练超参
不完全一致（"do not exactly match the original hyperparameters used to train the released
checkpoints"）。因此本项目的 checkpoint 独立推理脚本须如实报告任何差异，不得硬套论文数值。

## 第三方工具

| 组件 | 版本 | 用途 | 许可证 |
|---|---|---|---|
| RDKit.js (`@rdkit/rdkit`) | 2026.9.2 / RDKit 2026.09.2 | SMILES 规范化（WASM，无原生 DLL） | BSD-3-Clause (RDKit) |
| gdown | 6.5.1 | 下载作者 Google Drive 资产 | MIT |
| NumPy / pytest / PyYAML | 2.5.4 / 9.2.0 / 6.0.3 | 评测与测试 | BSD / MIT |
| CPython RDKit | 2024.9.6–2026.9.1 多个版本 | 安装成功但 DLL 被策略拦截，**未用于结果** | BSD-3-Clause |

## 备选方法可用性审计（P2 / P3，仅审计，未运行）

由于 UAlign 已按确认数值口径达标，按 `CODEX_MASTER_PROMPT_V2.md` 第 57 条
「如果已经达标并且可复现，停止不必要的模型训练」，**未启动** Graph2Edits / LocalRetro / NAG2G，
也未做任何训练或测试集调参。仅做静态可用性核查：

| 方法 | 仓库 | 默认分支 | 许可证 | 权重可用性 | 处置 |
|---|---|---|---|---|---|
| Graph2Edits | https://github.com/Jamson-Zhong/Graph2Edits | `master` | MIT | **有**：`experiments/uspto_50k/with_rxn_class/30-06-2022--00-19-29/epoch_92.pt`（5 014 697 B），另有 `logs.csv` | 保留为真实可用的一级备选；本机 RDKit 被拦截，未运行 |
| LocalRetro | https://github.com/kaist-amsg/LocalRetro | `main` | `NOASSERTION`（README 提示 2026-01 改为 CC BY-NC-SA 4.0） | 仓库约 366 MB，需进一步审计 class-aware 解码目录 | 未运行；商用需单独授权 |
| NAG2G | https://github.com/dptech-corp/NAG2G | `main` | GPL-3.0 | README 提供 USPTO-50K 权重链接，依赖 Uni-Core / UniMol-plus | 未运行 |

Graph2Edits 的 class-known 复现命令（供将来在隔离环境使用）：

```bash
python eval.py --dataset uspto_50k --use_rxn_class True \
  --experiments 30-06-2022--00-19-29
```

## 未使用的来源

`answer-1711345166.9484136.json`（UAlign class-unknown 结果）未参与任何评分；
未使用 MEGAN / GraphRetro / MARS / ConfRetro 的预测文件（工作区不存在），
故无法给出「同一协议复现基线」的实测数值。

