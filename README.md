# CARE-50K · 已知反应类别的单步逆合成

**最终交付采用三视图生成和五模型中心覆盖度保守重排。** 运行 [predict_release.py](scripts/predict_release.py) 即可得到最终排序，输出字段为 answer。保守换位门槛为 0.75。原双视图验收版保存在 [backup/accepted-87.22](https://github.com/binbinjiang/CARE-50K/tree/backup/accepted-87.22)，代码与权重仍保留。

## 交付材料

[下载答辩与三阶段报告完整包](reports/CARE-50K_答辩与三阶段报告.zip) · [仅下载三阶段 Word 报告和配图](reports/word/CARE-50K_三阶段报告与配图.zip)

- [答辩演示文稿，含逐页备注](reports/defense/CARE-50K.pptx) · [在线预览 PDF](reports/defense/CARE-50K.pdf)
- [逐页答辩讲稿](reports/defense/CARE-50K_讲稿.docx) · [打印版讲稿 PDF](reports/defense/CARE-50K_讲稿.pdf)
- [开题](reports/word/stage1_开题报告.docx)、[中期](reports/word/stage2_中期报告.docx)、[结题](reports/word/stage3_结题报告.docx)
- [最新架构图](reports/word/figures/release_architecture.png)、[独立评测汇总](reports/release/metrics.json)、[逐行复核](reports/release/test.csv)、[完整预测](predictions/release/0-5007.json)
- [五种子配对实验](reports/site/README.md)、[上一实验版](reports/center/README.md)、[双视图归档](reports/fusion_experiment.md)

## 完整独立推理

在同一张 USPTO-50K 测试表上，模型只读取产物和类别，重新执行三路束搜索和五个适配器的前向计算。RTX 4070 Ti 推理约 8 分钟。与已冻结的保守输出逐行核对，全部 5,007 条候选列表和首个正确名次一致。

| 版本 | Top-1 | Top-3 | Top-5 | Top-10 |
|---|---:|---:|---:|---:|
| 双视图原验收版 | 3345 | 4367 | 4601 | 4800 |
| 三视图风险版 | 3350 | 4400 | 4653 | 4809 |
| 最终保守版 | 3350 | 4423 | 4653 | 4809 |
| 最终命中率 | 66.91% | 88.34% | 92.93% | 96.05% |

Top-3 超出数值门槛 194 条。相对原验收版新增 84 条、丢失 28 条。相对风险版新增 31 条、丢失 8 条。关闭新增中心监督的同结构集成命中 4,419 条，开启后多 4 条，配对双侧精确检验 p = 0.125。五种子只改变新适配器训练，其他生成器固定。保守版从此前已评测的两种方案中选定，本次复验使用同一测试表。历史划分待核验，57 条重叠反应排除后仍命中 4,366 / 4,950。

## 在新机器上预测

需要 NVIDIA GPU、Linux 或 WSL2、Git LFS、uv。克隆后在仓库根目录执行以下命令。保留原始文件字节，预测脚本会核验文件哈希。

```bash
git lfs pull
git clone https://github.com/zengkaipeng/UAlign.git data/upstream/ualign/repo
git -C data/upstream/ualign/repo checkout 536f7a6055908e047e6b6e0b9663f5b162bb7491
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install 'torch==2.1.2+cu121' --index-url https://download.pytorch.org/whl/cu121
uv pip install -r reports/gpu_environment.txt
export OMP_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
python scripts/predict_release.py input.csv output.json
```

输入 CSV 的列为 product 和 class，类别为 1 至 10 的整数。输出路径必须未占用。自有权重位于 models/our_model，适配器分别在 models/atom_adapter、models/center 和 models/site。仅加载可信权重。

## 复核与归档

在独立副本按 [数据准备说明](reports/data_manifest.md) 恢复测试表，在 tools/rdkitjs 安装锁定的 npm 依赖。Windows 端运行以下命令复算已提交的预测。使用 Python 3.11，保留断言。程序重算 reports/release 下的统计文件。

```powershell
python scripts/score_release.py
```

若重新生成预测，请在独立副本中先将 predictions/release/0-5007.json 另存至其他位置。以下命令在 WSL 中运行，输出路径必须未占用。完成后在 Windows 执行上述评分命令。推理入口仅校验 [模型清单](models/release.json) 中的代码和权重，无需历史预测。评分程序在落盘后使用参考值和既有预测作逐行比对。

```bash
python scripts/prepare_release.py
python scripts/predict_release.py work/products_release.csv predictions/release/0-5007.json
```

本项目基于 Zeng 等的 [UAlign](https://github.com/zengkaipeng/UAlign/tree/536f7a6055908e047e6b6e0b9663f5b162bb7491)，使用其权重初始化后微调，新增门控、反应中心适配器与候选融合。上游[许可证](data/upstream/ualign/src/LICENSE)随仓库保留。大规模上游数据、虚拟环境及本机缓存未打包。实验详情见[训练说明](reports/site/reproduce.md)。旧文档中提及的最终版本均指各自阶段的归档模型。
