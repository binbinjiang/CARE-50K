# CARE-50K 实验分支评测

验收基线是 `main` 上的双视图融合模型（提交 `d6bfe68`）。新分支将第三视图、反应中心监督和候选风险估计组合使用。原验收文件保留。选型、数据范围和对照实验见[方法与消融](method.md)。

## 冻结后测试结果

以相同的 5,007 条已知类别测试样本为分母。下表均按最终输出顺序对完整反应物集合精确匹配。

| 方案 | Top-1 | Top-3 | Top-5 | Top-10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| 原验收版 | 3,345 | 4,367 | 4,601 | 4,800 | 0.77754 |
| 严格保护 | 3,346 | 4,367 | 4,653 | 4,809 | 0.77882 |
| 风险约束（确认集选定） | 3,350 | 4,400 | 4,653 | 4,809 | 0.77999 |
| 风险版命中率 | 66.91% | 87.88% | 92.93% | 96.05% |
| 风险版相对验收版新增 / 丢失 | 30 / 25 | 53 / 20 | 88 / 36 | 22 / 13 | — |

风险版改变 410 条样本的前三名集合，净增 33 条，提升 0.66 个百分点。20 条原命中被移出前三名，约占全部样本的 0.40%。严格版的前三名集合逐条不变。两种模式的 Top-3 分别超过 4,229 条的数值门槛 171 条和 138 条。要求逐条保护时使用严格版。允许一定样本级回退、重视总体命中率时使用风险版。两者均保留原版作为回退选择。

配对双侧精确检验的未校正 p 值依次为 0.590、0.000142、0.00000339 和 0.175。排除训练或验证集重叠的 57 条反应后，风险版 Top-3 为 4,343 / 4,950，净增仍为 33 条。研究仅覆盖一次随机种子、一个长期使用的测试划分，历史划分一致性尚未核验。不能据此判定外部泛化水平，或将全部净增归因于中心监督。

## 实验记录

- [联合训练](joint.json)与[无辅助监督训练](control.json)记录了权重摘要、损失和中心命中。
- [冻结配置](lock.json)包含逻辑回归参数、确认集消融、数据及脚本哈希。[逐行消融](validation.csv)中 0 表示前十未命中。
- [测试汇总](test.json)与[逐样本排名](test.csv)分别给出配对计数和每条记录的首次命中位置。
- [冻结测试预测](../../predictions/center/heldout.json)中 answer 是风险版，strict 是严格版。按列表顺序使用。
- 新生成的三份第三路预测在[实验归档](../../predictions/center/evidence.zip)。原两路使用[验收归档](../../predictions/fusion_evidence.zip)中经过校验的结果。没有重新计算两路基线。新模型做独立预测时会执行全部三路。

## 使用和复核

按照[项目环境说明](../../README.md)恢复 Git LFS 权重、对应提交的 UAlign、WSL2 GPU 环境。保持文件原始字节并从仓库根目录运行。输入 CSV 只需 product 和 class 两列，输出文件不能已存在。多片段输入使用原两路回退并标注 fallback。底层 center_decode 仅用于单连通基准，不直接处理多片段输入。

```bash
export OMP_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
python scripts/predict_center.py input.csv output.json
python tests/test_center_risk.py
python tests/check_center_labels.py
```

复核现成结果还需要原始 USPTO-50K 文件和 Windows 端 RDKit.js 2026.09.2。解压两份归档至 work 目录后执行以下命令。计分脚本先验证哈希，重放三路融合，对齐全部样本并复核原验收排名，然后写入测试报告。建议在单独检出目录中复算。

```bash
python -m zipfile -e predictions/fusion_evidence.zip work
python -m zipfile -e predictions/center/evidence.zip work
python scripts/center_test.py score
```

从头复跑时使用单独的工作副本，将已交付的 models/center、reports/center 和 predictions/center 另存，留空输出位置。仅将原验收归档解压至 work，创建 reports/center。WSL 内按下列顺序运行，最后在 Windows 执行上面的计分命令。重训后的参数摘要可能不同，需使用该次生成的冻结配置。

```bash
python scripts/center_model.py joint
python scripts/center_model.py control
python scripts/center_decode.py val joint
python scripts/center_decode.py val control
python scripts/center_validate.py
python scripts/center_decode.py test joint
python scripts/center_test.py predict
```
