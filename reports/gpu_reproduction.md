# 自有模型复现实验

## 环境

WSL2，RTX 4070 Ti 12 GB，Python 3.11.17，PyTorch 2.1.2+cu121，PyG 2.3.1，RDKit 2023.09.6。依赖版本见 `gpu_environment.txt`。使用 `~/.cache/care50-gpu`，旧 Python 3.10 环境中的解释器无法执行。训练、验证和推理均在 Linux 下运行，最终计分在 Windows 下使用 Node 和 RDKit.js 2026.9.2。

上游为 [UAlign](https://github.com/zengkaipeng/UAlign/tree/536f7a6055908e047e6b6e0b9663f5b162bb7491)，代码版本 `536f7a6055908e047e6b6e0b9663f5b162bb7491`。许可信息见 `data_manifest.md` 和上游 LICENSE。权重来源、变化及哈希见 `our_finetune_log.json` 和 `transfer_audit.json`。

## 使用现有权重

在项目根目录的 WSL 终端执行以下命令可以复核权重差异和划分重叠，不会重新训练或生成预测。

```bash
source ~/.cache/care50-gpu/bin/activate
export OMP_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
python scripts/check_transfer.py
python scripts/audit_split_overlap.py
```

要重新推理，在独立的项目副本中执行 `python scripts/gpu_decode.py test`。该命令将覆盖副本的 `predictions/our_model/0-5007.json`。如仅复核计分，可直接在当前项目的 PowerShell 运行以下命令。

```powershell
$p = "$HOME\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
$env:PYTHONUTF8 = "1"
& $p scripts/verify_upstream.py
& $p scripts/evaluate_our_model.py
& $p scripts/diagnose_run.py
& $p -m pytest -q tests
```

## 从官方权重重新训练

使用包含原始数据、官方权重、上游源码、依赖清单和项目脚本的全新工作副本，保留本轮证据。WSL 需安装 uv。执行 `bash scripts/run_our_model_wsl.sh`，再按上文执行划分审计和 Windows 计分。入口会拒绝覆盖已有权重、冻结配置和预测。本轮实际分步执行，各步骤对应入口中的脚本。CUDA 并行计算与 SMILES 随机增强可能导致重训差异。

1. 核对五项上游资产，按固定种子 2026、批量 48 和峰值学习率 1e-6 训练一轮。图编码器切到评估模式，冻结参数和批归一化统计量。
2. 比较训练前后张量，并对无并列分数的分组 Top-K 选择做三组一致性测试。批内按产物字符串长度排序，向量化候选筛选，并列时按原候选顺序处理。每条样本的行号随预测保留。
3. 在同一组验证样本上比较官方权重、微调权重、微调加多视图。多视图只在第三与第四名对数分差小于 1.5 或不足四名时触发，合并标准视图与两个随机视图。多视图严格胜出才启用，两种微调策略都低于基线时停止。
4. 将选择和哈希写入 `validation_choice.json`，再执行独立推理。模型接收去映射的产物图与反应类别。预测文件仅保留产物侧查询。评分时才按索引、产物和类别对齐测试真值。Top-K 按模型最终输出槽位计分，解码器内部采用上游的规范化合并策略。
