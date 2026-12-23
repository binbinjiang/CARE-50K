# CARE-50K

> 当前实验分支包含[五种子反应中心配对实验](reports/site/README.md)与[预测及复现说明](reports/site/reproduce.md)。上一实验版见[风险约束融合](reports/center/README.md)和[消融分析](reports/center/method.md)。下方为原验收版本，保留作对照。

已知反应类别下的单步逆合成。项目在 [UAlign](https://github.com/zengkaipeng/UAlign/tree/536f7a6055908e047e6b6e0b9663f5b162bb7491) 公开权重基础上微调生成模型，加入类别门控原子适配器，使用两种原子读取起点和分段候选融合。

## 交付材料

[下载答辩与三阶段报告完整包](reports/CARE-50K_答辩与三阶段报告.zip) · [仅下载三阶段 Word 报告和配图](reports/word/CARE-50K_三阶段报告与配图.zip)

- [答辩演示文稿，含逐页备注](reports/defense/CARE-50K.pptx) · [在线预览 PDF](reports/defense/CARE-50K.pdf)
- [逐页答辩讲稿](reports/defense/CARE-50K_讲稿.docx) · [打印版讲稿 PDF](reports/defense/CARE-50K_讲稿.pdf)
- [开题](reports/word/stage1_开题报告.docx)、[中期](reports/word/stage2_中期报告.docx)、[结题](reports/word/stage3_结题报告.docx)
- [完整实验和复核说明](reports/fusion_experiment.md)、[冻结配置](reports/fusion_lock.json)、[独立测试结果](reports/fusion_metrics.json)、[逐条排名](reports/fusion_test.csv)

## 已知类别测试集上的表现

|方案|Top-1|Top-3|Top-5|Top-10|
|--|--:|--:|--:|--:|
|微调主分支|3320|4365|4598|4767|
|双视图分段融合|3345|4367|4601|4800|

分母 5007。最终 Top-3 为 87.22%，比 4229 条的数值门槛多 138 条。两条增益来自候选不足时补位。历史划分仍待核验，MEGAN 和 GraphRetro 为文献对照。57 条完整反应与训练或验证集重叠，另报排除后的敏感性分析。范围与局限见结题报告。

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
python scripts/predict_fusion.py input.csv output.json
```

输入 CSV 的列为 product 和 class，类别为 1 至 10 的整数。输出路径必须未占用。自有权重位于 models/our_model，适配器在 models/atom_adapter。仅加载可信权重。

## 复核已有实验

仓库是交付快照。原始上游下载、虚拟环境、本机工作目录和过期材料未纳入。上游代码遵循[仓库附带的许可](data/upstream/ualign/src/LICENSE)。来源为 Zeng 等的 UAlign，原始权重、分词器及数据链接见[上游说明](https://github.com/zengkaipeng/UAlign)；本仓库的模型参数、视图和融合逻辑经过修改。

重算得分需要按 scripts/download_and_verify_upstream.sh 恢复官方数据，并在 tools/rdkitjs 安装 npm 依赖。解压 predictions/fusion_evidence.zip 到 work/，在项目根目录执行 python scripts/fusion_score.py。正式复验使用 RDKit.js WASM 2026.09.2。重训应在独立副本中进行，参考 [GPU 复现记录](reports/gpu_reproduction.md)，避免覆盖已有结果。

