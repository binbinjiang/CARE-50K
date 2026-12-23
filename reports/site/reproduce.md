# 实验分支复现

在仓库根目录操作。使用 Git LFS 恢复原权重，依照[主项目说明](../../README.md)准备上游代码和 WSL GPU 环境。所有哈希按原始文件字节检查。使用 Python 3.11，禁止启用 -O，以保留一致性断言。

### 新产物推理

输入 CSV 含 product 与 class 两列。只向程序传入产物和类别，输出路径需为空。每批执行原有三视图生成、一次共享的图编码和五个适配器前向计算。多片段输入沿用两路回退，不做本轮修正。answer、conservative、previous 分别为主方案、保守方案和上一实验版列表。

```bash
export OMP_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
python scripts/predict_site.py input.csv output.json
python tests/test_site.py
```

### 不重训复算

需要原始测试表、Windows Python、NumPy 和已安装 Node 依赖的 tools/rdkitjs。正式计分使用 RDKit.js 2026.09.2。复算在单独检出目录中执行，评分脚本会重写两份排名表和结果 JSON。压缩包仅保存候选列表和评分特征，不含训练缓存。

```bash
python -m zipfile -e predictions/site/replay.zip work/site
python scripts/site_score.py
```

### 从头复现新增训练

在另一个工作副本中准备好原始数据，另存该副本的 models/site、reports/site、predictions/site，确保这三处输出位置以及 work/site 为空。保留上一实验版所有文件。先还原其原始分支输出，再在 WSL 执行以下流程。上轮仅使用三视图的已验证归档，本轮不重训上游权重。

```bash
export OMP_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
python -m zipfile -e predictions/fusion_evidence.zip work
python -m zipfile -e predictions/center/evidence.zip work
python scripts/site_data.py train
python scripts/site_data.py val
python scripts/site_train.py
python scripts/site_features.py val
python scripts/site_rank.py validate
python scripts/site_final.py freeze
python scripts/site_localize.py
python scripts/site_data.py test
python scripts/site_features.py test
python scripts/site_final.py predict
```

最后切换到 Windows 执行 python scripts/site_score.py。site_rank.py 的 validate 保留了第一版特征拟合消融，最终预测使用 site_final.py。相同种子保证实验设计配对，硬件与软件差异仍可能导致权重的字节摘要不同。不要将重训文件和既有锁定文件混用。
