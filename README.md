# GravInvHires

以既有 GemPy 10000 样本研究三维密度的条件后验。分支 exp/acode 对应场景 1 的未知层数与未知层位，exp/b-grid 对应 30×200×200 的条件流匹配，exp/a-general 对应从现有数据拟合的 A-projection。main 汇总共享基础及通过检查的集成代码。

优先阅读 [项目进度和交接](PROJECT_PROGRESS.md)。不包含原数组、原私有生成器、环境凭据或模型权重。缺少原始数据时不得将单元测试当作项目实测。

## 数据入口

在 Linux 中设置 DATA_ROOT 指向含 index.csv、summary.json、station_split.json、density、fields、metadata 的原目录，GENERATOR_ROOT 指向含生成器源码及原始柱的目录。RUN_ROOT 存放记录和运行输出，CACHE_ROOT 使用空的本地高速缓存目录。脚本要求 Python 3.11。env 下的清单记录已检查环境，海光版 Torch 依赖对应 DTK 安装。生成和训练的 Python 环境独立。

```bash
python scripts/cache_check.py
DATA_ROOT="$CACHE_ROOT" python -m gravity_bayes.data.audit
SCOPE=s1 DATA_ROOT="$CACHE_ROOT" python -m gravity_bayes.data.audit
```

第一条按索引逐文件校验并缓存。第二条要求全部 10,000 例。第三条仅校验场景 1 的全部 833 例。各范围独立记录，禁止把子集通过标为全量通过。已有缓存按索引重新校验，原始数据不写入。原始代码没有可验证 git 版本，使用文件哈希标识。

所有分支使用原有 8000/1000/1000 台站隔离划分，噪声复本继承母样本 ID。无额外封存集，原测试集部分样本曾用于探索分析，正式选模限于验证集。

## 共享模块

`bash scripts/test.sh tests/test_shared.py` 运行代数、伴随、梯度、权限及编码测试。先在独立 NumPy 2.4.6 环境执行 `PYTHONPATH=. python scripts/c3_cache.py`。训练环境仅加载已验证的 C3 缓存。禁止重写原环境或在不同 NumPy 版本下直接重算多站并列距离。

场景 1 先在原生成环境执行 `python scripts/replay.py`，再在训练环境执行 `PYTHONPATH=. python scripts/real_gate.py`。后者要求完整场景 1 审计和 C3 缓存。P2 只针对原网格和 C3-code，精确井位不参与留出柱评分。

## 训练与推断

从本仓库根目录运行，Python 3.11 和对应设备版 PyTorch。各命令共享相同的四个路径变量。审计、原生回放和 C3 缓存步骤见上文。在训练环境设置 `PYTHONPATH=.`。首次试验前用 `bash scripts/test.sh tests` 检查本机环境。每个命令失败后查看原始异常，不会自动重试。

```bash
python -m gravity_bayes.cli profile --config configs/acode_s1.yaml
python scripts/restart_check.py configs/acode_s1.yaml
python -m gravity_bayes.cli train --config configs/acode_s1.yaml
python -m gravity_bayes.cli train --config configs/acode_s1.yaml --resume
python -m gravity_bayes.cli sample --checkpoint "$RUN_ROOT/train/acode_gz_only_1729/best.pt" --condition D08003 --samples 32
python -m gravity_bayes.cli evaluate --run "$RUN_ROOT/train/acode_gz_only_1729" --suite calibration
```

新训练与恢复择一执行。仅加载自己生成的可信检查点。condition 取已核验的索引 ID。采样只读允许的条件，输出参数和逐实现 ZYX 密度、均值及方差。评估默认只读验证集。`configs/acode_s1_prior.yaml` 完全排除重力并独立训练。B0 以 `configs/b_grid_200.yaml` 同样依次执行 profile、restart_check 和 train，全量校验前禁止长训。三路线入口和限制见 [进度文档](PROJECT_PROGRESS.md)。

A1 先用 `python -m gravity_bayes.cli build-labels --config configs/a_general_v1.yaml --workers 2` 离线拟合。已知分区的表示误差过大，训练器拒绝正式训练。小规模复现实验见 [A-projection](docs/A_PROJECTION.md)。此处不生成新训练地质模型。

## 45 交接

在服务器项目目录先 `source scripts/env45.sh`，用高速盘上的同版本源码快照作为工作目录。值以实际部署为准。队列用 `CODE_VERSION` 记录提交，`bash scripts/queue45.sh` 依次运行 A-code 与 B0 三个种子，随后独立训练不含重力的 A-code 对照。每轮开始校验分支准入状态。活动目录为 `$RUN_ROOT/train`，按运行名查看 metrics.jsonl、heartbeat.json、last.pt、best.pt。需要暂停时创建 `$CACHE_ROOT/PAUSE`，训练器在下个十步检查点保存并停止，清除该文件并用相同版本重新启动队列即可恢复。不要并行启动同一张卡上的其他训练。

## 运行核验

- [分阶段准入表](docs/ACCEPTANCE.md)列明已覆盖的测试和研究限制。
- [A-code 场景 1](https://github.com/rular099/GravInvHires/tree/exp/acode)、[B0](https://github.com/rular099/GravInvHires/tree/exp/b-grid)、[A-projection](https://github.com/rular099/GravInvHires/tree/exp/a-general) 的分支入口各自选择配置。不同分支共享数据契约，模型参数独立。
- 全量审计和拟合标签后执行 `PYTHONPATH=. python scripts/check_routes.py` 检查划分包含关系、同一验证样本的软柱输入一致性与 B0 全量统计下的反传。
- 已启动的队列固定在提交 `9f2025f` 的固定代码快照。后续新增的批次等待机制更改了投影模块的源码哈希，必须用原快照恢复该队列。新实验使用当前分支的新运行目录。
