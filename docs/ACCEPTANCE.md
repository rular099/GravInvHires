# 验收范围

| 规格 | 可复核入口 | 当前边界 |
|---|---|---|
| T01、T16 | scripts/cache_check.py、gravity_bayes/data/audit.py、tests/test_audit.py | 场景 1 独立核验，全量以单独报告为准 |
| T02、T03、T05 | tests/test_shared.py | 条件白名单、缓存失效、小网格线性、零空间、伴随、梯度、派生噪声和编码 |
| T04、T12、T13 | scripts/real_gate.py、scripts/replay.py | 32 例验证集解码，3 例 Torch 对原核，36 例原环境回放 |
| T06、T07、T08 | tests/test_flow.py、test_acode.py、test_projection.py | 仅已启用的表示；场景 1 不包含折叠半相位和 Body 密度头，尚无多场景流 |
| T09、T10 | tests/test_b_grid.py | 硬约束路径、软柱可变及条件梯度；正式 B0 用软柱 |
| T11 | tests/test_projection.py | 单层组排序、断层、侵入体和边界；无通用多层组或全部拓扑保证 |
| T14 | tests/test_b_matrix.py、scripts/grid_gate.py | B1 在真实 200 网格与 256 扩展特征上通过 CPU 分块等价检查，GPU 复核待排队。尚无大网格实测 |
| T15 | gravity_bayes/profile.py、scripts/restart_check.py | 设备重复采样、下一批和权重检查，受设备浮点误差影响 |
| T17 | B0.md、FLOW_BENCHMARK.md | 解析 G 和双解 M，独立低维检验，无全网格校准结论 |
| T18 | tests/test_runtime.py、gravity_bayes/training.py | 配置、目标种类、先验、噪声、资源、输入权限、源码哈希和环境锁 |

大验证按母样本 bootstrap 500 次，覆盖与 CRPS 只统计所有深度、水平自 (4,4) 起间隔 10 个网格的未知岩石。其余格点误差为全网格或所列掩膜。正演检查后验均值，内外缘宽 10 个格点。方位误差取圆周短弧。界面和参考密度区间只在抽到正确数量的实现中有定义，逐例给出有效抽样数。检查点中的早期 last.pt 仅用于故障恢复，最佳模型只在获得相应后验诊断后更新。

剩余研究包括三路线同条件、同验证样本的比较，传统反演对照、更多噪声分布、逐结构和尺度评价。真实几何作为模型输入的对照受项目禁令限制，不启用。AC1 仅提供已知数量条件采样对照。AC2 的实际训练与采样均不知道数量，不给层位或分区。不能将 C3-code 的原始柱优势解释为算法领先。

## 已训练权重上的补充检查

`PYTHONPATH=. python scripts/verify_checkpoint.py CHECKPOINT OUTPUT.json` 仅用于可信的 A-code gz_only 正式检查点。使用已保存模型进行 CPU 复核，清除真实分区、完整 recipe、背景、故障块、参考密度、种子和层位等字段，将 3 个未使用的清洁梯度通道设为 NaN，保持允许的节点和噪声随机状态不变。对比完整 Condition 序列化哈希。再用离线监督标签核验每条有效参数流的正反变换。

45 上第 209 步权重覆盖训练集中的 9 种计数与端点组合各 1 例、验证集全部 83 例。92 例输入哈希均未变化，实际权重往返误差最大 1.79e-6，logdet 正逆之和绝对值最大 6.68e-6。CPU 耗时 93.75 秒，峰值 RSS 1,156,780 KiB。[记录](results/acode_1729_step209_integrity.json) 含权重与实现哈希。全套测试在本机 51 项通过，16.23 秒，45 上 51 项通过，54.82 秒。
