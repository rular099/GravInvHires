# B0、B1、B2 单种子对照

当前使用 `scripts/queue_matrix45.sh` 串行执行 [九组实验](docs/B_MATRIX.md)。B0-S 已完成，禁止用旧版三种子队列重启。各组使用相同软柱和海底条件。进度、资源和准入记录见[交接文档](PROJECT_PROGRESS.md)。

## 单项入口

`scripts/route.sh` 默认使用 `configs/b_grid_200.yaml`，适用于复核 B0 空间域配置。其他实验按[配置表](docs/B_MATRIX.md)选择 YAML。B1、B2 正式训练需先通过分块或压缩审计、设备检查和断点比较。

```bash
bash scripts/route.sh --help
```
