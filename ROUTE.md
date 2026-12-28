# B0 · 全体素条件流匹配

C2 软柱。全量验收通过后用 16 步 Heun，独立权重和 EMA。

本分支以 [b_grid_200.yaml](configs/b_grid_200.yaml) 为运行入口。与 main 共享物理算子、条件检查、评估和代码版本。运行前阅读 [项目进度](PROJECT_PROGRESS.md) 和 [说明](README.md)。从项目根目录运行以下脚本。

    bash scripts/route.sh --help

不带参数时只显示帮助。训练、恢复和采样需显式选择子命令。请先确认服务器队列状态，避免重复启动。
