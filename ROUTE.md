# A-code 场景 1 · 未知层数与全部层位

C3-code 使用含噪重力、给定海底和完整柱条件。需要场景 1、原生回放、C3 缓存和解码验收。

本分支以 [acode_s1.yaml](configs/acode_s1.yaml) 为运行入口。与 main 共享物理算子、条件检查、评估和代码版本。运行前阅读 [项目进度](PROJECT_PROGRESS.md) 和 [说明](README.md)。从项目根目录运行以下脚本。

    bash scripts/route.sh --help

不带参数时只显示帮助。训练、恢复和采样需显式选择子命令。请先确认服务器队列状态，避免重复启动。
