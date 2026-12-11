# 三代质量压缩工作区

- 在这个三代 worktree 内新增代码、文档和测试。按 `longread_quality/data/`、`model/`、`training/`、`coding/` 的职责组织代码。
- 数据缓存、训练输出、权重、码流、评估报告、调度脚本、源码快照、日志和临时文件放在本 worktree 的 `runs/` 下。每次实验使用独立子目录。外层 `tanglei/` 仅用于容纳项目和现有数据，从该目录读取输入时也要把输出路径显式指向本 worktree。
- 一个训练 epoch 遍历训练划分的全部 reads。正式 A–D 对照共用固定的数据划分和随机种子，每个 dsub 任务只申请一张 GPU。
- 在 `configs/data/` 管理来源与划分，在 `configs/train/` 管理实际生效的实验配置。新实验使用 `tools/run_experiment.py` 初始化 `runs/YYYYMMDD_实验名_*/`，由统一入口自动维护该目录的 `experiment_roadbook.md`。
- 路书链接生效配置、划分、代码快照和结果。手写的目的放在配置里，补充观察放在实验目录的 `notes.md`。分别记录验证交叉熵与实际编码 BPQ。
