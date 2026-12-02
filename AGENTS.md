# 三代质量压缩工作区

- 在这个三代 worktree 内新增代码、文档和测试。按 `longread_quality/data/`、`model/`、`training/`、`coding/` 的职责组织代码。
- 数据缓存、训练输出、权重、码流、评估报告、调度脚本、源码快照、日志和临时文件放在本 worktree 的 `runs/` 下。每次实验使用独立子目录。外层 `tanglei/` 仅用于容纳项目和现有数据，从该目录读取输入时也要把输出路径显式指向本 worktree。
- 一个训练 epoch 遍历训练划分的全部 reads。正式 A–D 对照共用固定的数据划分和随机种子，每个 dsub 任务只申请一张 GPU。
