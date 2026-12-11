# ONT 实验工作流

`configs/data/` 定义来源、run 分组和划分。`configs/train/` 定义模型公共设置、各组差异、训练预算、种子和设备。配置中的相对路径以项目根目录为基准。新增模型和数据逻辑放在 `longread_quality/` 的相应模块。

## 准备和运行

```bash
python tools/run_experiment.py init configs/train/ont_abcd.json
```

初始化会打印新实验目录的绝对路径。默认在该目录建立数据缓存。如需共用已有全量缓存，可在配置的 `data.cache_dir` 指定路径。入口会核对缓存的数据根目录、来源顺序、文件名、划分和 run 分组。每次初始化都保存完整生效配置和实际使用的代码快照。

下例中的 `RUN` 取自初始化输出。对本地 CPU 小实验，将配置的 `device` 设为 `cpu`，训练精度设为 `fp32`。

```bash
python tools/run_experiment.py train "$RUN" A
python tools/run_experiment.py evaluate "$RUN" A
```

`run 配置文件 --variant A` 可连续初始化和训练一组。省略 `--variant` 会依次训练配置里的各组。留出测试单独用 `evaluate` 执行，使用当前保存的 `best.pt`。

CUDA 实验每组只使用一张可见卡。初始化会生成可提交的单卡脚本，资源账号按集群分配填写。

```bash
dsub -A <资源账号> -s "$RUN/jobs/train_A.sh"
dsub -A <资源账号> -D '<训练作业号>=SUCCEEDED' -s "$RUN/jobs/evaluate_A.sh"
```

## 实验目录

| 位置 | 内容 |
| --- | --- |
| `experiment_roadbook.md` | 数据准备状态、划分、各组最近轮次和留出测试结果 |
| `effective_config.json` | 完整生效配置 |
| `sources.json` / `partitions.json` | 固定数据清单 / 实际 reads 和 Q 数 |
| `source/` / `source_version.json` | 训练和评估使用的代码快照、Git HEAD 与各文件哈希 |
| `jobs/` | 每组的调度脚本和调度输出 |
| `A/training/` | 状态、运行日志、逐轮指标以及 best 和 last checkpoint |
| `A/test/` | 各文件质量码流、实测 BPQ 和汇总 |

数据准备、每个已保存的 epoch 和逐文件评估都会刷新路书。可将人工观察写入同一实验目录下的 `notes.md`，然后用 `python tools/run_experiment.py roadbook "$RUN"` 刷新链接。码流测试可接着使用已经校验过的逐文件结果。训练 checkpoint 仍使用原格式，保存模型和轮次信息，中断后的原优化器状态无法恢复。

验证交叉熵按文件等权用于选择 checkpoint。留出测试报告实际 C++ 算术质量码流，包括其帧头。Q 加权 BPQ 按总字节数除以总 Q 数计算，文件等权 BPQ 是逐文件平均。
