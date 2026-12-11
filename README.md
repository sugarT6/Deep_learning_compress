# ONT FASTQ 质量值无损压缩

逐条保留输入 FASTQ 的 header、base、plus 和原始质量字符。质量范围覆盖 Phred+33 的 Q0–93。输入可以是普通 FASTQ 或 gzip FASTQ。输出到 `.gz` 时会创建新的 gzip 封装，解压后的 FASTQ 字节与输入一致。

## 目录

| 目录 | 职责 |
|---|---|
| [configs/data/](configs/data/) | 数据来源、测序 run 分组及训练、验证、测试划分 |
| [configs/train/](configs/train/) | 实际驱动实验的模型、训练预算和设备配置 |
| [tools/](tools/) | 配置驱动实验入口 |
| [data/](longread_quality/data/) | ONT 文件清单、FASTQ 流式读取、质量画像、训练缓存 |
| [model/](longread_quality/model/) | 因果滑窗 Transformer、跨块 KV、历史统计与块间 Transformer |
| [training/](longread_quality/training/) | 有效 Q 预算组批、训练与验证、模型权重 |
| [coding/](longread_quality/coding/) | FASTQ 归档、整数 CDF、C++ 算术编解码、命令行 |
| [coding/native/](longread_quality/coding/native/) | C++ 算术编解码实现 |
| [evaluation/](longread_quality/evaluation/) | 逐文件实际质量码流 BPQ |
| [experiments/](longread_quality/experiments/) | 实验准备、任务入口、状态和路书 |
| [runs/](runs/) | 本地数据和独立实验产物 |
| [tests/](tests/) | `test_longread_*.py` 对应数据、模型、训练和 codec |

## 从配置启动实验

安装 `requirements.txt` 中的依赖后，从项目根目录运行：

```bash
python tools/run_experiment.py init configs/train/ont_abcd.json
```

配置使用扩充后的 ONT 划分。每个训练来源按整条 read 切分为 90% 训练和 10% 验证。Guppy SUP 与同一 run 的 `hs_nano4` 都在测试集。命令会生成 `runs/YYYYMMDD_ont_abcd_*/`，创建 `experiment_roadbook.md` 并准备数据。用返回的目录运行训练或显式启动留出测试。集群脚本、参数和产物位置见 [实验工作流](docs/experiments.md)。

## 数据

原三代数据和新增 ONT 样本集中在 `runs/data/3rd`。原路径 `../data_extension/bgi_test_data/3rd` 保留为指向该目录的符号链接。下表对应旧版数据工具的默认清单。模型只使用已知碱基、read 长度与位置，以及已解码质量值。

| 文件 | 用途 |
|---|---|
| `ERR3152366.head20K.fastq.gz`、`hs_nano1.head20K.fastq.gz`、`hs_nano2.head20K.fastq.gz` | 每个文件前 90% 整条 reads 用于训练，后 10% 用于验证和 checkpoint 选择 |
| `hs_nano4.head20K.fastq.gz` | 独立测试 |
| `hs_nano3.head20K.fastq.gz` | 全 Q30 的常量流与超长 read 往返基准 |

训练和验证按原文件 read 顺序切分，同一条 read 的所有计算块归同一集合。每个训练 epoch 将 54,000 条训练 reads 完整遍历一次，验证使用三个来源的全部 6,000 条验证 reads，按来源平均 BPQ 选择 checkpoint。A–D 共 10 个完整 epoch，固定划分并使用相同采样种子。独立测试使用留出的 `hs_nano4`。自定义数据可以提供另一份 manifest。

安装 `curl` 和 Python 包 `pysam` 后，可下载新增的七个 ONT 来源。命令从各源流式读取 20,000 条有效记录，保存为各 80,000 行的 gzip FASTQ。BAM 来源使用主记录，并将反向比对记录的碱基和质量恢复到原始 read 方向。下载完成后会自动关闭远程连接。

```bash
python -m longread_quality.data.download_ont
```

代理无法连接 S3 时可以加 `--direct`。使用 `--source` 可重跑指定来源，来源名称见 [下载清单](longread_quality/data/ont_download_sources.json)。

## 数据和归档底层命令

在本 worktree 根目录运行 `python -m pip install -r requirements.txt` 安装 Python 依赖。缓存、训练、码流和日志保存在本 worktree 的 `runs/` 下，每轮实验使用独立目录。目录规范见 [AGENTS.md](AGENTS.md)。示例编码设备为 CPU，CUDA 编解码时两端都指定相同的设备和软件环境。

```bash
python -m longread_quality.data profile --data-root runs/data/3rd
```

```bash
python -m longread_quality.data prepare --data-root runs/data/3rd --cache-dir runs/ont_abcd/cache
```

```bash
python -m longread_quality.training --cache-dir runs/ont_abcd/cache --output-dir runs/ont_abcd/A --variant A --device cuda:0 --epochs 10 --precision bf16
```

集群训练通过 dsub 每组提交一个 `-N 1`、`gpu=1` 的任务，各任务使用调度器提供的 `cuda:0`。正式任务保留完整的 10 个 epoch，`metrics.jsonl` 记录逐轮及累计的 read/Q 数量。

```bash
python -m longread_quality.coding build-native
```

```bash
python -m longread_quality.coding encode runs/data/3rd/hs_nano4.head20K.fastq.gz runs/ont_abcd/A/hs_nano4.lrq --checkpoint runs/ont_abcd/A/best.pt --device cpu
```

```bash
python -m longread_quality.coding decode runs/ont_abcd/A/hs_nano4.lrq runs/ont_abcd/A/hs_nano4.restored.fastq.gz --checkpoint runs/ont_abcd/A/best.pt --device cpu
```

```bash
cmp <(gzip -dc runs/data/3rd/hs_nano4.head20K.fastq.gz) <(gzip -dc runs/ont_abcd/A/hs_nano4.restored.fastq.gz)
```

本地运行需要 Python 3.9+、NumPy、PyTorch 2.0+ 和 C++14 编译器。C++ 库首次使用时也会自动构建，`CXX` 可指定编译器。进度走 stderr，编解码结果以 JSON 写到 stdout。仅含常量质量帧的文件可省略 `--checkpoint`，例如已确认的 `hs_nano3`。

## 对照和编解码协议

- A 使用 256 位逐层滑窗和 1,024 Q 计算块。每层 KV 跨块延续，到 read 或帧边界重置。
- B 将局部窗口扩大到 1,024。计算块长度仍可独立配置。
- C 在 A 上加入已完成块的质量统计。
- D 在 A 上增加对已完成块摘要的因果 Transformer。每条 read 的块间状态由双方同步计算。
- 训练使用连续计算块。编解码使用相同的 FP32 逐位推理和整数 CDF 路径，帧内采用 read 间交错顺序。当前以往返正确性作为性能优化的基线。
- 每帧按连续 reads 组成，限制 read 数和 Q 数。单条超过 Q 预算的 read 单独成帧，仍使用同样的计算块。每个帧的原始 FASTQ side bytes 经 zlib 压缩，精确 Q 进入 C++ 32 位算术码流或常量模式。帧有 CRC，尾部验证整个解压后 FASTQ 的 SHA-256。
- 神经帧绑定 checkpoint SHA-256 和数值运行环境指纹。同一设备类型和支持的运行环境内使用同一预测路径。跨版本与跨设备文件移植需要在统一推理协议下另行验证。
- `quality_bpq` 使用实际质量 payload（含原生算术帧头），`net_quality_bpq` 另计全部容器帧头和校验。FASTQ side stream 和共享 checkpoint 体积另列。

比较 A/B/C/D 时固定数据划分、随机种子及有效训练 Q，报告各文件与长度分层的真实码流和吞吐。仓库测试命令为 `python -m unittest discover -s tests`。
