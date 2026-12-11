"""Build a readable experiment roadbook from stage records."""

from datetime import datetime, timedelta, timezone
import fcntl
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

BEIJING = timezone(timedelta(hours=8))
ROADBOOK = "experiment_roadbook.md"
STATUS = {
    "running": "运行中", "ready": "已就绪", "completed": "已完成",
    "interrupted": "已中断", "failed": "失败",
}


def timestamp():
    return datetime.now(BEIJING).isoformat(timespec="seconds")


def read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if default is None:
            raise
        return default


def atomic_text(path, text):
    with NamedTemporaryFile(dir=path.parent, prefix="." + path.name,
                            encoding="utf-8", mode="w", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(text)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, data):
    atomic_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def write_state(run, folder, state, **fields):
    path = folder / "status.json"
    record = read_json(path, {})
    record.update(fields, state=state, updated_at=timestamp())
    write_json(path, record)
    refresh(run)


def _status(record):
    return STATUS.get(record.get("state"), "待运行")


def _link(run, path, label):
    return f"[{label}]({path.relative_to(run).as_posix()})" if path.is_file() else "—"


def _scope(row):
    if "partitions" in row:
        return ((split, part["read_count"], part["quality_count"])
                for split, part in row["partitions"].items())
    return [(row["split"], row["read_count"], row["quality_count"])]


def refresh(run):
    with (run / ".roadbook.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        config = read_json(run / "effective_config.json")
        preparation = read_json(run / "prepare/status.json", {})
        sources = read_json(run / "partitions.json", {}).get("sources", [])
        training = config["training"]
        lines = [
            f'# {config["title"]}', "", config["purpose"], "",
            f'实验目录 `{run.name}` · 数据准备 **{_status(preparation)}**', "",
            f'使用随机初始化（种子 {training["seed"]}），计划训练 {training["epochs"]} 轮。'
            f'每轮按长度分桶混合训练来源，完整遍历训练 reads。'
            f'每批最多 {training["max_batch_reads"]} 条 reads，计算预算 {training["batch_tokens"]:,} 个位置，'
            f'学习率 {training["learning_rate"]:g}，设备 `{config["device"]}`，训练精度 `{training["precision"]}`。'
            '按验证集文件等权交叉熵选择 best checkpoint。', "",
            "[生效配置](effective_config.json) · [数据清单](sources.json) · "
            + _link(run, run / "source_version.json", "代码版本") + " · "
            + _link(run, run / "partitions.json", "实际划分"),
            "", "## 数据划分", "",
        ]
        if not sources:
            lines += ["等待数据准备结果。", ""]
        else:
            scope_names = {"train": "训练", "validation": "验证", "test": "测试", "benchmark": "编解码基准"}
            totals = {key: [0, 0] for key in scope_names}
            lines += ["| 来源 | 划分 | reads | Q 字符 |",
                      "| --- | --- | ---: | ---: |"]
            for source in sources:
                for split, reads, qualities in _scope(source):
                    lines.append(f'| {source["id"]} | {scope_names[split]} | {reads:,} | {qualities:,} |')
                    totals[split][0] += reads
                    totals[split][1] += qualities
            lines += ["", " · ".join(
                f"{scope_names[split]} {reads:,} 条 reads / {qualities:,} Q"
                for split, (reads, qualities) in totals.items() if reads
            ), ""]
        lines += [
            "## 训练进度", "",
            "训练和验证列为交叉熵，单位 bit/Q。Q 字符数和轮次只计已记录的轮。", "",
            "| 组别 | 模型（层 / 维 / 头） | 滑窗 / 块长 | 状态 | 完整轮 / 计划 | 最近轮 reads / Q | 训练 | 验证等权 | 验证加权 | best 轮 | 产物 |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        evaluations = []
        problems = [(None, "数据准备", preparation)]
        for variant, model in config["models"].items():
            train_dir = run / variant / "training"
            train_record = read_json(train_dir / "status.json", {})
            metrics = train_record.get("latest_epoch")
            result_dir = run / variant / "test"
            test_record = read_json(result_dir / "status.json", {})
            evaluations.append((variant, test_record, read_json(result_dir / "summary.json", {})))
            problems.extend([(variant, "训练", train_record), (variant, "测试", test_record)])
            progress = (
                f'{metrics["train_reads"]:,} / {metrics["train_symbols"]:,} | '
                f'{metrics["train_bits_per_q"]:.4f} | {metrics["validation_bits_per_q"]:.4f} | '
                f'{metrics["validation_micro_bits_per_q"]:.4f}'
                if metrics else "— | — | — | —"
            )
            links = [
                _link(run, train_dir / "stdout.log", "日志"),
                _link(run, train_dir / "checkpoints/metrics.jsonl", "逐轮指标"),
                _link(run, train_dir / "checkpoints/best.pt", "best.pt"),
                _link(run, train_dir / "checkpoints/last.pt", "last.pt"),
            ]
            lines.append(
                f'| {variant} | {model["num_layers"]} / {model["d_model"]} / {model["num_heads"]} | '
                f'{model["window"]} / {model["chunk_size"]} | {_status(train_record)} | '
                f'{train_record.get("complete_epochs", 0)} / {training["epochs"]} | {progress} | '
                f'{train_record.get("best_epoch", "—")} | {" · ".join(link for link in links if link != "—") or "—"} |'
            )
        lines += ["", "## 留出测试 BPQ", "",
                  "以 C++ 算术码流字节计算，包含质量帧头。每个来源独立编码。", "",
                  "| 组别 | 状态 | 已测文件 | checkpoint 轮次 | Q 加权 BPQ | 文件等权 BPQ | 结果 |",
                  "| --- | --- | ---: | ---: | ---: | ---: | --- |"]
        for variant, state, result in evaluations:
            weighted = f'{result["micro_bpq"]:.4f}' if result else "—"
            macro = f'{result["macro_bpq"]:.4f}' if result else "—"
            report = _link(run, run / variant / "test/by_source.csv", "逐文件结果")
            lines.append(
                f'| {variant} | {_status(state)} | {state.get("completed_files", 0)} | '
                f'{result.get("checkpoint_epoch", "—")} | {weighted} | {macro} | {report} |'
            )
        errors = [(variant, stage, record) for variant, stage, record in problems if "error" in record]
        if errors:
            lines += ["", "## 中断与异常", ""]
            for variant, stage, record in errors:
                error = " ".join(record["error"].splitlines())
                lines.append(f'- {record["updated_at"]} · {variant or "实验"} · {stage} · {error}')
        if (run / "notes.md").is_file():
            lines += ["", "[实验补充记录](notes.md)"]
        atomic_text(run / ROADBOOK, "\n".join(lines) + "\n")
