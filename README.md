# FASTQ quality compression experiments

The [ONT long-read implementation](longread_quality/README.md) has its own
data, model, training, and codec packages under `longread_quality/`.

## Code layout

The maintained implementation is organized by function under `codec/`:

| Directory | Contents |
| --- | --- |
| [`codec/models/`](codec/models/) | Transformer models, base/quality features, conditioning, checkpoint loading and saving |
| [`codec/data/`](codec/data/) | FASTQ records, training caches, dataset registry, block descriptions |
| [`codec/training/`](codec/training/) | Training loops, mixed-read sampling, losses, learning-rate control and loss curves |
| [`codec/adaptation/`](codec/adaptation/) | Per-file output heads, backbone updates, LoRA and adapter serialization |
| [`codec/coding/`](codec/coding/) | Encoding/decoding, containers, probability quantization and range coding |
| [`codec/priors/`](codec/priors/) | Historical probability models retained for old-container decoding |
| [`codec/diagnostics/`](codec/diagnostics/) | Evaluation, prediction reports and adaptation diagnostics |
| [`codec/experiments/`](codec/experiments/) | Training comparisons, ablations and benchmarks |
| [`codec/utils/`](codec/utils/) | Shared resource paths and compatibility for previous import paths |

Use the common command entry point to discover and run operations:

```bash
python -m codec --help
python -m codec encode --help
python -m codec decode --help
python -m codec train --help
python -m codec train-mixed --help
python -m codec build-native
```

New code should import from the functional packages, for example
`from codec.models.transformer import DirectQualityTransformer` and
`from codec.coding.encode import encode_fastq`. Previous imports such as
`codec.model` and commands such as `python -m codec.encode` continue to work
through one shared compatibility layer; implementations are not duplicated.
Existing commands in the experiment documents remain valid.

Data, model weights and experiment results stay in their existing locations.
`codec/native/` holds the C++ source and its build cache; `codec/document/`,
`codec/runs/` and `codec/output/` retain their previous locations. Shared paths
are defined in [`codec/utils/paths.py`](codec/utils/paths.py), so moving Python
modules does not change the default cache, model or output paths.

## No-SeqArc direct-quality path

The current production direction is the independent `codec/` package. It
reads direct-quality training caches built from FASTQ, predicts all Q0..Q41
symbols, and does not use SeqArc matrices, `q_hat`, residual features,
platform embeddings, or accession ids. Production encoding is now pure neural,
with optional per-file output-head fitting. Online priors/experts have been
retired from the encoder; their old containers remain decodable. The historical
Q-hat-conditioned experiments remain below for reproducibility.

Optional per-file output-head fitting is now available with `--finetune-head`:
freeze the backbone, cache a bounded prefix, fit only the output head,
and transmit an accepted FP32 head in a version-3 container. The decoder loads
the head without training. The default adaptation budget is 20 seconds with
cooperative checks, not a measured GPU guarantee. All encodes are neural-only;
`--adaptive-weights`, `--probability-profile`, and `--prior-*` are rejected. See
[codec/document/HEAD_ADAPTATION.md](codec/document/HEAD_ADAPTATION.md) for current commands,
fallback behavior, exact adapter reuse, and quality-plus-adapter byte accounting.
The default head is linear. `--head-type residual --head-residual-dim 32`
adds a small trainable GELU residual branch, keeping the same frozen backbone
and features. Its full parameters are embedded as adapter v2 inside container
v3; update the decoder as well. No separate adapter JSON is needed to decode.
The unsuccessful `--head-history-features` experiment has been retired. Its
training/encoding path and standalone feature module were removed; existing
adapter-v3 Q-history compatibility has also been removed.
`--head-cross-layer --head-cross-dim 16` optionally adds a small branch from
the frozen third Transformer block to the residual head (adapter v4). It caches
both layer representations for fitting and transmits the full head for decoding.
The original residual-only mode remains unchanged; compare measured time and
quality-plus-adapter bytes before adopting the extra branch.
`--head-lora` optionally adapts fourth-block Q/V with rank-4 LoRA after the
cross-layer head warm-up, under the same total time budget. Its schema-v6
adapter embeds the head and low-rank factors; both codec ends canonically merge
the factors into the base attention weights. The unsuccessful sequence branch,
its CLI switch, and adapter-v5 support have been removed (old experiment code
remains in Git commit `d73c8b8`).
The 8000-read LoRA pilot showed a small gain over 1000 head updates but was
weaker than spending the same time budget on additional head-only updates;
it is experimental and remains disabled by default.

`--finetune-head --finetune-last-layers 2 --head-max-seconds 0` additionally
fits the final two Transformer blocks and final norm, with a bounded sample
from across the input file, validation-based selection, and no time deadline.
Its exact FP32 updates are losslessly XOR-differenced against the shared base,
compressed, and transmitted as adapter v7. The best validated trained state
is always used; predicted savings and weight cost never trigger a return to
the warm-up head. Weight storage is included in final quality-plus-adapter bytes. See
[codec/document/HEAD_ADAPTATION.md](codec/document/HEAD_ADAPTATION.md#dense-final-layer-adaptation)
for the 4-layer-80k command and reporting fields.

Add `--backbone-lora-rank 8` to adapt those selected blocks with independent
Q/K/V/O and both FFN low-rank updates instead of dense weights. Final norm and
output head also train; other backbone parameters stay frozen. Adapter v8
transmits compressed FP32 factors and norm values and canonically merges the
updates before coding. Rank 8 adds 231424 raw bytes for two D=256/FF=512 blocks
and final norm, excluding the head. It uses the same whole-file sample, best
validation state, and always-use policy. Predicted savings and weight cost
are diagnostics; actual compression determines the result. See the
[multi-layer LoRA command](codec/document/HEAD_ADAPTATION.md#multi-layer-lora-adaptation).

The opt-in `--quantizer floor` uses CPU float64 floor frequencies
without largest-remainder sorting, variable per-position totals, and direct
symbol intervals on the encoder. The default largest-remainder path remains
available for paired comparisons and old files remain decodable. See
[codec/document/FAST_QUANTIZATION.md](codec/document/FAST_QUANTIZATION.md) for the 2000-update
compression command, protocol and small-sample timing results.

Every encode also writes a sibling `<output-stem>.predictions.txt` with the
final adapted model's whole-file top-1 accuracy, rank fractions, ten bins of
probability assigned to the true Q, and read-position statistics for true-Q
probability at most 0.3. Existing commands need no new flag;
see [prediction report format](codec/document/PREDICTION_REPORT.md).

Opt-in `--block-quality-features` training supplies a paid 16-byte quality
description per fixed block of 256 contiguous reads. It supports continued
expanded20 training, a matched constant-feature control, and lossless v6
containers. See [block-feature training](codec/document/BLOCK_QUALITY_FEATURES.md).

Stage B uses strictly shifted previous quality, causal Q-mer histories for
`k=2,3,4`, complete decoder-known base reads, position/read length, and an
active mask. `forward_full` performs causal teacher-forced prediction for
training and encoding; `forward_step` recomputes the prefix for one decode
cycle. Checkpoint selection uses only the held-out suffix of the ten training
files. The nine unseen files never participate in selection.

Current training defaults to batch 256, strictly equal per-dataset batch counts,
and persistent shuffled blocks without replacement (including the final short
block). `best.pt` uses validation dataset-macro bits/Q. Full sampler rules,
coverage calculations, checkpoint resume instructions, and the **40,000-step
and 70,320-step formal training commands** are in
[codec/document/TRAINING_SAMPLER.md](codec/document/TRAINING_SAMPLER.md).

The expanded20 baseline adds ten audited training sources while keeping
platform-family batch weights at 3:5:1:1; see
[codec/document/TRAINING_EXPANDED20.md](codec/document/TRAINING_EXPANDED20.md).
Five independent 4-layer architecture experiments (FFN1024, D384, dilated base
CNN, SwiGLU, and causal quality-prefix statistics) use the same 200,000-update
expanded20 training recipe. Their standalone commands and grouped result paths
are in [codec/document/TRAINING_ARCHITECTURE_EXPERIMENTS.md](codec/document/TRAINING_ARCHITECTURE_EXPERIMENTS.md).
Two further independent experiments add learned relative attention distances or
a lightweight bidirectional base encoder with cross-attention in the Q decoder.
Both train from scratch on expanded20 with the same 200,000-update budget; see
[conditioning experiment commands](codec/document/TRAINING_CONDITIONING_EXPERIMENTS.md).
To compare suffix LoRA with full fine-tuning from the same pretrained model,
warm head and fixed read split, see
[codec/document/ADAPTATION_DIAGNOSTIC.md](codec/document/ADAPTATION_DIAGNOSTIC.md).
This probability diagnostic records training/validation curves without
encoding the complete file.
Completed full-model diagnostic runs can be evaluated with parameter-group
reversions using [codec/document/ADAPTATION_ABLATION.md](codec/document/ADAPTATION_ABLATION.md).
To compare saved base/LoRA/Full models on fresh reads excluded from all fitting
and selection pools, see the [per-symbol code-length diagnostic](codec/document/CODE_LENGTH_DIAGNOSTIC.md).
It reports code lengths by cycle, Q, quality transition and file block without
retraining or complete-file compression.
Weights-only ordinary/first-order adapter-aware continuation commands, matched
data accounting and the limits of the short-adaptation validation proxy are in
[codec/document/TRAINING_ADAPTATION_AB.md](codec/document/TRAINING_ADAPTATION_AB.md).

Four-layer continuation with original versus training-only quality-mode source
sampling, exact matched loss-token/update budgets and strict recovery is in
[codec/document/TRAINING_SAMPLING_AB.md](codec/document/TRAINING_SAMPLING_AB.md).

Saved v8 adapters can reduce parameter precision and optionally compress their
container metadata; see [codec/document/ADAPTER_COMPACTION.md](codec/document/ADAPTER_COMPACTION.md)
for commands, exact storage accounting, and runtime validation limits.

The earlier 4/6-layer compression-ratio comparison continues the existing 4-layer model
to 80,000 total updates and trains a 6-layer, 3,297,946-parameter model from
scratch for 80,000 updates. Both use 40 epochs of 2,000 steps. See the sampler
document for commands, validation-driven LR reduction, optional early stopping
and exact checkpoint continuation. The fixed-budget commands disable stopping.

Historical completed batch-64 run command (the old sampler behavior is retained
in its original code commit, not selected by the current command):

```bash
CUDA_VISIBLE_DEVICES=0 python -m codec.train \
  --cache-dir data/2nd/training_cache \
  --epochs 20 \
  --steps-per-epoch 2000 \
  --batch-reads 64 \
  --train-fraction 0.9 \
  --validation-max-reads-per-file 5000 \
  --num-layers 4 \
  --output-dir codec/runs/direct_quality_no_seqarc_qmer234_baseconv357_b64_e20_v2
```

The run directory contains `best.pt`, `last.pt`, `run_config.json`,
`training_log.jsonl`, and `sampling_statistics.json`. The statistics file
records the cumulative count and proportion of batches selected from every
platform family and dataset.

The 19-dataset evaluation uses direct-quality caches for the nine unseen files
as well. Create the missing caches once if only the ten training caches exist:

```bash
python -m codec.training_cache \
  data/2nd/CNR0066422_1.head2M.fastq.gz \
  data/2nd/CNR0847462_1.head2M.fastq.gz \
  data/2nd/CNR1261866_1.head2M.fastq.gz \
  data/2nd/SRR3066199_1.head2M.fastq.gz \
  data/2nd/SRR13114615_1.head2M.fastq.gz \
  data/2nd/SRR10965088_1.head2M.fastq.gz \
  data/2nd/SRR29287266_1.head2M.fastq.gz \
  data/2nd/SRR835803_2.head2M.fastq.gz \
  data/2nd/SRR1238539.head2M.fastq.gz
```

Then evaluate every read in the train, validation, unseen-dataset, and
unseen-instrument groups:

```bash
CUDA_VISIBLE_DEVICES=0 python -m codec.evaluate \
  codec/runs/direct_quality_no_seqarc_qmer234_baseconv357_b64_e20_v2/best.pt \
  --cache-dir data/2nd/training_cache \
  --batch-reads 64 \
  --max-reads-per-split 0
```

The report contains per-file theoretical bits/Q, dataset macro average,
symbol-weighted micro average, platform-family macro average, and the worst
dataset for each requested group.

Stage C implements deterministic 42-class probability quantization and an
independent, single-stream 32-bit integer range coder. The default quantizer
total is `2^16`; exact rounding, tie-breaking, stream framing, finalization,
and termination rules are documented in `codec/document/RANGE_CODER_FORMAT.md`. A
non-neural adaptive quality histogram has a tested encode/decode round trip.
The Stage C modules themselves remain independent of the neural model.

Stage D connects the trained model to the quantizer and single range stream,
while keeping training caches out of the runtime codec. The encoder accepts
`.fastq`, `.fq`, `.fastq.gz`, and `.fq.gz`. Encode a FASTQ:

The encoder uses a bit-exact range batch loop, without expert fusion, count
updates or weight feedback. Neural-only diagnostic bits default to `null`; enable them with
`--report-neural-only-bits` when needed. Final quantized bits remain enabled.
See [encoder speed notes](codec/document/ENCODING_SPEED.md) for compatibility and timings.
The command below uses the historical checkpoint; substitute your new `best.pt`
and a new output filename when evaluating retraining.

The [fusion evaluation](codec/document/FUSION_VALIDATION.md),
[running delta](codec/document/RUNNING_DELTA.md), and [adaptive weights](codec/document/ADAPTIVE_WEIGHTS.md)
documents describe historical experiments, not current encoder options.
Old v3 batch runners that pass expert flags must not be reused or resumed as
neural runs; the encoder rejects these flags instead of silently changing a run.

```bash
CUDA_VISIBLE_DEVICES=0 python -m codec.encode \
  data/2nd/ERR2755197_1.head2M.fastq.gz \
  output/ERR2755197.fqdc \
  codec/runs/direct_quality_no_seqarc_qmer234_baseconv357_b64_e20_v2/best.pt \
  --device cuda \
  --batch-reads 256
```

Decode either to plain FASTQ or to a new gzip member:

```bash
CUDA_VISIBLE_DEVICES=0 python -m codec.decode \
  output/ERR2755197.fqdc \
  output/ERR2755197.restored.fastq.gz \
  codec/runs/direct_quality_no_seqarc_qmer234_baseconv357_b64_e20_v2/best.pt \
  --device cuda \
  --batch-reads 256
```

Both commands show progress on stderr and emit JSON statistics on stdout;
`--no-progress` disables the progress bar. Decode requires the exact checkpoint
SHA-256 and the batch size stored in the container. The decompressed output is
verified against the source FASTQ SHA-256 before it is atomically published.
The format and lossless boundary are specified in `codec/document/CONTAINER_FORMAT.md`.
The online count tables, strict completed-batch update boundary, hierarchical
backoff equations, neural fusion, defaults, and metadata contract are specified
in `codec/document/ONLINE_PRIOR_FORMAT.md`.
The runtime codec defaults to 256 reads per batch. This does not require a new
checkpoint: training batch size is not part of the model architecture. Existing
containers that store a 64-read grouping remain decodable by passing
`--batch-reads 64`.

The JSON reports expose the two quality-path timings needed for optimization.
`quality_model_prediction_seconds` measures completed neural forward work.
`quality_entropy_coding_seconds` on encode and
`quality_entropy_decoding_seconds` on decode include logit transfer, integer CDF
quantization, and range-coder processing. `encode_seconds`/`decode_seconds`
remain the whole-command wall times. CUDA is synchronized at model timing
boundaries, so model timings represent completed device work rather than only
asynchronous kernel launch time.

Production encode uses one parallel `forward_full` call per batch. Decode uses
one batched `forward_step` call per cycle, predicting that cycle for all active
reads before the single range stream is consumed in cycle-major order. The
expensive full/step CDF cross-check is disabled by default after being covered
by tests. Pass `--verify-cdf` on a small input to run the old per-batch debug
check when validating a new model or runtime environment.

The production entropy path transfers logits to CPU once per encode batch (or
once per decode cycle), applies the documented float64 largest-remainder
quantizer to all active rows as one NumPy batch, computes theoretical bits in
bulk, and passes prevalidated integer intervals to the range coder. Public
standalone quantizer/range-coder calls retain strict input validation; the
trusted codec path avoids repeating the same 43-entry CDF checks per symbol.

New encodes use no probability profile: without an accepted adapter they use
container version 1; with an accepted adapter they use version 3 and a null
profile. The public Python encoder also has no expert configuration argument.
Expert implementations and a private fixture encoder remain solely for
historical diagnostics and decoder regression coverage. Previously generated
version-2/v3 expert containers retain their exact decoding protocol.

Encode JSON statistics report final neural quantized theoretical bits and
bits/Q in `quantized_theoretical_bits` and
`quantized_theoretical_bits_per_quality`. With the diagnostic flag they also report
float64 stable-softmax neural-only CE in `neural_only_theoretical_bits` and
`neural_only_theoretical_bits_per_quality`, avoiding a second expensive integer
CDF construction. Removing experts does not remove integer CDF quantization or
range coding; these remain significant CPU costs.

## Historical Q-hat-conditioned pipeline

The historical pipeline defaults to direct 42-class body-quality prediction
(`Q0..Q41`) while retaining the fixed 95-column SeqArc H5 input and the
feature set that produced the best qhat-only residual result. Unlike
`../fastq_quality_direct`, this experiment still reads the quality-model H5,
uses `q_hat`, and retains decoded residual history and residual-mer features.

The current default target is the true quality id:

```text
q_hat_i = argmax P0_i(q)
r_j = q_j - q_hat_j, for already decoded positions j < i
P_model(q_true_i | q_hat_i, position, bases, decoded q/r history before i)
```

The H5 training tool supports only `qhat_only`: the matrix supplies q_hat
and report-only baseline probabilities, not probability-summary inputs.

The two alphabets are deliberately separate. `/freqs` remains `[N, 95]`, and
`q_hat` is still the argmax of all 95 upstream columns. The direct model output
and optional file histogram default to 42 classes. `--quality-alphabet-size`
can restore 95-class training, and old checkpoints without this config field
are inferred from their saved `output_dim`.

For new Q0..Q41 experiments, pass `--quality-alphabet-size 42` explicitly in
saved run commands even though it is the default. Historical reproduction
commands below use `--quality-alphabet-size 95` because their reported
checkpoints and metrics predate the 42-class change.

## Input features

The current `qhat_only` experiment uses:

```text
relative position in the read
normalized read length
q_hat embedding
previous decoded quality embedding
previous decoded residual embedding
Q-mer history embeddings for k = 2,3,4
Residual-mer history embeddings for k = 2,3,4
bidirectional local base context from complete DNA read
```

Retired exact-lag, full/compact-prior and platform-embedding implementations
have been removed. Historical checkpoints using these inputs are rejected;
qhat-only checkpoints without them and the independent `codec` model remain
supported. No datasets or existing artifacts are removed.

## Registered multi-platform datasets

`dataset_registry.py` keeps dataset selection separate from HDF5 batching. It
registers the following instrument selections under `data/`:

```text
novaseq       -> HG001/HG002/HG003 plus NA12891, Illumina
novaseq_hg    -> HG001/HG002/HG003 training subset, Illumina
nextseq2000   -> three NextSeq 2000 files, Illumina
dnbseq_t7     -> two DNBSEQ-T7 files, BGI/MGI
mgiseq2000    -> two MGISEQ-2000 files, BGI/MGI
```

The group aliases are:

```text
illumina -> novaseq,nextseq2000
bgi_mgi  -> dnbseq_t7,mgiseq2000
mixed    -> all four datasets
```

Training, prediction, and sidecar preparation accept `--datasets` and
`--data-root`. Positional H5 inputs remain supported for historical runs, but
cannot be combined with `--datasets`. Registered paths are explicit, so the
legacy `h5/` directory discovery remains restricted to SRR/ERR files.

Generate and validate the registered base sidecars once:

```bash
python prepare_base_sidecars.py --datasets mixed --data-root data
```

The legacy eleven unique files each contain 250,000 reads. The existing sampler
is unchanged: it selects files in proportion to their training-read counts,
which is exactly uniform across equal-sized selected files.

### Five-platform matrix single-platform experiment

The 30 files under `data/matrix/` are registered as fixed three-file training
sets and six-file evaluation sets. Each `*_all` group expands to its three
training files first and its three held-out files second:

```text
matrix_dnbseq_t7_train       -> ERR15766980, SRR30041373, SRR30917699
matrix_dnbseq_t7_all         -> train + SRR31204453, SRR32293491, ERR15801889
matrix_nextseq2000_train     -> ERR12916630, SRR38425641, ERR15158516
matrix_nextseq2000_all       -> train + SRR27385067, SRR29436245, ERR16794678
matrix_novaseq6000_train     -> ERR10746686, ERR11454184, ERR16748054
matrix_novaseq6000_all       -> train + ERR16822574, SRR11411692, ERR3989434
matrix_novaseq_x_plus_train  -> DRR917081, SRR36865461, SRR29727531
matrix_novaseq_x_plus_all    -> train + SRR36237671, SRR30693652, SRR37380935
matrix_mgiseq_g400_train     -> ERR13433159, SRR13142212, SRR31071044
matrix_mgiseq_g400_all       -> train + SRR33170689, SRR31781315, SRR32083931
```

`matrix_mixed_train` is the union of the five fixed training sets, and
`matrix_all` contains all 30 files for later mixed-platform experiments.
Create all sidecars before starting any of the five runs:

```bash
python prepare_base_sidecars.py \
  --datasets matrix_all \
  --data-root data \
  --output-dir data/matrix/base_sidecars
```

All five runs use direct `Q0..Q41` prediction and the file-quality-distribution
prior. With three equal-read-count files, 1950 steps per epoch retains the
previous target of 650 sampled batches per file per epoch. Prediction uses
`--split all` so each output CSV contains all positions from the three training
files and all three held-out files. Training-file rows are fitting diagnostics,
not independent generalization results.

```bash
# GPU 0: DNBSEQ-T7
CUDA_VISIBLE_DEVICES=0 python train_sequence_residual_transformer.py \
  --datasets matrix_dnbseq_t7_train --data-root data \
  --epochs 15 --steps-per-epoch 1950 \
  --batch-reads 64 --eval-batch-reads 64 --eval-max-reads-per-file 5000 \
  --num-layers 4 --prediction-target quality --quality-alphabet-size 42 \
  --prior-feature-mode qhat_only --qmer-ks 2,3,4 --rmer-ks 2,3,4 \
  --base-sidecar-dir data/matrix/base_sidecars --base-conv-kernels 3,5,7 \
  --output-parameterization direct_logits --quality-distribution-prior \
  --quality-distribution-embed-dim 32 --quality-distribution-hidden-dim 64 \
  --quality-delta-limit 4 \
  --output-dir runs/matrix_single_qdistprior_q0_q41_20260903/dnbseq_t7

CUDA_VISIBLE_DEVICES=0 python predict_sequence_residual_transformer.py \
  runs/matrix_single_qdistprior_q0_q41_20260903/dnbseq_t7/best.pt \
  --datasets matrix_dnbseq_t7_all --data-root data --split all \
  --batch-reads 64 --base-sidecar-dir data/matrix/base_sidecars \
  --output-csv runs/matrix_single_qdistprior_q0_q41_20260903/dnbseq_t7/predict_all_six.csv

# GPU 1: NextSeq 2000
CUDA_VISIBLE_DEVICES=1 python train_sequence_residual_transformer.py \
  --datasets matrix_nextseq2000_train --data-root data \
  --epochs 15 --steps-per-epoch 1950 \
  --batch-reads 64 --eval-batch-reads 64 --eval-max-reads-per-file 5000 \
  --num-layers 4 --prediction-target quality --quality-alphabet-size 42 \
  --prior-feature-mode qhat_only --qmer-ks 2,3,4 --rmer-ks 2,3,4 \
  --base-sidecar-dir data/matrix/base_sidecars --base-conv-kernels 3,5,7 \
  --output-parameterization direct_logits --quality-distribution-prior \
  --quality-distribution-embed-dim 32 --quality-distribution-hidden-dim 64 \
  --quality-delta-limit 4 \
  --output-dir runs/matrix_single_qdistprior_q0_q41_20260903/nextseq2000

CUDA_VISIBLE_DEVICES=1 python predict_sequence_residual_transformer.py \
  runs/matrix_single_qdistprior_q0_q41_20260903/nextseq2000/best.pt \
  --datasets matrix_nextseq2000_all --data-root data --split all \
  --batch-reads 64 --base-sidecar-dir data/matrix/base_sidecars \
  --output-csv runs/matrix_single_qdistprior_q0_q41_20260903/nextseq2000/predict_all_six.csv

# GPU 2: NovaSeq 6000
CUDA_VISIBLE_DEVICES=2 python train_sequence_residual_transformer.py \
  --datasets matrix_novaseq6000_train --data-root data \
  --epochs 15 --steps-per-epoch 1950 \
  --batch-reads 64 --eval-batch-reads 64 --eval-max-reads-per-file 5000 \
  --num-layers 4 --prediction-target quality --quality-alphabet-size 42 \
  --prior-feature-mode qhat_only --qmer-ks 2,3,4 --rmer-ks 2,3,4 \
  --base-sidecar-dir data/matrix/base_sidecars --base-conv-kernels 3,5,7 \
  --output-parameterization direct_logits --quality-distribution-prior \
  --quality-distribution-embed-dim 32 --quality-distribution-hidden-dim 64 \
  --quality-delta-limit 4 \
  --output-dir runs/matrix_single_qdistprior_q0_q41_20260903/novaseq6000

CUDA_VISIBLE_DEVICES=2 python predict_sequence_residual_transformer.py \
  runs/matrix_single_qdistprior_q0_q41_20260903/novaseq6000/best.pt \
  --datasets matrix_novaseq6000_all --data-root data --split all \
  --batch-reads 64 --base-sidecar-dir data/matrix/base_sidecars \
  --output-csv runs/matrix_single_qdistprior_q0_q41_20260903/novaseq6000/predict_all_six.csv

# GPU 3: NovaSeq X Plus
CUDA_VISIBLE_DEVICES=3 python train_sequence_residual_transformer.py \
  --datasets matrix_novaseq_x_plus_train --data-root data \
  --epochs 15 --steps-per-epoch 1950 \
  --batch-reads 64 --eval-batch-reads 64 --eval-max-reads-per-file 5000 \
  --num-layers 4 --prediction-target quality --quality-alphabet-size 42 \
  --prior-feature-mode qhat_only --qmer-ks 2,3,4 --rmer-ks 2,3,4 \
  --base-sidecar-dir data/matrix/base_sidecars --base-conv-kernels 3,5,7 \
  --output-parameterization direct_logits --quality-distribution-prior \
  --quality-distribution-embed-dim 32 --quality-distribution-hidden-dim 64 \
  --quality-delta-limit 4 \
  --output-dir runs/matrix_single_qdistprior_q0_q41_20260903/novaseq_x_plus

CUDA_VISIBLE_DEVICES=3 python predict_sequence_residual_transformer.py \
  runs/matrix_single_qdistprior_q0_q41_20260903/novaseq_x_plus/best.pt \
  --datasets matrix_novaseq_x_plus_all --data-root data --split all \
  --batch-reads 64 --base-sidecar-dir data/matrix/base_sidecars \
  --output-csv runs/matrix_single_qdistprior_q0_q41_20260903/novaseq_x_plus/predict_all_six.csv

# GPU 0, after the DNBSEQ-T7 run finishes: MGISEQ-2000 / DNBSEQ-G400 family
CUDA_VISIBLE_DEVICES=0 python train_sequence_residual_transformer.py \
  --datasets matrix_mgiseq_g400_train --data-root data \
  --epochs 15 --steps-per-epoch 1950 \
  --batch-reads 64 --eval-batch-reads 64 --eval-max-reads-per-file 5000 \
  --num-layers 4 --prediction-target quality --quality-alphabet-size 42 \
  --prior-feature-mode qhat_only --qmer-ks 2,3,4 --rmer-ks 2,3,4 \
  --base-sidecar-dir data/matrix/base_sidecars --base-conv-kernels 3,5,7 \
  --output-parameterization direct_logits --quality-distribution-prior \
  --quality-distribution-embed-dim 32 --quality-distribution-hidden-dim 64 \
  --quality-delta-limit 4 \
  --output-dir runs/matrix_single_qdistprior_q0_q41_20260903/mgiseq_g400

CUDA_VISIBLE_DEVICES=0 python predict_sequence_residual_transformer.py \
  runs/matrix_single_qdistprior_q0_q41_20260903/mgiseq_g400/best.pt \
  --datasets matrix_mgiseq_g400_all --data-root data --split all \
  --batch-reads 64 --base-sidecar-dir data/matrix/base_sidecars \
  --output-csv runs/matrix_single_qdistprior_q0_q41_20260903/mgiseq_g400/predict_all_six.csv
```

### Illumina versus BGI/MGI mixing experiment

The three runs below intentionally disable compact prior and platform
embedding. They differ only in the registered training data. The mixed run
uses twice as many steps per epoch so each file receives the same expected
training exposure and its total optimizer budget matches the two separate
models combined.

```bash
# Terminal/GPU 0: Illumina-only
CUDA_VISIBLE_DEVICES=0 python train_sequence_residual_transformer.py \
  --datasets illumina \
  --data-root data \
  --epochs 15 \
  --steps-per-epoch 2600 \
  --batch-reads 64 \
  --eval-batch-reads 64 \
  --eval-max-reads-per-file 5000 \
  --num-layers 4 \
  --prediction-target quality \
  --quality-alphabet-size 95 \
  --prior-feature-mode qhat_only \
  --qmer-ks 2,3,4 \
  --rmer-ks 2,3,4 \
  --base-sidecar-dir data/base_sidecars \
  --base-conv-kernels 3,5,7 \
  --output-parameterization direct_logits \
  --output-dir runs/platform_mixing_20260819/illumina_only

# Terminal/GPU 1: BGI/MGI-only
CUDA_VISIBLE_DEVICES=1 python train_sequence_residual_transformer.py \
  --datasets bgi_mgi \
  --data-root data \
  --epochs 15 \
  --steps-per-epoch 2600 \
  --batch-reads 64 \
  --eval-batch-reads 64 \
  --eval-max-reads-per-file 5000 \
  --num-layers 4 \
  --prediction-target quality \
  --quality-alphabet-size 95 \
  --prior-feature-mode qhat_only \
  --qmer-ks 2,3,4 \
  --rmer-ks 2,3,4 \
  --base-sidecar-dir data/base_sidecars \
  --base-conv-kernels 3,5,7 \
  --output-parameterization direct_logits \
  --output-dir runs/platform_mixing_20260819/bgi_mgi_only

# Terminal/GPU 2: all four instruments, equal per-file exposure
CUDA_VISIBLE_DEVICES=2 python train_sequence_residual_transformer.py \
  --datasets mixed \
  --data-root data \
  --epochs 15 \
  --steps-per-epoch 5200 \
  --batch-reads 64 \
  --eval-batch-reads 64 \
  --eval-max-reads-per-file 5000 \
  --num-layers 4 \
  --prediction-target quality \
  --quality-alphabet-size 95 \
  --prior-feature-mode qhat_only \
  --qmer-ks 2,3,4 \
  --rmer-ks 2,3,4 \
  --base-sidecar-dir data/base_sidecars \
  --base-conv-kernels 3,5,7 \
  --output-parameterization direct_logits \
  --output-dir runs/platform_mixing_20260819/mixed
```

After training, every checkpoint is evaluated on the same held-out 20% of all
eight files:

```bash
CUDA_VISIBLE_DEVICES=0 python predict_sequence_residual_transformer.py \
  runs/platform_mixing_20260819/illumina_only/best.pt \
  --datasets mixed \
  --data-root data \
  --batch-reads 64 \
  --base-sidecar-dir data/base_sidecars \
  --output-csv runs/platform_mixing_20260819/illumina_only/predict_mixed_test.csv

CUDA_VISIBLE_DEVICES=1 python predict_sequence_residual_transformer.py \
  runs/platform_mixing_20260819/bgi_mgi_only/best.pt \
  --datasets mixed \
  --data-root data \
  --batch-reads 64 \
  --base-sidecar-dir data/base_sidecars \
  --output-csv runs/platform_mixing_20260819/bgi_mgi_only/predict_mixed_test.csv

CUDA_VISIBLE_DEVICES=2 python predict_sequence_residual_transformer.py \
  runs/platform_mixing_20260819/mixed/best.pt \
  --datasets mixed \
  --data-root data \
  --batch-reads 64 \
  --base-sidecar-dir data/base_sidecars \
  --output-csv runs/platform_mixing_20260819/mixed/predict_mixed_test.csv
```

### Instrument-transfer experiment

These three runs test transfer between instruments after the platform-family
experiment. A single-instrument run contains two files, so it uses 1300 steps
per epoch. This preserves the same expected exposure per file as the previous
four-file specialist runs with 2600 steps per epoch. NextSeq 2000 is not used
as a training-only group because one of its two files contains only one true
quality id.

```bash
# Terminal/GPU 0: train NovaSeq only
CUDA_VISIBLE_DEVICES=0 python train_sequence_residual_transformer.py \
  --datasets novaseq \
  --data-root data \
  --epochs 15 \
  --steps-per-epoch 1300 \
  --batch-reads 64 \
  --eval-batch-reads 64 \
  --eval-max-reads-per-file 5000 \
  --num-layers 4 \
  --prediction-target quality \
  --quality-alphabet-size 95 \
  --prior-feature-mode qhat_only \
  --qmer-ks 2,3,4 \
  --rmer-ks 2,3,4 \
  --base-sidecar-dir data/base_sidecars \
  --base-conv-kernels 3,5,7 \
  --output-parameterization direct_logits \
  --output-dir runs/instrument_transfer_20260820/novaseq_only

# Terminal/GPU 1: train DNBSEQ-T7 only
CUDA_VISIBLE_DEVICES=1 python train_sequence_residual_transformer.py \
  --datasets dnbseq_t7 \
  --data-root data \
  --epochs 15 \
  --steps-per-epoch 1300 \
  --batch-reads 64 \
  --eval-batch-reads 64 \
  --eval-max-reads-per-file 5000 \
  --num-layers 4 \
  --prediction-target quality \
  --quality-alphabet-size 95 \
  --prior-feature-mode qhat_only \
  --qmer-ks 2,3,4 \
  --rmer-ks 2,3,4 \
  --base-sidecar-dir data/base_sidecars \
  --base-conv-kernels 3,5,7 \
  --output-parameterization direct_logits \
  --output-dir runs/instrument_transfer_20260820/dnbseq_t7_only

# Terminal/GPU 2: train MGISEQ-2000 only
CUDA_VISIBLE_DEVICES=2 python train_sequence_residual_transformer.py \
  --datasets mgiseq2000 \
  --data-root data \
  --epochs 15 \
  --steps-per-epoch 1300 \
  --batch-reads 64 \
  --eval-batch-reads 64 \
  --eval-max-reads-per-file 5000 \
  --num-layers 4 \
  --prediction-target quality \
  --quality-alphabet-size 95 \
  --prior-feature-mode qhat_only \
  --qmer-ks 2,3,4 \
  --rmer-ks 2,3,4 \
  --base-sidecar-dir data/base_sidecars \
  --base-conv-kernels 3,5,7 \
  --output-parameterization direct_logits \
  --output-dir runs/instrument_transfer_20260820/mgiseq2000_only
```

Evaluate each checkpoint on the full held-out 20% of its target instrument:

```bash
CUDA_VISIBLE_DEVICES=0 python predict_sequence_residual_transformer.py \
  runs/instrument_transfer_20260820/novaseq_only/best.pt \
  --datasets nextseq2000 \
  --data-root data \
  --batch-reads 64 \
  --base-sidecar-dir data/base_sidecars \
  --output-csv runs/instrument_transfer_20260820/novaseq_only/predict_nextseq2000_test.csv

CUDA_VISIBLE_DEVICES=1 python predict_sequence_residual_transformer.py \
  runs/instrument_transfer_20260820/dnbseq_t7_only/best.pt \
  --datasets mgiseq2000 \
  --data-root data \
  --batch-reads 64 \
  --base-sidecar-dir data/base_sidecars \
  --output-csv runs/instrument_transfer_20260820/dnbseq_t7_only/predict_mgiseq2000_test.csv

CUDA_VISIBLE_DEVICES=2 python predict_sequence_residual_transformer.py \
  runs/instrument_transfer_20260820/mgiseq2000_only/best.pt \
  --datasets dnbseq_t7 \
  --data-root data \
  --batch-reads 64 \
  --base-sidecar-dir data/base_sidecars \
  --output-csv runs/instrument_transfer_20260820/mgiseq2000_only/predict_dnbseq_t7_test.csv
```

Query the true-quality distribution of one or more explicit HDF5 files. Each
file is reported separately under its basename, with a blank line between
files. Only quality ids that occur are printed, in ascending order. Each entry
is `Q<quality_id> <percentage>`, with four decimal places and a percent sign.
Seven entries are printed per line, separated by tabs:

```bash
python query_quality_distribution.py \
  data/h5/subset_HG001_1.fq.gz.qual_model.h5 \
  data/h5/subset_HG002_1.fq.gz.qual_model.h5
```

Query quality-value distributions directly from the second-generation FASTQ
collection. By default the script reads `data/2nd/sequencing_platform_details.xlsx`
and reports every row whose species is `Homo sapiens`. The title of each section
is the sequencing-platform label followed by the accession; nonzero quality ids
are printed six per line. By default only the first 500,000 FASTQ records—and
therefore the first 500,000 quality lines—of each dataset are counted. Progress
goes to stderr, so stdout can be redirected to a report file without contamination:

```bash
python query_fastq_quality_distribution.py \
  > data/2nd/homo_sapiens_quality_distribution.txt
```

Pass one or more accessions (or FASTQ filenames) to query those datasets. An
explicit selection is not restricted by species:

```bash
python query_fastq_quality_distribution.py SRR10965088

python query_fastq_quality_distribution.py \
  SRR10965088 SRR545957 ERR038698
```

Use `--max-reads` only when a different sampling size is needed:

```bash
python query_fastq_quality_distribution.py SRR10965088 --max-reads 100000
```

### File-quality-distribution prior with bounded neural correction

The optional `--quality-distribution-prior` mode computes one full-body true
quality histogram per HDF5 file, applies add-one smoothing, and caches its 42
natural-log probabilities. A `42 -> 64 -> 32` MLP supplies a file-level
distribution embedding to every position. The zero-initialized output head
predicts a bounded correction:

```text
delta = 4 * tanh(raw_delta / 4)
final_logits = log(file_quality_distribution) + delta
```

Thus every delta logit is in `[-4, 4]`, and an untrained model exactly
reproduces the add-one-smoothed file histogram. Training and prediction report
the histogram-only bits as a separate reference. The distribution is assumed
to be transmitted in a future file header; its header cost is not included in
the current body-quality metrics.

### HG001-HG003 NovaSeq-only transfer experiment

The `novaseq_hg` selection contains only HG001, HG002, and HG003 for
training. The broader `novaseq` evaluation selection additionally includes
NA12891. `nextseq2000` contains SRR15731087, SRR22228918, and SRR15731080.
All training files have equal read counts, and 1950 steps preserve the prior
expected exposure of 650 batches per file per epoch.

```bash
CUDA_VISIBLE_DEVICES=0 python train_sequence_residual_transformer.py \
  --datasets novaseq_hg \
  --data-root data \
  --epochs 15 \
  --steps-per-epoch 1950 \
  --batch-reads 64 \
  --eval-batch-reads 64 \
  --eval-max-reads-per-file 5000 \
  --num-layers 4 \
  --prediction-target quality \
  --quality-alphabet-size 95 \
  --prior-feature-mode qhat_only \
  --qmer-ks 2,3,4 \
  --rmer-ks 2,3,4 \
  --base-sidecar-dir data/base_sidecars \
  --base-conv-kernels 3,5,7 \
  --output-parameterization direct_logits \
  --quality-distribution-prior \
  --quality-distribution-embed-dim 32 \
  --quality-distribution-hidden-dim 64 \
  --quality-delta-limit 4 \
  --output-dir runs/instrument_transfer_qdistprior_c4_hg123_20260827/novaseq_only

CUDA_VISIBLE_DEVICES=0 python predict_sequence_residual_transformer.py \
  runs/instrument_transfer_qdistprior_c4_hg123_20260827/novaseq_only/best.pt \
  --datasets novaseq,nextseq2000 \
  --data-root data \
  --batch-reads 64 \
  --base-sidecar-dir data/base_sidecars \
  --output-csv runs/instrument_transfer_qdistprior_c4_hg123_20260827/novaseq_only/predict_novaseq_nextseq2000_test.csv
```

The following runs repeat the three instrument-transfer experiments with the
distribution prior. Each two-file training group retains 1300 steps per epoch.

```bash
# Terminal/GPU 0: NovaSeq only
CUDA_VISIBLE_DEVICES=0 python train_sequence_residual_transformer.py \
  --datasets novaseq \
  --data-root data \
  --epochs 15 \
  --steps-per-epoch 1300 \
  --batch-reads 64 \
  --eval-batch-reads 64 \
  --eval-max-reads-per-file 5000 \
  --num-layers 4 \
  --prediction-target quality \
  --quality-alphabet-size 95 \
  --prior-feature-mode qhat_only \
  --qmer-ks 2,3,4 \
  --rmer-ks 2,3,4 \
  --base-sidecar-dir data/base_sidecars \
  --base-conv-kernels 3,5,7 \
  --output-parameterization direct_logits \
  --quality-distribution-prior \
  --quality-distribution-embed-dim 32 \
  --quality-distribution-hidden-dim 64 \
  --quality-delta-limit 4 \
  --output-dir runs/instrument_transfer_qdistprior_c4_20260826/novaseq_only

# Terminal/GPU 1: DNBSEQ-T7 only
CUDA_VISIBLE_DEVICES=1 python train_sequence_residual_transformer.py \
  --datasets dnbseq_t7 \
  --data-root data \
  --epochs 15 \
  --steps-per-epoch 1300 \
  --batch-reads 64 \
  --eval-batch-reads 64 \
  --eval-max-reads-per-file 5000 \
  --num-layers 4 \
  --prediction-target quality \
  --quality-alphabet-size 95 \
  --prior-feature-mode qhat_only \
  --qmer-ks 2,3,4 \
  --rmer-ks 2,3,4 \
  --base-sidecar-dir data/base_sidecars \
  --base-conv-kernels 3,5,7 \
  --output-parameterization direct_logits \
  --quality-distribution-prior \
  --quality-distribution-embed-dim 32 \
  --quality-distribution-hidden-dim 64 \
  --quality-delta-limit 4 \
  --output-dir runs/instrument_transfer_qdistprior_c4_20260826/dnbseq_t7_only

# Terminal/GPU 2: MGISEQ-2000 only
CUDA_VISIBLE_DEVICES=2 python train_sequence_residual_transformer.py \
  --datasets mgiseq2000 \
  --data-root data \
  --epochs 15 \
  --steps-per-epoch 1300 \
  --batch-reads 64 \
  --eval-batch-reads 64 \
  --eval-max-reads-per-file 5000 \
  --num-layers 4 \
  --prediction-target quality \
  --quality-alphabet-size 95 \
  --prior-feature-mode qhat_only \
  --qmer-ks 2,3,4 \
  --rmer-ks 2,3,4 \
  --base-sidecar-dir data/base_sidecars \
  --base-conv-kernels 3,5,7 \
  --output-parameterization direct_logits \
  --quality-distribution-prior \
  --quality-distribution-embed-dim 32 \
  --quality-distribution-hidden-dim 64 \
  --quality-delta-limit 4 \
  --output-dir runs/instrument_transfer_qdistprior_c4_20260826/mgiseq2000_only
```

Evaluate each checkpoint on both its own instrument and the transfer target:

```bash
CUDA_VISIBLE_DEVICES=0 python predict_sequence_residual_transformer.py \
  runs/instrument_transfer_qdistprior_c4_20260826/novaseq_only/best.pt \
  --datasets novaseq,nextseq2000 \
  --data-root data \
  --batch-reads 64 \
  --base-sidecar-dir data/base_sidecars \
  --output-csv runs/instrument_transfer_qdistprior_c4_20260826/novaseq_only/predict_novaseq_nextseq2000_test.csv

CUDA_VISIBLE_DEVICES=1 python predict_sequence_residual_transformer.py \
  runs/instrument_transfer_qdistprior_c4_20260826/dnbseq_t7_only/best.pt \
  --datasets dnbseq_t7,mgiseq2000 \
  --data-root data \
  --batch-reads 64 \
  --base-sidecar-dir data/base_sidecars \
  --output-csv runs/instrument_transfer_qdistprior_c4_20260826/dnbseq_t7_only/predict_dnbseq_t7_mgiseq2000_test.csv

CUDA_VISIBLE_DEVICES=2 python predict_sequence_residual_transformer.py \
  runs/instrument_transfer_qdistprior_c4_20260826/mgiseq2000_only/best.pt \
  --datasets mgiseq2000,dnbseq_t7 \
  --data-root data \
  --batch-reads 64 \
  --base-sidecar-dir data/base_sidecars \
  --output-csv runs/instrument_transfer_qdistprior_c4_20260826/mgiseq2000_only/predict_mgiseq2000_dnbseq_t7_test.csv
```

Missing history at the start of a read uses BOS tokens. Q/R-mer tokens use the
same bucket definitions, causal history construction, stride-1 hashing, and
default vocabulary size 4096 as the stage-3 Q/R-mer experiment. No token
includes the current or a future true quality/residual.

The quality decoder is assumed to have the complete DNA read before quality
decoding starts. Therefore the base branch may use both previous and future
bases without leaking a future quality. Current body length remains explicit
side information for this body-model experiment; its eventual coding cost is
not included in the reported body-quality bits.

## Default model

```text
feature concatenation
  (including three Q-mer and three residual-mer embeddings)
  (including Base Embedding + centered Conv1D kernels 3,5,7 -> 32 dims)
-> Linear + ReLU + Dropout
-> sinusoidal positional encoding
-> 4 causal Transformer encoder layers
-> Linear(d_model -> 42)
-> softmax P(q_i)
```

All 42 output classes are legal body-quality ids Q0..Q41, so the direct-quality
target does not use the old q_hat-dependent invalid-residual mask. Input files
containing a body quality above Q41 fail before training or prediction; values
are never clamped because the target is lossless compression. Historical
95-class direct-quality and residual checkpoints remain loadable.

Default dimensions:

```text
d_model = 256
num_heads = 4
num_layers = 4
feedforward_dim = 512
context_length = 256 positions, including the current position
dropout = 0.1
Q/R-mer embedding dimension = 8 per window
base embedding dimension = 16
base convolution channels = 16 per kernel
base context dimension = 32
training batch = 64 contiguous reads for the current experiment
```

Q/R-mer token construction is vectorized across all positions in each read.
It preserves the original causal stride-1 hash exactly while avoiding
per-position Python loops during H5 batch construction.

Within each Transformer layer, position `i` directly attends only to positions
`max(0, i-255)..i`. With stacked layers, information can propagate farther
indirectly through earlier token representations. The current token is safe
because it contains current H5 features and shifted history only; it does not
contain `q_true_i` or `r_i`. Reads are right-padded, so a real causal query can
never attend to a later padding token; padded query outputs are excluded from
loss and metrics. Context never crosses read boundaries.

## Data

Place local H5 predictor files under `h5/`, or pass files/directories as
positional arguments. Directory discovery accepts standard SRA run accessions
(`SRR` or `ERR`) ending in `.qual_model.h5`; this excludes unrelated
HiFi/Nanopore files in the same directory. Required datasets are:

```text
/observed
/freqs
/read_offsets
```

`/freqs` must retain the upstream width of 95. The model does not rewrite or
truncate the H5 matrix. Body lengths are side information, so the SeqArc
terminator/sentinel column is not a neural output class.

By default, each H5 file is split by read id: the first 80% of reads form the
training pool and the last 20% form validation/test. Empty reads are skipped.
The `h5/` and `fq/` directories are intentionally ignored by Git.

### Prepare base sidecars

Training never randomly seeks through gzip FASTQ. First create independent,
Git-ignored sidecars from `fq/`:

```bash
python prepare_base_sidecars.py \
  --fastq-dir fq \
  --output-dir base_sidecars
```

Each sidecar contains:

```text
/base_ids            flat uint8 complete-base stream
/base_read_offsets   boundaries for complete raw reads
/body_lengths        H5 body-quality lengths used for alignment validation
```

Base ids are `A=0,C=1,G=2,T=3,N=4,other=5`; token 6 is reserved for runtime
padding. Preprocessing verifies every read count, sequence/quality length,
H5 quality prefix, and trailing Q2 `#` suffix. It does not modify the original
quality-model H5 files.

## Training

The current six-dataset run discovers the original five SRR files plus
`ERR2755197_1.block.fq.gz.qual_model.h5` from `h5/`. Use a new output directory
so the five-dataset best checkpoint remains an unchanged comparison baseline.

Run from this repository directory:

```bash
CUDA_VISIBLE_DEVICES=0 python train_sequence_residual_transformer.py \
  --epochs 15 \
  --steps-per-epoch 2000 \
  --batch-reads 64 \
  --eval-batch-reads 64 \
  --eval-max-reads-per-file 5000 \
  --num-layers 4 \
  --prediction-target quality \
  --quality-alphabet-size 95 \
  --prior-feature-mode qhat_only \
  --qmer-ks 2,3,4 \
  --rmer-ks 2,3,4 \
  --base-sidecar-dir base_sidecars \
  --base-conv-kernels 3,5,7 \
  --output-parameterization direct_logits \
  --output-dir runs/transformer_quality_4layer_qhatonly_qrmer234_baseconv357_b64_e15_srr5_err2755197
```

This run uses 64 reads and 2,000 optimizer updates per epoch. Relative to the
previous 128-read experiment at the same step count, it samples half as many
reads per epoch but preserves the same number of optimizer updates.

To reproduce the previous qhat-only residual target with the same code, change
the target, output parameterization, and output directory:

```bash
CUDA_VISIBLE_DEVICES=0 python train_sequence_residual_transformer.py \
  --epochs 15 \
  --steps-per-epoch 2000 \
  --batch-reads 64 \
  --eval-batch-reads 64 \
  --eval-max-reads-per-file 5000 \
  --num-layers 4 \
  --prediction-target residual \
  --prior-feature-mode qhat_only \
  --qmer-ks 2,3,4 \
  --rmer-ks 2,3,4 \
  --base-sidecar-dir base_sidecars \
  --base-conv-kernels 3,5,7 \
  --output-parameterization direct_residual_logits \
  --output-dir runs/transformer_residual_4layer_qhatonly_qrmer234_baseconv357_b64_e15
```

Small smoke run:

```bash
python train_sequence_residual_transformer.py \
  --epochs 1 \
  --steps-per-epoch 2 \
  --batch-reads 4 \
  --eval-batch-reads 4 \
  --eval-max-reads-per-file 8 \
  --base-sidecar-dir base_sidecars \
  --device cpu \
  --output-dir runs/baseconv_smoke \
  --no-progress
```

Training writes:

```text
runs/transformer_quality_4layer_qhatonly_qrmer234_baseconv357_b64_e15_srr5_err2755197/config.json
runs/transformer_quality_4layer_qhatonly_qrmer234_baseconv357_b64_e15_srr5_err2755197/train_log.csv
runs/transformer_quality_4layer_qhatonly_qrmer234_baseconv357_b64_e15_srr5_err2755197/best.pt
```

The training CSV and terminal show all floating-point values with four decimal
places. `train_loss` is the epoch mean cross-entropy in nats over valid quality
symbols; `train_bits_per_quality = train_loss / ln(2)`. The best checkpoint is
selected by the lowest validation `model_avg_bits_per_quality`.

For a controlled no-mer ablation, pass both `--qmer-ks ''` and `--rmer-ks ''`
and use a separate output directory.

## Prediction and evaluation

```bash
python predict_sequence_residual_transformer.py \
  runs/transformer_quality_4layer_qhatonly_qrmer234_baseconv357_b64_e15_srr5_err2755197/best.pt \
  --batch-reads 64 \
  --base-sidecar-dir base_sidecars \
  --output-csv runs/transformer_quality_4layer_qhatonly_qrmer234_baseconv357_b64_e15_srr5_err2755197/predict_metrics.csv
```

`--output-csv` normally accepts the full CSV filename. If an existing
directory is passed instead, the script writes `predict_metrics.csv` inside
that directory.

The default split is the last 20% test reads. Use `--split all` to evaluate the
whole H5 file. Optional detailed outputs remain compatible with stage 3:

```bash
python predict_sequence_residual_transformer.py \
  runs/transformer_quality_4layer_qhatonly_qrmer234_baseconv357_b64_e15_srr5_err2755197/best.pt \
  --base-sidecar-dir base_sidecars \
  --sample-predictions runs/transformer_quality_4layer_qhatonly_qrmer234_baseconv357_b64_e15_srr5_err2755197/samples.csv \
  --quality-prob-log runs/transformer_quality_4layer_qhatonly_qrmer234_baseconv357_b64_e15_srr5_err2755197/predict_quality_prob.log \
  --quality-prob-log-rows 1000
```

The prediction target, body-quality alphabet, qhat-only,
output-parameterization, Q/R-mer, and base-branch settings are restored from
the checkpoint; no prediction-side switch is needed. Exact-lag support remains
only for loading the completed ablation checkpoint and is disabled in current
training. Old checkpoints without `prediction_target` are interpreted as
residual checkpoints; those without `output_parameterization` default to
`direct_residual_logits`. Old stage-4 checkpoints without a base branch remain
loadable and do not require sidecars. Prediction CSVs, optional sample outputs,
compact probability logs, and terminal floating-point metrics use four decimal
places. `predict_metrics.csv` records `elapsed_seconds` for each input file;
the terminal also prints each file's time and their summed total.

## Metrics

The primary comparison fields are:

```text
model_avg_bits_per_quality
h5_baseline_avg_bits_per_quality
h5_support_matched_baseline_avg_bits_per_quality
delta_bits = model_avg_bits - h5_baseline_avg_bits
relative_improvement = (h5_bits - model_bits) / h5_bits
delta_bits_vs_h5_support_matched
relative_improvement_vs_h5_support_matched
```

The original H5 baseline always uses all 95 columns. The support-matched H5
baseline renormalizes columns `Q0..Q41` (or the configured direct-quality
alphabet), so it separates neural-model gains from the gain obtained merely by
declaring higher body qualities impossible.

For a fair stage-3 comparison, use the same H5 files, read split, number of
training steps, batch size, evaluation read limit, and test symbols. Argmax
accuracy is not the compression objective; the true quality probability is.

## Files

```text
sequence_residual_transformer_model.py  H5 data pipeline and Transformer model
prepare_base_sidecars.py                 FASTQ/base sidecar preprocessing
train_sequence_residual_transformer.py  training and validation
predict_sequence_residual_transformer.py evaluation and prediction logs
requirements.txt                         Python dependencies
```
