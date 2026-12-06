# Task 2 — Supervised fine-tuning with LoRA for IMDb

## Scope and completion

This write-up reports LoRA adaptation of Qwen3.5-0.8B and Qwen3.5-2B for
positive/negative movie-review classification. All ten main runs (two model
sizes across five folds) and three exploratory hyperparameter trials completed.
The independent artifact audit passed for every main run.

[Detailed results](results/task2/retry-a100-v4/main/report/results.md).

## Approach and rationale

We performed supervised fine-tuning (SFT): each IMDb review is paired with its
correct sentiment answer. LoRA (Low-Rank Adaptation) freezes the pretrained
weights and learns small updates. For a weight matrix W, the update is
(alpha/r) BA, where A and B are trainable matrices and r is their rank.
This reduces trainable parameters and memory for gradients and optimizer state.
Forward and backward computation through the model is still necessary.

We used the text-only Qwen3.5-0.8B and Qwen3.5-2B checkpoints, with pinned
revisions. PEFT's all-linear targeting adapts linear projections throughout the
hybrid architecture, including recurrent and feed-forward components. Assertions
check that only adapter parameters are trainable and no vision parameters load.

## Prompt and evaluation

We inherit Task 1's selected prompt, mcq_role-none_quotes-triple, with no system
message and thinking disabled. The options are A. Positive and B. Negative.
IMDb labels are 0 = negative and 1 = positive.

At evaluation, we compare next-token probabilities for the single tokens A and
B and select the larger. This is constrained multiple-choice classification.
Every adapted model has a freshly evaluated unadapted baseline with identical
checkpoint, precision, prompt, truncation and evaluator. Task 1's free-generation
scores use a different procedure and are not directly interchangeable.

## Five-fold protocol and loss

The 25,000 reviews in the official IMDb training split are shuffled with Python
random seed 0 and partitioned into five equal folds, reproducing Task 1's IDs.
The official IMDb test split is not used.

For each independent run:

1. Hold out 5,000 reviews for outer evaluation.
2. Reserve a deterministic stratified inner set of 2,000 from the other 20,000;
   the remaining 18,000 reviews form the training pool.
3. Train for 100 optimizer updates, with effective batch size 16: 1,600 training
   reviews per run. This does not constitute a full pass over the training pool.
4. Evaluate checkpoints at updates 50 and 100 on a fixed 256-review subset of
   inner validation. Choose the higher macro-F1 checkpoint.
5. Evaluate both the baseline and selected adapted checkpoint on all 5,000
   outer reviews. Outer scores do not select checkpoints or hyperparameters.

The sequence limit is 1,024 tokens including the answer. Only the end of the
review is truncated; instructions, options and answer tokens are retained.
508 of 25,000 reviews (2.032%) are truncated. Cross-entropy loss covers the
answer and end-of-answer tokens; prompt and padding positions are masked.

## Main settings

| Setting | Value | Rationale |
|---|---:|---|
| LoRA rank / alpha | 8 / 16 | Modest adapter capacity with alpha/r = 2 |
| LoRA dropout | 0.05 | Fixed regularization setting |
| Starting learning rate | 1e-4 | Initial adapter-learning setting, not a claimed optimum |
| Optimizer | AdamW | Weight decay 0.01; gradient norm clipped to 1 |
| Schedule | Linear decay, 5% warmup | Gradual start and decreasing update size |
| Microbatch / accumulation | 2 / 8 | Effective batch 16 |
| Maximum length | 1,024 tokens | Retain review context within the compute budget |
| Precision | BF16 | Supported by the A100 |
| Gradient checkpointing | Enabled | Save activation memory through recomputation |
| Seed | 42 | Shared initialization and training-order control |
| Updates | 100 per main run | Fixed compute-limited comparison |

## Main results

Accuracy and macro F1 are means across five outer folds. SD denotes sample
standard deviation across folds; pp denotes percentage points. Gains are
calculated before rounding.

| Model | Baseline accuracy | LoRA accuracy | Paired gain | Accuracy fold SD | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B | 90.84% | 93.48% | +2.64 pp | 0.48 pp | 0.9348 |
| Qwen3.5-2B | 86.60% | 95.09% | +8.48 pp | 0.51 pp | 0.9509 |

Both models improved over their matched baseline in every fold. Adapted 2B
accuracy exceeds adapted 0.8B accuracy by 1.604 percentage points. The larger
model's unadapted baseline was lower under this particular prompt and evaluator;
model size alone therefore did not determine baseline performance.

| Model | Mean training seconds per fold | Maximum recorded training peak across folds |
|---|---:|---:|
| 0.8B | 343.6 | 1.93 GiB |
| 2B | 340.3 | 4.33 GiB |

Training times exclude loading and baseline/outer evaluation. Memory is peak
allocated CUDA tensor memory during training, not total device usage or reserved
allocator memory. These measurements describe this implementation and hardware.
The 2B model achieved higher adapted accuracy at a larger training-memory cost.
The small observed runtime difference does not establish a general speed advantage.

## Exploratory hyperparameter investigation

Three 0.8B trials used fold 0 inner validation, one seed, 32 updates, and identical
training-example order. The main CV settings were fixed before these trials;
the trials did not select the reported main configuration.

| Rank | Alpha | Learning rate | Inner macro F1 | Training seconds | Peak allocated GiB |
|---|---:|---:|---:|---:|---:|
| 8 | 16 | 1e-4 | 0.9217 | 108.3 | 1.93 |
| 8 | 16 | 5e-5 | 0.9178 | 107.2 | 1.93 |
| 16 | 32 | 1e-4 | 0.9177 | 109.8 | 2.01 |

Rank and learning rate were varied explicitly. Alpha followed alpha = 2r,
keeping alpha/r constant, rather than being tuned independently. Batch size
and dropout stayed fixed. Increasing rank added a small memory cost without
improving the score in this short trial. Lowering the learning rate also did
not improve the observed score. Differences on only 256 validation reviews are
small and do not establish an optimum or general ranking of these settings.
The investigation is exploratory, not a comprehensive hyperparameter search.

## Validation and interpretation limits

- Audits checked split disjointness, exact Task 1 fold IDs, consumed training
  IDs, prediction coverage, ground-truth labels and recomputed metrics.
- Full-length GPU forward/backward checks and saved-adapter reload checks
  passed in the preliminary validation runs.
- Each main model produced predictions for all 5,000 outer reviews.
- Fold SD is descriptive: overlapping training sets make folds dependent.
- Task 1 selected the prompt using these training-fold data. Treat these as
  internal comparisons, not untouched-test generalization estimates.
- One training seed and 100 updates per main run do not establish convergence
  or the best achievable performance.
- Two model sizes support a size comparison, not a fitted scaling law.

## Reproducibility and artifacts

Implementation: part3/task2/. Run artifacts record split and training-order IDs,
model/data revisions, source hashes, package versions, settings, learning curves,
per-review predictions, metrics and selected adapters.

Local reports and audit evidence:
part3/results/task2/retry-a100-v4/main/.

Remote main results and adapters:
~/Athena-task2-artifacts/20261205/retry-a100-v4/main/.

The completed A100 job was 30222262. Twelve pre-existing contract tests passed
locally and on Snellius before that job, including loss, padding, fold integrity,
artifact-corruption detection and recovery checks.

References: [LoRA configuration](https://huggingface.co/docs/peft/package_reference/lora),
[Qwen3.5 implementation](https://huggingface.co/docs/transformers/model_doc/qwen3_5).

Git includes the implementation, this write-up, and the curated results report
and fold-level CSV. Downloaded raw artifacts, old write-up snapshots, environment
dumps and logs remain local and are excluded by Task 2-specific ignore rules.
