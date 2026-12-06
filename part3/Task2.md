# Task 2 — Supervised fine-tuning with LoRA for IMDb

## Scope and completion

This write-up reports LoRA adaptation of Qwen3.5-0.8B and Qwen3.5-2B for
positive/negative movie-review classification. All ten main runs (two model
sizes across five folds) and three exploratory hyperparameter trials completed.
The independent artifact audit passed for every main run.

This report addresses the two fine-tuning questions in [Project 3](project.ipynb):
which adaptation approach we used and why it is computationally approachable;
and which hyperparameters we investigated, their observed effects on resources
and classification, and the tradeoffs we accepted. The experimental aim is to
measure the effect of short, budgeted adaptation, not to find the best achievable
IMDb classifier.

[Detailed results](results/task2/retry-a100-v4/main/report/results.md).

## Approach and rationale: what we used and why

We performed supervised fine-tuning (SFT): each IMDb review is paired with its
correct sentiment answer, and training increases the probability of that answer.
SFT describes the learning objective; LoRA (Low-Rank Adaptation) specifies which
parameters are allowed to change.

LoRA freezes the pretrained weights and learns a small correction to each
targeted weight matrix. For a matrix W with d_out rows and d_in columns, the
adapted transformation uses W + (alpha/r) BA. Here, A has shape (r, d_in), B has
shape (d_out, r), and r is the rank. Instead of updating d_out * d_in pretrained
weights, we train r * (d_in + d_out) adapter parameters for that matrix. Intuitively,
we retain the model's existing representation and learn a restricted adjustment
that helps it answer the sentiment question.

We chose this approach to make repeated adaptation across two models and five
folds manageable within our GPU budget. Only the adapters require parameter
gradients and optimizer states, reducing those memory costs relative to updating
all weights. The base weights and intermediate activations still occupy memory,
and backpropagation through the model is still necessary. We did not benchmark
full fine-tuning, so we do not claim a measured speedup over it or that it would
have been impossible on our hardware.

The main runs used a single NVIDIA A100-SXM4-40GB GPU. At rank 8, the saved metadata
records 5,411,328 trainable parameters for 0.8B and 8,409,600 for 2B: approximately
0.714% and 0.445% of each loaded model's parameter count, including adapters.
These counts agree across all five folds for each model. They quantify the small
trainable portion, but are not estimates of total GPU-memory savings.

We used the text-only Qwen3.5-0.8B and Qwen3.5-2B checkpoints, with pinned
revisions, continuing the model family and sizes used in Task 1. This allows a
size comparison under a shared adaptation protocol. PEFT's all-linear targeting
adapts eligible linear projections throughout the hybrid architecture, including
recurrent and feed-forward components. This gives adaptation access to multiple
components without a separate search over target-layer subsets; we did not test
whether this targeting is better than a narrower selection. Assertions check
that only adapter parameters are trainable and no vision parameters load.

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

For each fold, we initialize a fresh model from the same pretrained checkpoint:

1. Hold out 5,000 reviews for outer evaluation.
2. Reserve a deterministic stratified inner set of 2,000 from the other 20,000;
   the remaining 18,000 reviews form the training pool.
3. Train for 100 optimizer updates, with effective batch size 16: 1,600 training
   reviews per run. This does not constitute a full pass over the training pool.
4. Evaluate checkpoints at updates 50 and 100 on a fixed 256-review subset of
   inner validation. Choose the higher macro-F1 checkpoint.
5. Evaluate both the baseline and selected adapted checkpoint on all 5,000
   outer reviews. Outer scores do not select Task 2 checkpoints or hyperparameters.

Every main run completes 100 updates, but its reported checkpoint can be from
update 50 if inner validation prefers it. Thus the run consumes 1,600 examples,
while a selected update-50 checkpoint has been trained on only 800. The inherited
Task 1 prompt-selection limitation is discussed below.

The sequence limit is 1,024 tokens including the answer. Only the end of the
review is truncated; instructions, options and answer tokens are retained.
508 of 25,000 reviews (2.032%) are truncated. Cross-entropy loss covers the
answer and end-of-answer tokens; prompt and padding positions are masked.

## Main settings and their rationale

These were practical settings fixed for the main comparison, not the outcome of
an exhaustive search. The later exploratory trials vary rank and learning rate;
the other settings were held constant to keep the investigation within budget.

| Setting | Value | Rationale |
|---|---:|---|
| LoRA rank / alpha | 8 / 16 | A modest adapter parameter count; alpha/r = 2 fixes the update scaling factor |
| LoRA dropout | 0.05 | Mild regularization of the adapter path; its benefit was not separately tested |
| Starting learning rate | 1e-4 | Reference adapter-learning rate; a half-rate alternative was examined separately |
| Optimizer | AdamW | Adaptive updates with weight decay 0.01; gradient norm clipping at 1 limits large gradients |
| Schedule | Linear decay, 5% warmup | Increase the learning rate gradually at the start, then reduce it over the run |
| Microbatch / accumulation | 2 / 8 | Accumulate eight small batches for effective batch 16 without retaining a full 16-example batch's activations at once |
| Maximum length | 1,024 tokens | Bound sequence computation and memory while retaining complete inputs for about 98% of reviews |
| Precision | BF16 | Use A100-supported reduced precision for base weights and computation; this is not a claim that every tensor is BF16 |
| Gradient checkpointing | Enabled | Save activation memory by recomputing intermediate activations during backpropagation |
| Seed | 42 | Fix initialization and training-order randomness; one seed does not measure seed sensitivity |
| Updates | 100 per main run | Allocate a short training budget to every model/fold rather than train a few runs to convergence |

Batch size, dropout, optimizer, schedule, sequence length and checkpointing were
not individually ablated. Their rationales explain the design; they are not
empirical demonstrations that these particular values are optimal.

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
The memory figures are maxima over folds, whereas the times are fold means; they
should not be interpreted as matched per-fold ratios or as total experiment cost.

## Hyperparameters investigated: why, and what happened?

We investigated two parameters with direct relevance to short-budget adaptation:

- **Rank (8 versus 16):** rank controls the number and capacity of trainable
  adapter parameters. Increasing it tests whether a larger correction improves
  classification enough to justify additional memory and computation.
- **Starting learning rate (1e-4 versus 5e-5):** learning rate controls update
  magnitude. With few training steps, a lower rate may make insufficient progress,
  whereas an overly large rate may impair learning. The comparison probes this
  sensitivity; it does not identify a generally optimal rate.

Each alternative changes one of these choices relative to the rank-8, 1e-4
reference. Alpha follows alpha = 2r, so the scalar alpha/r remains constant when
rank changes. We therefore did not investigate alpha independently. Batch size
and dropout were held fixed to limit the number of trials and make these two
comparisons easier to interpret.

Three 0.8B trials used fold 0 inner validation, one seed, 32 updates (512 training
examples), and identical training-example order. Each trial was evaluated after
its final update on the same 256 inner-validation reviews, not on the outer fold.
The main CV settings were fixed before these trials; the trials did not select
the reported main configuration. Their smaller budget also means that their
scores cannot be used as a direct comparison with the main five-fold results.

| Rank | Alpha | Learning rate | Inner macro F1 | Training seconds | Peak allocated GiB |
|---|---:|---:|---:|---:|---:|
| 8 | 16 | 1e-4 | 0.9217 | 108.3 | 1.93 |
| 8 | 16 | 5e-5 | 0.9178 | 107.2 | 1.93 |
| 16 | 32 | 1e-4 | 0.9177 | 109.8 | 2.01 |

Increasing rank raised recorded peak training memory by about 0.08 GiB and
training time by about 1.5 seconds, while the observed macro F1 decreased by
0.0040. Halving the learning rate left rounded peak memory unchanged and reduced
observed macro F1 by 0.0039; its 1.1-second runtime difference is too small to
interpret as a reliable efficiency improvement. Runtime differences were not
assessed with repeated timing trials.

The reference configuration had the highest observed score, but these differences
on 256 validation reviews are small. With only one seed, one split and a short
training schedule, they do not establish that rank 8 is superior in general or
that 1e-4 is optimal. Larger ranks or lower rates could behave differently with
more updates. These are exploratory observations, not a comprehensive search or
evidence that the main configuration was selected by validation optimization.

## Tradeoffs we accepted and what the evidence supports

**Evaluation coverage versus training depth.** We prioritized completing both
models across all five folds over a broad parameter search or longer training.
This gives evidence about variation across these data splits and shows baseline
improvements in every fold. It leaves convergence, training-seed sensitivity and
best achievable accuracy unresolved. The 100-update schedule is a budget choice,
not an experimentally demonstrated optimum.

**Adapter capacity versus cost.** Rank 8 was a modest initial allocation of
trainable parameters. The exploratory rank-16 trial incurred a small extra memory
cost without an observed score improvement at 32 updates. That provides no clear
reason to prefer rank 16 under this specific short trial, but does not establish
that rank 8 is universally sufficient. The trial is a later sensitivity check,
not the historical reason that rank 8 was chosen for the main runs.

**Sequence coverage and batch size versus memory.** The 1,024-token limit left
approximately 98% of reviews untruncated under our prompt, while bounding the cost
of long inputs. Truncation can still remove useful evidence in the remaining
reviews; we did not compare other lengths. Small microbatches and gradient
checkpointing reduce activation-memory demand, with accumulation preserving an
effective batch size of 16. Recomputing activations and accumulating batches can
add overhead. We did not benchmark their runtime or memory savings independently,
and the measured peaks do not imply that these settings were required to fit the
A100's full memory capacity.

**Model size versus observed accuracy and memory.** Adapted 2B accuracy was 1.604
percentage points above adapted 0.8B accuracy, while its maximum recorded training
peak was 4.33 rather than 1.93 GiB, approximately 2.24 times as large. For the
higher observed adapted accuracy, 2B is the stronger of these two configurations;
for the lower measured training-memory footprint, 0.8B is preferable. Neither is
established as universally better, and inference latency was not evaluated here.
The larger gain from 2B adaptation also starts from a weaker matched baseline;
it should not be read as a general law that larger models benefit more from LoRA.

The supported conclusion is that **short LoRA adaptation improved IMDb sentiment
classification for both models under this prompt, scorer and fold protocol**.
The study covers the project's requested method, hyperparameter and resource
questions without claiming an optimal recipe. Longer training, additional seeds
and a larger validation comparison would strengthen the evidence, but those
experiments were not performed and are not implied by the results.

## Validation and interpretation limits

- Audits checked split disjointness, exact Task 1 fold IDs, consumed training
  IDs, prediction coverage, ground-truth labels and recomputed metrics.
- Full-length GPU forward/backward checks and saved-adapter reload checks
  passed in the preliminary validation runs.
- Each main model produced predictions for all 5,000 outer reviews.
- Fold SD is descriptive: overlapping training sets make folds dependent. It is
  not a confidence interval or a measurement of training-seed uncertainty.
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
