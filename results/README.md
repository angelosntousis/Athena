# Experiments and results

Athena compares three approaches to IMDb sentiment classification: sparse token
features, learned document encoders, and prompted or adapted language models.
The central questions are what each representation retains, when extra model
capacity helps, and how the evaluation procedure changes the conclusion.

[Baselines](#sparse-baselines) · [Word embeddings and encoders](#word-embeddings-and-encoders) ·
[Prompting](#prompting) · [LoRA](#supervised-adaptation-with-lora) ·
[Error analysis](#error-analysis) · [Robustness](#robustness-and-open-questions)

## Evaluation protocol

IMDb labels are **0 = negative** and **1 = positive**. Accuracy and macro-F1 are
reported where available. Percentage-point differences are written as **pp**.
The studies use different evaluation conditions, so the tables below are not one
shared leaderboard.

| Study | Data and evaluation | Important boundary |
| --- | --- | --- |
| Main sparse and encoder experiments | Five folds of the 25,000 `stanfordnlp/imdb` training reviews; matched comparisons below use split seed 3 | Each encoder fold fits on 18,000 reviews, selects an epoch using 2,000, and evaluates on 5,000 |
| Early feature experiment | Cleaned `mteb/imdb`: 24,903 fitting reviews and 24,678 official-test reviews after CV selection | A separate dataset preparation and tokenizer; its test scores must stay separate |
| Prompting and LoRA | Five seed-0 folds of the 25,000 official training reviews | Official test split unused in these studies; prompts were explored on the reported folds |
| Bayesian encoder analysis | A fixed random subset of 5,000 reviews from the encoder predictions | Nine baseline systems, one training seed; uncertainty is conditional on the fitted statistical model |

For encoders, the epoch with lowest inner-validation loss is retained. The tuned
LSTM architecture was selected using the outer-fold scores that are also reported,
so its winning CV estimate is optimistic. LoRA checkpoint selection uses only
inner validation, but inherits the prompt-selection limitation. These are
internal research comparisons, not untouched-test estimates of the complete
selection pipeline. No claim is made that the official IMDb test split was unused
in every historical experiment.

Fold standard deviations describe split variation. They are not confidence
intervals: folds share training examples, and one training seed does not measure
initialization sensitivity.

## Sparse baselines

We compared logistic regression and MLPs with token indicators, bag-of-words
counts, TF-IDF, and TF-IDF unigrams/bigrams with Naive Bayes weighting. Indicators
retain presence, counts retain repetition, TF-IDF rescales features using training
document frequencies, and bigrams preserve adjacent-token order. Naive Bayes
weighting uses class-conditional feature statistics before classifier fitting.

The matched seed-3 out-of-fold accuracies are:

| Representation | Logistic regression | MLP: 1 × 128 | MLP: 2 × 256 |
| --- | ---: | ---: | ---: |
| Token indicators | 88.776% | 89.608% | 89.504% |
| Counts | 86.528% | 89.860% | 89.732% |
| TF-IDF | 89.648% | 90.056% | 90.060% |
| TF-IDF + bigrams + NB weighting | 91.932% | 92.236% | **92.248%** |

Phrase features and weighting produced larger observed gains than the difference
between the two MLP sizes. The strongest sparse configuration also exceeded the
selected LSTM on these folds. This supports a strong feature-based reference
system; it does not isolate bigrams, NB weighting and classifier size as separate
causes. The [prediction index](baselines/index.csv) maps all saved configurations
and split seeds to their NPZ files, including labels, review IDs and predictions.

**Earlier feature study.** With a 1,000-token BPE vocabulary, 28 feature
configurations per classifier were compared by five-fold CV, fitting tokenizer,
bigram vocabulary and IDF within each training fold. Selected bigram-only
logarithmic TF-IDF achieved **89.57%** official-test accuracy for LR and **90.20%**
for a shallow MLP. A fixed-vocabulary LR control gave 88.94% for indicators,
88.35% for counts and 89.57% for TF-IDF. The corresponding unigram TF-IDF score was
83.58%. These results suggest that adjacent pieces recover useful lexical
specificity in this small BPE vocabulary. The 189,697-dimensional bigram space
was 99.78% zero and stored sparsely. These historical figures are reported from
the feature study; its complete per-review test artifacts are not included here.

## Word embeddings and encoders

We used 300-dimensional GloVe 2024, fastText Common Crawl and Google News
word2vec vectors. A shared IMDb cleanup and word splitter was followed by small
model-specific rewrites for contractions and number conventions; unsupported
word2vec punctuation was excluded. Coverage after these adjustments was **99.84%**
for GloVe, **99.84%** for fastText and **99.76%** for word2vec. Coverage alone was
therefore insufficient to choose a model.

Cosine-neighbour probes over 13,119 shared frequent words suggested that fastText
and word2vec often captured review-related senses, while some GloVe neighbours
reflected other senses, such as *plot → conspiracy*. Opposites could still be
close: mean cosine for tested opposite pairs was about 0.51–0.53. In all eight
negation examples, averaging *not* with a word left the result closer to that word
than to its opposite. These are illustrative probes, not a causal explanation of
classification accuracy. Released embeddings differ in corpus, training method
and vocabulary as well as their vectors.

Mean pooling averages token vectors into one document vector and discards order.
The forward LSTM updates a state sequentially; its final hidden state feeds the
same two-layer, 50-unit classification head. Padding is excluded in both encoders.
Baseline runs used AdamW, learning rate 0.001, weight decay 0.0001, batch size 64,
classifier dropout 0.1 and a 20-epoch budget.

| Starting vectors | Updated? | Pooling accuracy | Baseline LSTM accuracy |
| --- | --- | ---: | ---: |
| GloVe | No | 83.09% | 88.06% |
| word2vec | No | 84.75% | 88.82% |
| fastText | No | 86.74% | **89.41%** |
| fastText | Yes | **89.72%** | 84.81% |
| Random, same fastText vocabulary | Yes | 89.63% | Not evaluated |

The baseline LSTM has one layer and 20 hidden units. Freezing versus updating the
same fastText vectors had opposite effects across encoders: updating helped
pooling by 2.99 pp and hurt this LSTM by 4.60 pp. The latter showed overfitting:
on one fold, validation loss rose from 0.3774 to 0.9585 while training accuracy
rose to 99.83%; the earlier checkpoint was retained.

Trainable pretrained pooling beat the random-initialization control by only
**23 reviews out of 25,000** (89.724% versus 89.632%). This is little evidence of a
large pretraining benefit at this data size, not proof of equivalence. With frozen
fastText, increasing LSTM fitting data from 9,000 to 18,000 reviews per fold raised
accuracy from 86.87% to 89.41%. There was no matched random-initialized LSTM control
to isolate pretraining's contribution in the smaller-data setting.

**Architecture search.** A 32-configuration grid varied learning rate
(0.0003/0.001), classifier dropout (0.1/0.5), batch size (64/128), hidden width
(32/64) and layers (1/2). Seven follow-ups explored widths up to 128 and dropout
between recurrent layers: **39 configurations × 5 folds = 195 fits**. Two settings
tied at **90.388%**; we selected the smaller, two-layer 32-unit LSTM with 0.1
recurrent and classifier dropout. It classified 166 more reviews correctly than
trainable fastText pooling, with gains on every fold used for selection. This
does not show that word order alone caused the gain, or that more width/dropout
helps universally.

Evidence: [49 run configurations](encoders/configurations.csv) and
[compressed out-of-fold predictions](encoders/all_configurations_oof.csv.gz).

## Prompting

Qwen3.5-0.8B and 2B were evaluated with direct sentiment labels and multiple-choice
prompts, role instructions, quotation styles, demonstration choices and decoding
settings. The principal prompt uses no system role, triple-quoted reviews, and
options **A. Positive / B. Negative**. Reported prompting accuracies parse the
**generated answer**. This differs from choosing between A/B logits at the first
response position.

| Model and prompt condition | Generated-answer accuracy ± fold SD |
| --- | ---: |
| 0.8B, zero-shot, “Pick a correct option.” | 90.98% ± 0.30 pp |
| 0.8B, zero-shot, “Answer with one letter.” | 90.18% ± 0.25 pp |
| 2B, zero-shot, “Pick a correct option.” | 92.55% ± 0.44 pp |
| 2B, zero-shot, “Answer with one letter.” | **93.77% ± 0.42 pp** |
| 2B, one random demonstration per class, random order | 92.95% ± 0.71 pp |
| 2B, two random demonstrations per class, random order | 92.69% ± 0.75 pp |

For 0.8B, multiple-choice framing generally outperformed direct framing; role and
quotation changes also mattered. Few-shot performance was sensitive to the draw
and order of examples. For multiple choice, one random demonstration per class
scored 84.2% for the original draw; two scored 73.8%. Further draws changed these
values substantially but remained below zero-shot. Increased negative-label
prediction rates accompanied the drops. Demonstrations came from other folds;
“easy” and “hard” selection used saved training-fold predictions.

The 2B model was less sensitive to these demonstration conditions, and an explicit
one-letter instruction improved its zero-shot score while reducing explanation
length. This instruction hurt 0.8B, so the effect did not transfer uniformly
between model sizes. The two sizes form a comparison, not a fitted scaling law.

For 0.8B, greedy decoding scored 91.0%. Temperature-1 sampling scored 90.1% with
top-p 0.5, 85.6% with top-p 0.8, and about 79.9–81.5% with the tested top-k
settings. Some sampled answers were truncated before supplying a label. Thus
these settings changed both answer choice and answer validity. Paired prompt
comparisons used a Bayesian correlated t-test with a ±0.5 pp region of practical
equivalence; its probabilities are conditional on that analysis.

Sources: [0.8B zero-shot](prompting/zero-shot_qwen3.5-0.8b_summary.csv),
[2B zero-shot](prompting/zero-shot_qwen3.5-2b_summary.csv),
[0.8B few-shot](prompting/few-shot_qwen3.5-0.8b_summary.csv), and
[2B few-shot](prompting/few-shot_qwen3.5-2b_summary.csv). Matching fold tables and
Bayesian effect tables are in the same folder. Files marked `frac-0.5` are partial
runs and should not be silently pooled with full-fold summaries.

## Supervised adaptation with LoRA

Supervised fine-tuning trains on review–answer pairs. **Low-Rank Adaptation
(LoRA)** freezes the base model and learns a correction
`W + (alpha / r) B A` in eligible linear layers. Only the small adapter matrices
receive gradients and optimizer states; base weights and activations still use
memory. This made a repeated two-model, five-fold study manageable. Full
fine-tuning was not benchmarked, so no measured speedup over it is claimed.

Each outer fold held out 5,000 reviews, reserved a stratified inner set of 2,000,
and left 18,000 available for fitting. A run completed **100 optimizer updates**
with effective batch 16: 1,600 consumed training reviews. Updates 50 and 100 were
evaluated on the same 256-review inner-validation subset, selecting by macro-F1.
A selected update-50 checkpoint had seen 800 reviews. Fresh base weights and
adapters were loaded for every fold.

| Setting | Main experiment | Reason for the choice |
| --- | --- | --- |
| Adapter rank / alpha / dropout | 8 / 16 / 0.05 | Modest trainable capacity, update scale alpha/r = 2, mild regularization |
| Optimizer | AdamW, LR 1e-4, weight decay 0.01, gradient clipping 1 | Fixed practical reference settings |
| Schedule | Linear decay, 5% warmup | Gradual start and decreasing update size |
| Microbatch / accumulation | 2 / 8 | Effective batch 16 with smaller activation batches |
| Sequence limit | 1,024 tokens | 98% of reviews fit; 508/25,000 were truncated |
| Precision / checkpointing | BF16 / enabled | Reduced weight precision and recomputation to limit activation storage |
| Training seed / hardware | 42 / one A100-SXM4-40GB | Fixed comparison under the available allocation |

Only the review tail was truncated; instructions, options and answers were kept.
Cross-entropy covered answer and end-of-answer tokens, with prompt and padding
positions masked. Base checkpoints and revisions were fixed. These settings were
not individually established as optimal.

Both baseline and adapted models were evaluated by **immediate next-token A/B
scoring**, with identical prompt, truncation and model revision:

| Model | Matched baseline | LoRA accuracy ± fold SD | Paired gain | Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B | 90.84% | 93.48% ± 0.48 pp | +2.64 pp | 0.9348 |
| Qwen3.5-2B | 86.60% | 95.09% ± 0.51 pp | +8.48 pp | 0.9509 |

Both models improved on every fold. **The 2B +8.48 pp gain is against the matched
86.60% A/B control, not the 93.77% generated-answer prompt above.** A model can
start an explanation before naming an option. Adaptation may improve compatibility
with immediate-letter scoring as well as sentiment decisions; these aggregate
scores cannot separate the mechanisms. Differences from generated-answer scores
are comparisons between evaluation pipelines, not controlled adaptation effects.
Gains were calculated before rounding.

| Model | Trainable parameters | Mean training time/fold | Maximum allocated training memory |
| --- | ---: | ---: | ---: |
| 0.8B | 5,411,328 (0.714%) | 343.6 s | 1.93 GiB |
| 2B | 8,409,600 (0.445%) | 340.3 s | 4.33 GiB |

Time excludes model loading and evaluation. Memory is the maximum allocated CUDA
tensor memory during training across folds, not total device usage or reserved
memory. The small runtime difference does not establish that 2B is generally
faster. Adapted 2B gained 1.604 pp over adapted 0.8B at a higher measured memory
cost; inference latency and energy were not evaluated.

**Exploratory hyperparameters.** Three later 0.8B trials used the same fold-0
training order, 32 updates and 256 inner-validation reviews. They did not select
the already-fixed main configuration:

| Rank / alpha | Learning rate | Inner macro-F1 | Training time | Allocated peak |
| --- | ---: | ---: | ---: | ---: |
| 8 / 16 | 1e-4 | 0.9217 | 108.3 s | 1.93 GiB |
| 8 / 16 | 5e-5 | 0.9178 | 107.2 s | 1.93 GiB |
| 16 / 32 | 1e-4 | 0.9177 | 109.8 s | 2.01 GiB |

Higher rank used slightly more memory without improving this short trial.
Differences of about 0.004 macro-F1 on 256 reviews, one seed and one split do not
establish a general ranking. Batch size, alpha/r, dropout and sequence length were
held fixed. Prioritizing five folds limited training depth and search breadth;
convergence and training-seed sensitivity remain unmeasured.

The [fold table](lora/folds.csv) contains all ten main runs. Audits checked split
separation, exact fold IDs, consumed training IDs, prediction coverage, labels
and recomputed metrics. The original environment recorded Python 3.14.10,
PyTorch 2.15.0+cu132, Transformers 5.26.0 and PEFT 0.22.0; the current convenience
environment does not by itself recreate that GPU setup.

## Error analysis

A Bayesian logistic model predicted whether each of nine baseline encoders was
correct from ten standardized review features: label, log length, negation,
contrast, hedging and rare-word rates, two sentiment-strength measurements and
two embedding-neighbour mismatch measurements. Rare-word counts used only the
fitting portion of each review's fold. Sentiment direction came from the fixed
NLTK opinion lexicon. Highly correlated word2vec sentiment strength was excluded.

The analysis used 5,000 reviews, four NUTS chains, 1,000 warmup steps and 1,000
retained samples per chain. Reported diagnostics were zero divergences, maximum
R-hat 1.0075 and minimum effective sample size 543. These support sampler
convergence under the model, not the truth of every explanatory hypothesis.

- Strong fastText sentiment signals were associated with higher correctness.
  Rare words, negation and contrast were generally associated with more errors.
- Frozen fastText outperformed frozen GloVe; embedding updates again helped
  pooling and hurt the baseline LSTM.
- The posterior gap between trainable pretrained and random pooling was
  **+0.06 pp**, with 95% interval **−1.1 to +1.3 pp**. This leaves uncertainty in
  both directions and does not demonstrate equivalence.
- The hypothesized extra LSTM advantage on negation/contrast-heavy reviews was
  not supported by these features. A count of negation words does not describe
  their syntactic scope, so a missing association does not establish a missing
  linguistic capability.

The analysis concerns the one-layer 20-unit LSTM baselines, not the selected
larger LSTM. Effects are conditional associations; they do not prove which
mechanism caused an accuracy difference. Training-seed variation and richer
review-level dependencies are not resolved by these intervals.

[Text features](analysis/text_features.csv.gz) and
[embedding features](analysis/embedding_features.csv.gz) are supplied for reruns.
The [posterior accuracy figure](analysis/figures/accuracy.png) and
[feature-weight figure](analysis/figures/weights.png) preserve the reported analysis.

## Robustness and open questions

The team's [final presentation](presentation.pdf), slides 4–5, reports fold-0
stress tests on 2,000 Amazon product reviews, 1,066 Rotten Tomatoes snippets,
500 paraphrased IMDb reviews, and reviews with appended sentiment about cinema
venues or snacks. The reported pattern was stronger transfer by LLMs than the
bigram LR baseline, small changes for adapted models under paraphrasing, and
substantial failures under opposite-sentiment distractors. Neutral appended
sentences served as a control.

These are **presentation-level findings**: the corresponding raw predictions,
transformed texts and full manifests are not distributed here. Some displayed
deltas are not directly reconstructible from the slide's IMDb column, so we do
not repeat them as verified paired effects. The main five-fold accuracy tables
above should not be substituted for these particular fold-0 test conditions.

Aspect-targeted instructions, abstention near uncertain predictions and asking
for an explanation were proposed responses to these failures. Their success
was not established. Useful follow-ups would publish the robustness inputs and
outputs, evaluate both answer scorers on matched reviews, repeat training seeds,
and assess data-size effects with matched random/pretrained controls.

## What can be reproduced from this checkout?

| Files | Evidence available |
| --- | --- |
| `baselines/index.csv` and NPZ arrays | Per-review sparse predictions, labels and fold membership |
| `encoders/configurations.csv` and compressed OOF table | Encoder settings and per-review predictions across 49 runs |
| `prompting/*_folds.csv`, `*_summary.csv`, `bayes_effects_*.csv` | Prompt-level fold scores, summaries and effect estimates |
| `lora/folds.csv` | Ten-run adaptation scores and training resource measurements |
| `analysis/*.csv.gz` and `analysis/figures/` | Review features and reported Bayesian analysis figures |
| `presentation.pdf` | Team presentation, including exploratory robustness findings |

LoRA adapters, full raw run directories and every original manifest are not
publicly distributed. Exact reruns require matching data/model revisions,
training IDs, dependencies and hardware; aggregate tables do not replace them.
The saved adapters originally lived on the team's Snellius account, and their
current remote availability has not been reverified. A fresh preparation is a
new experiment unless the original snapshots and manifests are reused.

Source consolidation preserved released predictions and summaries. Small CPU checks were run during consolidation; no full GPU experiment was rerun
during repository cleanup. Historical source hashes describe the code used at the time,
not the reorganized filenames. See the [project README](../README.md) for running
commands and dependencies.
