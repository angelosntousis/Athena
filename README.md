<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.svg">
  <img alt="Athena: sentiment analysis on 25,000 IMDb reviews, from bag-of-words to fine-tuned LLMs" src=".github/assets/banner-light.svg" width="100%">
</picture>

<br>

[![Python 3.12–3.14](https://img.shields.io/badge/python-3.12%E2%80%933.14-3776ab?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-Transformers%20%C2%B7%20PEFT-ffcc4d)](https://huggingface.co/docs/peft)
[![uv](https://img.shields.io/badge/env-uv-de5fe9)](https://docs.astral.sh/uv/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

**[Full report](results/README.md)** · [Results](#results) · [How it works](#how-it-works) · [Quick start](#quick-start) · [Reproduce](#reproduce-the-experiments) · [Slides](results/presentation.pdf)

</div>

---

**How much does each modelling step actually buy you?** Athena runs one sentiment
task, positive vs. negative IMDb reviews, through five generations of NLP:
sparse bag-of-words classifiers, pretrained word embeddings, recurrent encoders,
prompted language models and LoRA fine-tuning. Every method is evaluated with
five-fold cross-validation, and every prediction is saved, so the comparisons can
be checked review by review instead of taken on trust.

## Highlights

- **Classical features are hard to beat.** TF-IDF unigrams+bigrams with Naive Bayes
  weighting and a small MLP reach **92.25%**, ahead of a tuned two-layer LSTM
  (90.39%) on the same folds.
- **Pretrained word vectors barely mattered for pooling.** Trainable fastText beat a
  random initialisation by just **23 reviews out of 25,000**.
- **A 2B LLM is a strong zero-shot classifier, if you prompt it well.** A one-letter
  answer instruction lifts Qwen3.5-2B to **93.77%**. Adding few-shot examples made the
  0.8B model *worse*, and sampling instead of greedy decoding cost up to 11 points.
- **LoRA wins, cheaply.** Training under 1% of the weights for about six minutes per
  fold on one A100 takes Qwen3.5-2B to **95.09%**, +8.48 points over the same model,
  prompt and scorer before fine-tuning.
- **The evaluation protocol is part of the result.** How an LLM's answer is scored
  moved the base 2B model by several points, so we report every comparison with
  its protocol attached.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/results-dark.svg">
  <img alt="Dot plot of the best accuracy per approach: sparse logistic regression 91.93%, sparse MLP 92.25%, mean pooling 89.72%, LSTM 90.39%, prompted Qwen3.5-0.8B 90.98%, prompted Qwen3.5-2B 93.77%, LoRA 0.8B 93.48%, LoRA 2B 95.09%" src=".github/assets/results-light.svg" width="100%">
</picture>

<details>
<summary><b>Same numbers as a table, with their evaluation context</b></summary>

| Approach | Model | Accuracy | Evaluation context |
| --- | --- | ---: | --- |
| Sparse features | Logistic regression · TF-IDF bigrams + NB | 91.93% | Five-fold out-of-fold, split seed 3 |
| Sparse features | MLP 2×256 · TF-IDF bigrams + NB | **92.25%** | Five-fold out-of-fold, split seed 3 |
| Word-embedding encoder | Mean pooling · trainable fastText | 89.72% | Same seed-3 folds |
| Word-embedding encoder | Two-layer LSTM (32 units) · frozen fastText | 90.39% | Architecture chosen on the reported folds, so optimistic |
| Prompted LLM | Qwen3.5-0.8B, zero-shot | 90.98% ± 0.30 | Seed-0 folds; generated answer parsed |
| Prompted LLM | Qwen3.5-2B, zero-shot, one-letter instruction | 93.77% ± 0.42 | Seed-0 folds; generated answer parsed |
| LoRA fine-tuning | Qwen3.5-0.8B | 93.48% ± 0.48 | Seed-0 folds; immediate A/B next-token scoring |
| LoRA fine-tuning | Qwen3.5-2B | **95.09%** ± 0.51 | Seed-0 folds; immediate A/B next-token scoring |

± is the standard deviation across the five folds, not a confidence interval.
The rows use different split seeds and, for the LLMs, different answer scorers.
Use the figure as a map of the project, not as one matched leaderboard.
Matched comparisons are in the [full report](results/README.md).

</details>

### LoRA: the cleanest comparison in the project

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/lora-dark.svg">
  <img alt="Dumbbell chart: Qwen3.5-0.8B improves from 90.84% to 93.48% (+2.64 pp) and Qwen3.5-2B from 86.60% to 95.09% (+8.48 pp) after LoRA fine-tuning; every fold improved" src=".github/assets/lora-light.svg" width="100%">
</picture>

Base and adapted models see the same prompt, the same truncation and the same
scorer, so the gap is the effect of fine-tuning. **Every one of the ten fold runs
improved.** The adapters train 0.45–0.71% of the parameters, using at most
4.3 GiB of allocated GPU memory.

The large 2B jump starts from a weak baseline. Asked to answer immediately with a
letter, the untuned 2B model often starts explaining first. The dashed line marks
what the same model reaches when its full generated answer is parsed instead.

### Prompting is fragile

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/decoding-dark.svg">
  <img alt="Dot plot of zero-shot accuracy under greedy decoding and six sampling settings: 0.8B drops from 91.0% to about 80%, 2B from 92.6% to about 87%" src=".github/assets/decoding-light.svg" width="100%">
</picture>

Under the same prompt, greedy decoding is the most accurate setting. Sampling at
temperature 1 costs 0.8B up to 11 points, partly because some answers never reach
a label. The larger model is more robust but follows the same trend. Few-shot
demonstrations also *hurt* the 0.8B model: one random example per class scored
84.2%, against 91.0% zero-shot, and results varied heavily with which examples
were drawn.

<details>
<summary><b>More findings: embeddings, encoders and error analysis</b></summary>

<br>

- **Vocabulary coverage did not pick the embedding.** GloVe, fastText and word2vec all
  cover ≥ 99.76% of IMDb tokens after cleanup. Frozen fastText still beat frozen GloVe
  by 3.7 points with pooling.
- **Fine-tuning embeddings helps one encoder and hurts the other.** Updating fastText
  improved pooling by 2.99 points but hurt the small LSTM by 4.60 points, which
  overfitted: its training accuracy hit 99.8% while validation loss more than doubled.
- **Architecture search:** 39 LSTM configurations × 5 folds = 195 fits. The winner
  classified 166 more reviews correctly than the best pooling model.
- **What makes reviews hard?** A Bayesian logistic model over nine encoders found
  that rare words, negation and contrast are associated with more errors, and strong
  fastText sentiment signals with fewer.

<p align="center">
  <img alt="Posterior accuracy of nine pooling and LSTM encoders with 95% intervals" src="results/analysis/figures/accuracy.png" width="49%">
  <img alt="Posterior feature weights for predicting correct classification, per encoder and review feature" src="results/analysis/figures/weights.png" width="49%">
</p>

</details>

## How it works

```mermaid
flowchart LR
    A["IMDb<br/>25,000 labelled reviews"] --> B["Five deterministic folds<br/><code>src/data.py</code>"]
    B --> C["Sparse features → LR / MLP<br/><code>src/baselines.py</code>"]
    B --> D["Word vectors → pooling / LSTM<br/><code>src/embeddings.py</code> · <code>src/encoders.py</code>"]
    B --> E["Prompted Qwen3.5<br/><code>src/prompting.py</code>"]
    B --> F["LoRA fine-tuning<br/><code>src/finetuning.py</code>"]
    C & D & E & F --> G[("Per-review predictions<br/><code>results/</code>")]
    G --> H["Paired Bayesian comparisons<br/>and error analysis<br/><code>src/evaluation.py</code>"]
```

Each method produces **out-of-fold predictions for every review**. These are saved
under [`results/`](results), so any two systems can be compared on exactly the same
reviews. Comparisons use a Bayesian correlated t-test with a ±0.5-point region of
practical equivalence, which asks whether a difference is real *and* large enough to
matter.

## Repository layout

```text
Athena/
├── run.py              ← single command-line entry point (python run.py --help)
├── src/
│   ├── data.py         IMDb loading and deterministic folds
│   ├── baselines.py    sparse features, LR/MLP, sweeps, paired comparisons
│   ├── embeddings.py   word-vector loading, coverage, semantic probes
│   ├── encoders.py     mean-pooling and LSTM encoders
│   ├── training.py     encoder training and cross-validation
│   ├── prompting.py    zero/few-shot prompts, generation, answer parsing
│   ├── finetuning.py   LoRA preparation, training, scoring, audits
│   └── evaluation.py   review features and Bayesian error analysis
├── configs/            selected models and hyperparameter-search settings
├── results/
│   ├── README.md       ★ the full research report
│   ├── baselines/      out-of-fold predictions for every sparse model
│   ├── encoders/       49 run configurations + compressed predictions
│   ├── prompting/      prompt summaries, fold scores, Bayesian effects
│   ├── lora/           per-fold adaptation scores and GPU measurements
│   ├── analysis/       review features and analysis figures
│   └── presentation.pdf
└── .github/assets/     README figures and the script that builds them
```

The code reads in pipeline order: **data → features / embeddings → training or
prompting → evaluation**. Downloads and new runs go into the git-ignored `.local/`.

## Quick start

You need Python 3.12–3.14 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/angelosntousis/Athena.git
cd Athena
uv sync --frozen
uv run python run.py --help        # help never starts training
```

**Check a headline result in under a minute, with no GPU and no downloads.** This
compares the two best sparse models from their saved predictions:

```bash
uv run python run.py evaluate sparse \
  results/baselines/lr_tf-idf-bigrams-nb_seed-3.npz \
  results/baselines/mlp-2x256_tf-idf-bigrams-nb_seed-3.npz
```

```text
lr_tf-idf-bigrams-nb_seed-3: 91.93% pooled accuracy, 25000 held-out predictions
mlp-2x256_tf-idf-bigrams-nb_seed-3: 92.25% pooled accuracy, 25000 held-out predictions
```

## Reproduce the experiments

Commands that train or generate create **new** runs under `.local/runs/`. W&B
logging is offline by default; set `WANDB_MODE=online` to upload.

<details>
<summary><b>1 · Sparse baselines</b> (CPU)</summary>

```bash
uv run python run.py train sweep configs/sparse-mlp.yaml --local --count 1
```

This downloads IMDb if needed and trains the first configuration through five folds.
`configs/search-sparse-*.yaml` hold the full hyperparameter searches.

</details>

<details>
<summary><b>2 · Word embeddings and encoders</b> (GPU recommended)</summary>

Download the original vector archives into `.local/embeddings/`:
`glove.2024.wikigiga.300d.zip`, `crawl-300d-2M.vec.zip` (fastText) and
`word2vec-google-news-300.gz`. Then run:

```bash
uv run python run.py representations export --models fasttext
uv run python run.py train encoders --config configs/pooling.yaml
uv run python run.py train encoders --config configs/lstm.yaml   # add --device cpu without CUDA
```

</details>

<details>
<summary><b>3 · Prompting</b> (GPU)</summary>

```bash
uv run python run.py prompt zero-shot --help
uv run python run.py prompt few-shot --help
```

</details>

<details>
<summary><b>4 · LoRA fine-tuning</b> (CUDA GPU with BF16)</summary>

```bash
uv run python run.py post-train prepare --help   # downloads base models, pins revisions
uv run python run.py post-train train --help
```

The original runs used one A100-40GB. The exact training settings are in the
[report's LoRA section](results/README.md#supervised-adaptation-with-lora).

</details>

<details>
<summary><b>5 · Statistical analysis</b></summary>

```bash
uv sync --frozen --extra analysis
uv run python -m nltk.downloader stopwords opinion_lexicon
uv run python run.py evaluate error-analysis --help
uv run python run.py evaluate prompt-effects --help
```

</details>

<details>
<summary><b>Rebuild the README figures</b></summary>

```bash
python .github/assets/make_figures.py
```

The script reads every number from `results/` and writes light and dark SVGs.

</details>

## Limitations

The results are reported as measured, with these caveats:

- **No single leaderboard.** The studies differ in split seed and LLM answer scorer.
  The [report](results/README.md#evaluation-protocol) lists which comparisons are matched.
- **Mostly cross-validation, not the untouched test set.** Prompts and the LSTM
  architecture were chosen on the folds that are also reported, so those numbers
  are optimistic.
- **One training seed.** Fold standard deviations show split variation, not
  sensitivity to initialisation.
- **Not everything is published.** LoRA adapter weights and raw run directories are not
  included. The robustness tests (Amazon, Rotten Tomatoes, paraphrases, distractor
  sentences) appear only in the [slides](results/presentation.pdf).

## Authors

**Angelos Ntousis, Giovanni Daniele and Stephen Maschan**, University of Amsterdam
(NLP1). Built on the [NLP1 course materials](https://github.com/nlp-illc/nlp1-student),
whose shared instructional components keep that provenance. AI assistance was used for
code consolidation and repository editing.

Code is released under the [Apache 2.0 license](LICENSE). IMDb data, pretrained vectors
and language models remain under their providers' terms.
