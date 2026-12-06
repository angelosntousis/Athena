# Comparisons

All numbers come from results the team already produced: Task 1's prompt grids, Task 2's LoRA runs, Part 1's and Part 2's saved out-of-fold predictions. Nothing was retrained. Code: [compare.py](task3/compare.py) (tables, tests, figures) and [time_part1.py](task3/time_part1.py) (CPU timing of Part 1). Outputs: [results/task3](results/task3/).

**Short version**

- **Among LLM approaches, fine-tuning beats scaling, and scaling beats prompt tricks.** 2B LoRA 95.1% > 0.8B LoRA 93.5% > 2B zero-shot 92.6% > 0.8B zero-shot 91.0% > 0.8B few-shot 90.2%.
- **LoRA is worth about +2.5 points at both sizes**, not the +8.5 Task 2 reports for 2B. That figure is measured against a scorer that suits 2B badly (see below).
- **Only fine-tuned LLMs clearly beat Part 1.** The bigram NB logistic regression (91.9%) beats 0.8B prompting and is barely beaten by 2B zero-shot (+0.7). LoRA beats it by +1.6 (0.8B) and +3.2 (2B).
- **Part 2 is below Part 1** (LSTM 90.4%, pooling 89.7%). Every LLM except 0.8B prompting beats it.
- **The price is about nine orders of magnitude more compute per prediction** and a GPU. The 3.2-point gain of 2B LoRA over Part 1 means about 40% fewer errors (8.1% → 4.9%). Accuracy alone does not justify that cost; Task 4 has to show what else LLMs bring.

![Accuracy by system](results/task3/figures/accuracy_by_system.png)

## How do the different LLM-based approaches compare?

Qwen3.5, the same five folds of the 25,000 training reviews (split seed 0). "Generated answer" means the label is parsed from the model's text. "A/B scoring" means the next-token probabilities of `A` and `B` are compared (Task 2's scorer).

| System | Scorer | Training | Accuracy (mean ± fold SD) |
|---|---|---|---:|
| 0.8B few-shot (direct, 2 per class, random order, hard examples) | generated answer | none | 90.18 ± 1.29 |
| 0.8B zero-shot (multiple choice, no role, triple quotes) | generated answer | none | 90.99 ± 0.30 |
| 0.8B zero-shot, same prompt | A/B scoring | none | 90.84 ± 0.36 |
| 2B zero-shot, same prompt | generated answer (explains first) | none | 92.55 ± 0.44 |
| 2B zero-shot, same prompt | A/B scoring | none | 86.60 ± 0.38 |
| 0.8B LoRA | A/B scoring | 1,600 reviews | 93.48 ± 0.48 |
| 2B LoRA | A/B scoring | 1,600 reviews | 95.09 ± 0.51 |

![Pairwise comparisons](results/task3/figures/comparisons.png)

- **Demonstrations do not help.** Few-shot is 0.8 points below zero-shot (P(worse) = 0.64, P(tie) = 0.27). Its fold SD is also 4× larger (1.29 vs 0.30 points), because each fold draws its own demonstrations (Task 1).
- **Size helps by the same amount with or without fine-tuning.** 2B beats 0.8B by +1.6 points zero-shot (P = 1.00) and by +1.6 points after LoRA (P = 0.99).
- **LoRA helps both sizes by about 2.5 points.** With the same A/B scorer, 0.8B gains +2.6 (P = 1.00). For 2B, Task 2 reports +8.5, but that baseline is unfair: 2B wants to explain before it answers, so the probability of `A`/`B` as the *first* token underrates it. The same model and prompt score 86.6% with A/B scoring and 92.6% with the generated answer (+5.9, P = 1.00). Against 2B's best zero-shot use, LoRA gains **+2.5** (P = 1.00). This compares different scorers, but the gap is 5 times the ROPE.
- **A small tuned model ≈ a larger prompted one.** 0.8B LoRA vs 2B zero-shot: +0.9 points, P(better) = 0.81, P(tie) = 0.17. Not decisive, but 0.8B LoRA reaches it with 2.5× fewer parameters and no generated explanation. Task 1 measured 2B zero-shot at ~13× the inference time of 0.8B.

## How are we keeping an eye on experimental uncertainty?

**What we do**

- **Same folds, paired comparisons.** All of Part 3 and Part 1 (split seed 0) use the same five folds. `compare.py` checks this at the review-ID level for Parts 1–2, and Task 2's audit checks it for LoRA. Each comparison is between two systems on the same 5,000 reviews per fold, which removes the variation that comes from fold difficulty.
- **Bayesian correlated t-test** (Benavoli et al., 2017), the test used in Parts 1–2 and Task 1. The five fold scores are not independent: any two training sets share 75% of their reviews. A plain t-test would therefore be overconfident. The Nadeau–Bengio correction (ρ = 1/k) inflates the variance accordingly.
- **ROPE of ±0.5 points.** That is about the sampling noise of one fold: 5,000 reviews at 91% accuracy give a binomial standard error of 0.40 points. We report P(better), P(practically equal) and P(worse) rather than a yes/no significance test.
- **Fold SDs are close to pure sampling noise.** They are 0.2–0.7 points for every system except few-shot, against the 0.40 binomial SE. So the folds mostly differ by which reviews they contain, not by unstable training.
- **Part 2 ran on another split (seed 3)**, so its folds cannot be paired with Part 3's. Part 1 was run on both splits, so we use it as a bridge. LLM − Part 2 = (LLM − Part 1 on seed 0) + (Part 1 − Part 2 on seed 3), combining the two posteriors by Monte Carlo. This is valid because Part 1 barely depends on the split: 91.86% / 91.93% / 91.82% on split seeds 0 / 3 / 5.

**What the fold SD does not capture** (and how large it is)

![Prompt sensitivity](results/task3/figures/prompt_sensitivity.png)

- **The prompt.** For a prompted model the biggest source of variation is the prompt, not the data split. The 11 zero-shot prompts span 6.9 points and the 16 few-shot setups 16.4 points, against 0.7 points across folds for the best prompt.
- **Selection.** Task 1 picked the best prompt on the same folds we report on, so the prompted numbers are slightly optimistic. For zero-shot this effect is small: the top prompts are within 0.1 points of each other (the newline variant even scores 91.09 vs 90.99). For few-shot it is larger, since the best of 16 noisy setups was picked. LoRA inherits the selected prompt, so the same caveat applies. Part 1's and Part 2's hyperparameters were likewise tuned on these folds.
- **Training seed.** LoRA ran with one seed, so seed variance is unmeasured. Part 1 and 2 used one training seed too.
- **The scorer.** Generated answer vs A/B scoring moves 2B by 6 points, far more than any fold effect. Every table row states its scorer, and comparisons across scorers are marked with `*`.

## How about comparisons to the techniques from Projects 1 and 2?

| System | Part | Split seed | Accuracy |
|---|---|:---:|---:|
| LR, bag of words | 1 | 0 | 86.55 ± 0.70 |
| LR, tf-idf unigrams+bigrams, NB-weighted (best Part 1 on seed 0) | 1 | 0 | 91.86 ± 0.45 |
| MLP 1×128, tf-idf bigrams + NB (best Part 1 overall) | 1 | 3 | 92.24 ± 0.40 |
| Embed-and-pool, fine-tuned fastText (best pooling) | 2 | 3 | 89.72 ± 0.36 |
| LSTM, frozen fastText, 2×32 units (selected in Task 4) | 2 | 3 | 90.39 ± 0.66 |

- **Part 1 is a strong baseline.** The 0.8B model loses to it zero-shot (−0.9, P(worse) = 0.91) and few-shot (−1.7, P(worse) = 0.90). 2B zero-shot beats it by only +0.7 (P = 0.98), just above the ROPE.
- **Fine-tuning is what makes LLMs clearly better:** 0.8B LoRA +1.6 (P = 0.97), 2B LoRA +3.2 (P = 1.00). LoRA saw only **1,600** training reviews, whereas Part 1 learned from 20,000 per fold. The pretrained model does most of the work.
- **Part 2 did not beat Part 1.** Part 1 LR beats the LSTM by +1.5 (P = 0.98) and pooling by +2.2 (P = 1.00); Part 1 MLP beats the LSTM by +1.8. On long, opinion-dense reviews, a linear model over n-grams is hard to beat with averaged or recurrent word vectors.
- **LLMs vs Part 2 (bridged):** 0.8B zero-shot vs LSTM is inconclusive (+0.7, P(better) = 0.64, P(tie) = 0.33). 2B zero-shot +2.2, 0.8B LoRA +3.2, 2B LoRA +4.8 (all P ≥ 0.99).
- **Why:** sentiment in IMDb is carried mostly by words and short phrases, which Part 1 captures directly. Zero-shot, a small LLM performs about as well as a linear model trained on 20,000 labelled reviews. Adding a little labelled data through LoRA is what pushes past it. Task 1 found the 0.8B model loses mostly on mixed reviews and on long reviews, and 2B zero-shot still trails NB on reviews over 400 words.

## Displaying the results

We use four figures, each answering one question, all in [results/task3/figures](results/task3/figures/):

| Figure | Question | Why this form |
|---|---|---|
| `accuracy_by_system.png` | How good is each system, and how much does it vary? | One row per system, sorted. All 5 folds are shown, not only a mean, so spread is visible next to the gap between systems. |
| `comparisons.png` | Which differences are real? | Forest plot of the posterior difference with 95% interval and the ROPE band, with P(yes/tie/no) in numbers. A difference can be large but uncertain (few-shot) or small but certain (2B zero-shot vs Part 1). |
| `accuracy_vs_inference_cost.png` | What does each point of accuracy cost? | Accuracy against compute on a log axis, with the "best so far" frontier. Costs span 10 orders of magnitude, so a linear axis would hide everything but the LLMs. |
| `prompt_sensitivity.png` | How much do prompting results depend on the prompt? | Strip plot: the spread from prompts next to the spread from folds. |

Families have one fixed colour and marker each (blue squares = Parts 1–2, orange circles = prompting, green diamonds = LoRA), the same in every figure. Tables with all numbers: `systems.csv`, `comparisons.csv`, `resources.csv`.

## Resource perspective

| System | Accuracy | Parameters used per prediction | Trainable parameters | Training cost per fold | Inference compute per review (est.) |
|---|---:|---:|---:|---|---:|
| LR, tf-idf bigrams + NB (P1) | 91.9 | 405k | 405k | ~170 s on a 4-core laptop CPU | ~6 × 10² FLOPs |
| LSTM, frozen fastText (P2) | 90.4 | 55k (+ frozen 300-d vectors) | 55k | GPU, not logged | ~3 × 10⁷ |
| 0.8B zero-shot | 91.0 | 0.76 B | 0 | none | ~5 × 10¹¹ |
| 0.8B few-shot | 90.2 | 0.76 B | 0 | none | ~2 × 10¹² (1,132-token prompts) |
| 2B zero-shot | 92.6 | 1.89 B | 0 | none | > 1.3 × 10¹² (+ up to 256 generated tokens) |
| 0.8B LoRA | 93.5 | 0.76 B | 5.4 M (0.7%) | 344 s on an A100, 1.9 GiB peak | ~5 × 10¹¹ |
| 2B LoRA | 95.1 | 1.89 B | 8.4 M (0.4%) | 340 s on an A100, 4.3 GiB peak | ~1.3 × 10¹² |

![Accuracy vs inference cost](results/task3/figures/accuracy_vs_inference_cost.png)

- **Inference dominates.** One LLM prediction costs about 10⁹ times more compute than one Part 1 prediction, and it needs a GPU to be practical. Measured: Part 1 LR predicts 5,000 reviews in ~12 s on a laptop CPU, tokenization and bigram extraction included.
- **The frontier is Part 1 → 0.8B LoRA → 2B LoRA.** Every other system is dominated: something else is at least as accurate for less compute. Part 2 costs more than Part 1 and is less accurate. 0.8B zero- and few-shot cost as much as 0.8B LoRA and are less accurate. 2B zero-shot costs more than 0.8B LoRA (2.5× the parameters, plus generation) and is not more accurate.
- **Few-shot is the worst deal:** 3.3× the prompt tokens of zero-shot (1,132 vs ~346) for lower and less stable accuracy.
- **LoRA is cheap to train.** One fold (1,600 reviews, 100 updates) costs about as much compute as predicting the 5,000 held-out reviews: ~2.5 × 10¹⁵ FLOPs each. The 0.8B prompt search (11 zero-shot prompts and 16 few-shot setups, each on 25,000 reviews) cost ~7 × 10¹⁷ FLOPs, **~55× all five LoRA training runs**. On this task, finding a good prompt was more expensive than fine-tuning.
- **Is the gain worth it?** 2B LoRA makes 40% fewer errors than Part 1 at ~10⁹× the inference compute. For bulk sentiment classification the linear model is the sensible choice, unless errors are very costly. Accuracy alone is not enough to justify an LLM here. The case has to come from elsewhere (Task 4: domain shift, paraphrases).

How the costs are estimated (`estimates.json`): one forward pass ≈ 2 FLOPs per parameter per token. Prompt length = mean review length (1,325 characters) ÷ 4.64 characters per token + 60 template tokens ≈ 346 tokens. The 4.64 is calibrated so that, as Task 2 measured, 2.03% of reviews exceed 1,024 tokens. Few-shot lengths are Task 1's logged token counts. Parameter counts are back-computed from Task 2's adapter metadata (5.41 M = 0.714% → 0.76 B; 8.41 M = 0.445% → 1.89 B). These are order-of-magnitude figures: they ignore attention's quadratic term, tokenization and hardware efficiency, and Part 2 and Task 1 did not log wall-clock times.

## Limitations

- Part 3 per-review predictions are not in the repository (only fold scores). So the Part 3 comparisons are fold-level, and we cannot run Part 2 Task 6's per-review Bayesian analysis on the LLMs.
- The LLMs were evaluated on one split seed and LoRA on one training seed.
- Prompt and hyperparameter selection used the reported folds for every part. All numbers are cross-validation estimates, not untouched test-set results.
- Resource figures mix measured values (LoRA on an A100, Part 1 on a laptop CPU) with estimates (FLOPs). They support order-of-magnitude comparisons only.
