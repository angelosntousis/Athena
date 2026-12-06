# 0-shot prompting, few-shot prompting

## What LLM are you using and why?

One of the questions we are interested is the impact of model size on the performance. For that reason, to rule out the effect of different training and data-processing pipelines, we choose our LLMs from a single model family: Qwen-3.5, since they provide several model sizes trained on the same data.

We are using 3 model sizes: 0.8B, 2B, 4B.

## How do you frame classification as prompting? Do you prompt the model to generate the label or did you formulate classification as multiple-choice question, or else?

First, we want to investigate how prompt framing affects model performance, in order to be able to separate the change of performance due to the scaling and fine-tuning from the effect of prompting. For that reason, we experiment with different formats of prompts, including simple label generation and multiple-choice question style.

"

Classify this movie review as positive or negative.

Review: [REVIEW]

Answer:

"

"

What is the sentiment of this movie review? Pick a correct option.

Review: [REVIEW]

Options:

A. Positive
B. Negative

Answer:

"

As shown in (https://arxiv.org/pdf/2310.11324v1), the wording, spacing and formatting of the prompt might lead to considerable change of performance. For that reason, we generate multiple prompts and compare their performance. For answer generation, we choose the option with the largest probability according to the model prediction. We also let the model generate the whole answer to investigate whether model's free from output coincides with probability-chosen answer.

Results: Qwen3.5-0.8B, 5-fold CV on the full IMDb training set (25,000 reviews, same folds as Parts 1 and 2), greedy decoding. Comparisons use a correlated t-test with ROPE ±0.5 points. Code: [prompt_grid.py](utils/prompt_grid.py), [few_shot_grid.py](utils/few_shot_grid.py); numbers: [results](results/).

Zero-shot, the generated answer and the highest-probability answer agree on 97–100% of reviews, and their accuracies are within ~1 point (few-shot multiple choice: up to ~3 points apart). Reported accuracies use the generated answer.

## Does the instruction affect classification performance? 

Yes. Zero-shot grid: framing (direct / multiple choice) × role system prompt (yes / no) × review in `"""` quotes (yes / no).

- Framing matters most: multiple choice 0.900 vs direct 0.864 on average.
- Best: **multiple choice, no role, with quotes: 0.910 ± 0.003**. Adding the role (−1.6 points, P = 1.00) or removing the quotes (−1.0 points, P = 0.94) makes it worse beyond the ROPE.
- Formatting, multiple choice without the role: a space or a new line after `Review:` makes no difference (+0.1 points, P(ROPE) = 0.99). A single `"` performs like no quotes (0.900) and is 1.0 points below `"""` (P = 0.98); only triple quotes help.
- Effects depend on the framing: quotes help multiple choice (+0.8 to +1.0 points) but hurt direct (−3.7 points, more "negative" answers); the role helps direct (+0.5 points, no unparseable answers) but hurts multiple choice (−1.5 points).
- Compared with Part 1: bigram NB logistic regression scores 0.919 on the same folds, 0.9 points above the best prompt (P = 0.91). The LLM mostly loses on mixed reviews with low ratings and on long reviews. Qwen3.5-2B with the same prompt scores **0.926 ± 0.004**: +1.6 points over 0.8B (P = 1.00) and +0.7 points over bigram NB (P = 0.98), better on every fold. It writes a short explanation before the answer, so it needs about 13× the inference time of 0.8B; it still trails NB on reviews over 400 words (0.913 vs 0.928).
- Instruction wording, Qwen3.5-2B: replacing "Pick a correct option." with "Answer with one letter." raises accuracy to **0.938 ± 0.004** (+1.2 points, better on every fold, P = 0.99, P(ROPE) = 0.008). The model then answers with the letter alone (no explanation on any of the 25,000 reviews), so a fold takes about 95 s on one A100, and the highest-probability answer is as accurate as the generated one (0.937 vs 0.846 with the explanation). Config `mcq_role-none_quotes-triple_instr-letter` (`--instr letter`). The gain is specific to 2B: Qwen3.5-0.8B already answers with a letter, and the new wording lowers it to 0.902 ± 0.003 (−0.8 points, P(worse) = 0.92, P(ROPE) = 0.08), with a shift towards "B" (46% positive predictions).

## Do the number, order or particular choice of the examples/demonstrations affect classification performance?

Yes, mostly for the worse. Few-shot grid, with the best zero-shot prompt of each framing: 1 or 2 examples per class × random order or positives first × random examples or ones the zero-shot prompt got wrong. Examples come from the training folds only.

- No few-shot setup beats multiple-choice zero-shot. Best few-shot: direct, 2 per class, random order, hard examples: 0.902 ± 0.013 (vs 0.884 direct zero-shot; vs 0.910 multiple-choice zero-shot, P(zero-shot better) = 0.64, P(ROPE) = 0.27).
- Number: 2 per class helps direct (+1.5 points) but hurts multiple choice (−5.5 points).
- Order: random order beats positives first (+2.7 points direct, +1.3 multiple choice). The last example's label pulls predictions towards it.
- Choice: hard examples beat random ones slightly (+1.0 to +1.7 points). Which examples are drawn matters most: the spread over folds is 1.3–9 points, vs 0.3 for zero-shot.
- Why: the examples push the model to answer "negative" (on average 39% positive predictions for direct and 31% for multiple choice, on a balanced set). The model still ranks reviews as well as zero-shot does (ROC AUC ≈ 0.96–0.97 in both cases), so this is label bias, not lost ability. For multiple choice it adds to a shift towards answering letter "B" (= Negative), which is why multiple choice collapses.

## Do sampling parameters used in generation affect classification performance?

Yes, and every setting we tried does worse than greedy. Qwen3.5-0.8B, best prompt (multiple choice, no role, triple quotes), 5 folds, temperature 1, one sampled answer per review. Top-p and top-k are tested separately: each top-p value with top-k off, each top-k value with top-p off. Code: `prompt_grid.py --sample --top_p ... --top_k ...`.

| Decoding | Accuracy | vs greedy | P(greedy better) | No answer |
| --- | --- | --- | --- | --- |
| Greedy | **0.910 ± 0.003** | | | 0.0% |
| top-p 0.5 | 0.901 ± 0.003 | −0.9 | 0.97 | 0.1% |
| top-p 0.8 | 0.856 ± 0.003 | −5.4 | 1.00 | 2.0% |
| top-p 0.95 | 0.810 ± 0.005 | −10.0 | 1.00 | 5.0% |
| top-k 5 | 0.815 ± 0.005 | −9.5 | 1.00 | 4.8% |
| top-k 20 | 0.799 ± 0.004 | −11.1 | 1.00 | 6.1% |
| top-k 50 | 0.799 ± 0.005 | −11.1 | 1.00 | 6.5% |

- The more of the distribution sampling keeps, the worse it gets: top-p 0.5 almost always keeps only the more likely letter and stays within 1 point of greedy; top-k 20 and 50 are as bad as unrestricted sampling. Every setting is worse on every fold.
- Two causes. Sampling sometimes picks the less likely letter: the model is rarely certain (when the sampled letter is wrong but the most likely one right, the less likely letter has a median of about a fifth of the other's probability with top-k 50). And sometimes the first token is not a letter ("The review expresses…"), so the model starts an explanation that is cut off at 16 new tokens before naming an option: 2–6.5 points. Even on valid answers alone, top-k 50 scores about 0.855.
- Label balance barely moves (47–49% positive predictions), and the highest-probability answer is unchanged (0.908–0.909), so sampling adds noise, not bias.
- For classification, greedy decoding (or comparing the answer tokens' probabilities directly) is the better choice.

## These are some hyperparameters that need to be considered when employing an LLM for the task. You could even consider to extend your experiments to a different family of LLMs, and see whether they perform better (however, be considerate of the resources available to you; stick to a model of a similar size in terms of model parameters). 
