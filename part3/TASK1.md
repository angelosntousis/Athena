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

Results so far: Qwen3.5-0.8B, 5-fold CV on a shuffled half of the IMDb training set (2,500 reviews per fold, same folds as Parts 1 and 2), greedy decoding. Comparisons use a correlated t-test with ROPE ±0.5 points. Code: [prompt_grid.py](utils/prompt_grid.py), [few_shot_grid.py](utils/few_shot_grid.py); numbers: [results](results/).

Zero-shot, the generated answer and the highest-probability answer agree on 97–100% of reviews, and their accuracies are within ~1 point (few-shot multiple choice: up to ~3 points apart). Reported accuracies use the generated answer.

## Does the instruction affect classification performance? 

Yes. Zero-shot grid: framing (direct / multiple choice) × role system prompt (yes / no) × review in `"""` quotes (yes / no).

- Framing matters most: multiple choice 0.896 vs direct 0.861 on average.
- Best: **multiple choice, no role, with quotes: 0.909 ± 0.005**. Adding the role (−1.5 points) or removing the quotes (−1.1 points) are both worse beyond the ROPE (P ≥ 0.95).
- Formatting, multiple choice without the role: a space or a new line after `Review:` makes no difference (+0.1 points, P(ROPE) = 0.99). A single `"` performs like no quotes (0.897) and is 1.2 points below `"""` (P = 0.99); only triple quotes help.
- Effects depend on the framing: quotes help multiple choice (+1 point) but hurt direct (−3.6 points, more "negative" answers); the role helps direct (+0.6 points, no unparseable answers) but hurts multiple choice (−1.3 points).

## Do the number, order or particular choice of the examples/demonstrations affect classification performance?

Yes, mostly for the worse. Few-shot grid, with the best zero-shot prompt of each framing: 1 or 2 examples per class × random order or positives first × random examples or ones the zero-shot prompt got wrong. Examples come from the training folds only.

- No few-shot setup beats multiple-choice zero-shot. Best few-shot: direct, 2 per class, random order, hard examples: 0.901 ± 0.015 (vs 0.881 direct zero-shot).
- Number: 2 per class helps direct (+1.5 points) but hurts multiple choice (−5.5 points).
- Order: random order beats positives first (+2.6 points direct, +1.3 multiple choice). The last example's label pulls predictions towards it.
- Choice: hard examples beat random ones slightly (+1.0 to +1.6 points). Which examples are drawn matters most: the spread over folds is 2–9 points, vs 0.5 for zero-shot.
- Why: the examples push the model to answer "negative" (only 23–45% positive predictions on a balanced set). The model still ranks reviews as well as zero-shot does (ROC AUC ≈ 0.96–0.97 in both cases), so this is label bias, not lost ability. For multiple choice it adds to a shift towards answering letter "B" (= Negative), which is why multiple choice collapses.

## Do sampling parameters used in generation affect classification performance?

Not tested yet: all runs use greedy decoding.

## These are some hyperparameters that need to be considered when employing an LLM for the task. You could even consider to extend your experiments to a different family of LLMs, and see whether they perform better (however, be considerate of the resources available to you; stick to a model of a similar size in terms of model parameters). 
