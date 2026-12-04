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

## Does the instruction affect classification performance? 
## Do the number, order or particular choice of the examples/demonstrations affect classification performance?
## Do sampling parameters used in generation affect classification performance?
## These are some hyperparameters that need to be considered when employing an LLM for the task. You could even consider to extend your experiments to a different family of LLMs, and see whether they perform better (however, be considerate of the resources available to you; stick to a model of a similar size in terms of model parameters). 
