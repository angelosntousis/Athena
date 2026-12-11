# Sometimes being Naive Is Better

Have you ever sat with friends trying to decide which movie to watch? It can be a draining experience. Why read through all the reviews to figure out whether a movie is good or not? Luckily, machine learning can do this part for us.

We asked ourselves three main questions. Which modelling choices capture the complexity and the relationships in our training data? Do increasingly advanced approaches lead to better results? And finally, how should we evaluate our results?

Our dataset is IMDB (Maas et al., 2011), the classic sentiment benchmark, which contains 50,000 movie reviews, half positive and half negative, perfectly balanced, as all things should be. Each review comes with a rating out of 10, and ambiguous ratings such as 5 or 6 are discarded. The text is long, informal and full of sarcasm.

This large corpus of text needs some care, though. After discarding useless links, cleaning up the dataset and using the well-known BPE tokenizer (Sennrich et al., 2016), our main choice was how to represent our tokens. After a thorough hyperparameter search, we had a lot of modelling choices to make. We tried token indicators, BoW and TF-IDF, and we discovered that the best way of representing tokens is Bigrams + Naive Bayes + TF-IDF, which had the highest accuracy among our MLPs and LR.

![Accuracy of each representation for LR and two MLPs](assets/blog/2026/group50/features.png)
_Out-of-fold accuracy for each representation, averaged over different data splits (error bars show the standard deviation across splits). Going from TF-IDF to bigrams + NB adds about 2 points, much more than swapping LR for a bigger MLP does._

This tells us that the modelling plays a huge role in the inductive biases of our architecture.
Bigrams capture the order of two words well, which plays a significant role in IMDB reviews, for example "funny" versus "not funny".

![Naive Bayes log-count ratios for words and their negated bigrams](assets/blog/2026/group50/bigrams.png)
_Naive Bayes log-count ratios computed on the IMDB training set (word-level tokens, to keep the example readable). On its own, "funny" is almost neutral, but "not funny" is about as negative as "waste" (−2.52). A unigram model can't see this._

Naive Bayes features capture how strongly each word leans towards a positive or a negative review, an idea that goes back to Wang and Manning (2012), who showed that simple NB features are a surprisingly strong baseline for sentiment.

## What bigrams cannot see

In theory, bigrams cannot see long-range dependencies and sophisticated order, so they should miss sarcasm, irony, or doubt followed by praise. We hoped that more advanced deep learning, namely the LSTM, would solve this.

Besides LSTM ability to process information in sequence, we also have bet a lot on pretrained semantical meanings: embeddings. Why learn the semantics from just a reviews dataset, when we can use pretrained embeddings from the whole internet? This approach seems very reasonable, since embeddings trained on a vastly larger corpus capture more relationships between words and meaning. The choice of embeddings really matters, though. We compared word2vec (Mikolov et al., 2013), GloVe (Pennington et al., 2014) and fastText (Bojanowski et al., 2017; Mikolov et al., 2018). FastText neighbours seem to focus on the plotline and storyline of a film, while for GloVe "plot" also means story and conspiracy.

## The shocking failure of the LSTM

Being completely sure that deep learning would easily beat logistic regression with Naive Bayes features (LR), we trained mean pooling and an LSTM with pretrained embeddings. We were very surprised by what we found, and the results contradicted all our forecasts. 

First, a quick note on the embeddings: with frozen vectors, fastText beat word2vec and GloVe with both encoders (mean pooling: 86.7% vs 84.8% and 83.1%; a one-layer LSTM: 89.4% vs 88.8% and 88.1%), so we used fastText from here on.

Mean pooling cannot use word order, so we expected sequential processing to give the LSTM a large advantage. In practice, it played a much smaller role than we expected.

Next, a few words about mean pooling. We first trained it with frozen embeddings and, as expected, the results were poor: 86.74%. This is because word embeddings carry little sentiment information: negative and positive words appear in similar contexts, so their vectors are close to each other. Fine-tuning the embeddings raised accuracy to 89.72%, and the words that shifted most show why: they are sentiment words and numbers (top of the ranking):

| Leans negative in training data | Shift | Leans positive | Shift |
| :------------------------------ | ----: | :------------- | ----: |
| worst                           |  3.37 | 7              |  2.77 |
| disappointment                  |  3.10 | 8              |  2.76 |
| awful                           |  2.82 | perfect        |  2.47 |
| mess                            |  2.71 | refreshing     |  2.40 |
| poorly                          |  2.69 | today          |  2.39 |
| boring                          |  2.65 | excellent      |  2.32 |
| incoherent                      |  2.64 | superb         |  2.29 |
| avoid                           |  2.62 | surprisingly   |  2.27 |

Moreover, most shifts point in the same direction in embedding space, and a word's position along this direction correlates with the review label. In other words, mean pooling learned a sentiment direction. The examples below show how the nearest neighbours change:

| Word  | Nearest words before (fastText)               | Nearest words after fine-tuning                     |
| :---- | :-------------------------------------------- | :-------------------------------------------------- |
| worst | ugliest, best, terrible, horrible, scariest   | awful, horrible, worse, terrible, dreadful          |
| good  | great, bad, decent, nice, excellent, lousy    | great, nice, excellent, terrific, fantastic, decent |
| avoid | avoiding, avoided, prevent, eliminate, reduce | avoiding, avoided, worst, instead, awful            |

Since we did not expect much from mean pooling, we put our hopes on the LSTM. However, its results were disappointing: our best LSTM (two layers, frozen embeddings) reached 90.39%, below the LR's 91.93%. The table below shows how often the two models agree:

|              |      LSTM right |    LSTM wrong |  Total |
| :----------- | --------------: | ------------: | -----: |
| **LR right** | 21,728 (86.91%) | 1,255 (5.02%) | 91.93% |
| **LR wrong** |     869 (3.48%) | 1,148 (4.59%) |  8.07% |
| **Total**    |          90.39% |         9.61% | 25,000 |

Trying to understand where the LSTM falls behind, we had Claude Haiku annotate 10,000 reviews (two of the five folds) by how each review expresses its verdict. Haiku did not see the labels. We then compared the two models within each category.

| Category     | What it means                                                                               | Share |   LR | LSTM | LR − LSTM | Share of LR's lead |
| :----------- | :------------------------------------------------------------------------------------------ | ----: | ---: | ---: | --------: | -----------------: |
| Clear        | Straightforward verdict, no reversal                                                        |   72% | 95.6 | 94.9 |      +0.7* |                32% |
| Mixed        | Pros and cons weighed against each other                                                    |   13% | 81.0 | 76.4 |      +4.5* |                36% |
| Irony        | Words mean the opposite (sarcasm, "so bad it's good")                                       |  4.6% | 86.0 | 79.4 |      +6.6* |                18% |
| Plot         | Mostly plot summary, short verdict                                                          |  3.4% | 85.0 | 85.0 |       0.0 |                 0% |
| Turn         | Starts one way, then reverses                                                               |  3.4% | 83.0 | 83.9 |      −0.9 |                −2% |
| Other target | Much of the praise or criticism is aimed at something else (the book, other films, critics) |  2.9% | 78.6 | 72.1 |      +6.5* |                12% |
| No verdict   | No opinion of the film (questions, gossip)                                                  |  0.6% | 81.0 | 71.4 |      +9.5 |                 4% |
| **All**      |                                                                                             |  100% | 91.9 | 90.2 |      +1.6* |               100% |

Accuracy in % on the 10,000 annotated reviews, so the totals differ slightly from the full-data numbers above. \* marks a gap whose 95% bootstrap confidence interval excludes zero.

As we see, the LR's largest significant leads over the LSTM come from mixed and ironic reviews, and from reviews where much of the sentiment is about something other than the film. The length of the review does not explain the gap: it is largest on the shortest reviews. The weakness on other-target reviews is consistent with Tang et al. (2016), who found that a standard LSTM does not perform well when the sentiment depends on which target is being judged, because it builds one representation of the whole text without regard to the target.

## Standing on the shoulders of giants
Our final bet to beat the LR were the all-powerful Transformers. They have been trained on a vast corpus of text, and a master's student working on an NLP project doesn't have the compute, the tricks or the time to do that amount of pretraining. So why not use it to our advantage and fine-tune it on our specific task? 

## Even prompted Transformers struggle to beat LR

We took Qwen3.5 models (Qwen Team, 2026) of two sizes, 0.8B and 2B, and first tried zero-shot and few-shot prompting. Again, the LR proved surprisingly competitive!

| Model                    | Prompting              |      Accuracy |
| :----------------------- | :--------------------- | ------------: |
| LR (TF-IDF bigrams + NB) | —                      |        91.86% |
| Qwen3.5-0.8B             | Zero-shot, best prompt | 90.98% ± 0.30 |
| Qwen3.5-0.8B             | 1 example per class    | 84.23% ± 3.82 |
| Qwen3.5-0.8B             | 2 examples per class   | 73.80% ± 9.07 |
| Qwen3.5-2B               | Zero-shot, best prompt | 93.77% ± 0.42 |
| Qwen3.5-2B               | 1 example per class    | 92.95% ± 0.71 |
| Qwen3.5-2B               | 2 examples per class   | 92.69% ± 0.75 |

All rows use the same five folds (split seed 0). These differ from the folds used above, which is why the LR scores 91.86% here instead of 91.93%. ± is the standard deviation across folds. Few-shot rows use randomly drawn examples in random order and the multiple-choice prompt.

As we see, zero-shot Qwen3.5-0.8B with its best prompt comes close to the LR (90.98% vs 91.86%). Moreover, few-shot prompting actively hurts its performance. Only the 2B model beats the LR, and few-shot examples slightly lower its accuracy rather than improving it.

## Going nuclear: LoRA
After modest results of prompting tricks, we moved to the last resort: fine-tuning. LoRA (Hu et al., 2022) is a foundational technique that captures this idea. By training only a small number of parameters (0.4% of the 2B model), we beat our naive approach and got the highest accuracy on our dataset, 95.1%, but with about a billion times more compute. The technique is also free at inference time: we simply merge the frozen weights with the two small matrices trained on our task, so test time has no extra overhead.

![Accuracy of all our approaches compared to the sparse baseline](assets/blog/2026/group50/ladder.png)
_Best result from each family of models. The dashed line is our best sparse model, the bigram + NB MLP (92.25%). Only the 2B prompted model and the LoRA models get past it (error bars for LoRA: standard deviation over five folds)._

## Who tells us which model is better?

Evaluation is very important for sentiment analysis. Is a small percentage gain in accuracy enough to say that one model performs better than another? Why stick to the old frequentist way of thinking, when we can capture uncertainty properly by building it into our analysis? ROPE (region of practical equivalence) and Monte Carlo sampling capture uncertainty better than a mere confidence interval.

![Accuracy gain from changing the features versus changing the model](assets/blog/2026/group50/gains.png)
_Accuracy gain from changing the features (blue) versus changing the model (orange). The grey zone is the ROPE: gains under 0.5 points are too small to matter. A Bayesian analysis (Benavoli et al., 2017) agrees: the feature changes are clearly better, and the model changes are practically equal._

So sometimes you don't need to overinvest in compute. Maybe there are clever ways of modelling your problem.

## References

- Benavoli, A., Corani, G., Demšar, J., & Zaffalon, M. (2017). Time for a Change: a Tutorial for Comparing Multiple Classifiers Through Bayesian Analysis. _Journal of Machine Learning Research_, 18(77), 1–36.
- Bojanowski, P., Grave, E., Joulin, A., & Mikolov, T. (2017). Enriching Word Vectors with Subword Information. _Transactions of the Association for Computational Linguistics_, 5, 135–146.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-Rank Adaptation of Large Language Models. _International Conference on Learning Representations (ICLR)_.
- Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). Learning Word Vectors for Sentiment Analysis. _Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics (ACL)_, 142–150.
- Mikolov, T., Grave, E., Bojanowski, P., Puhrsch, C., & Joulin, A. (2018). Advances in Pre-Training Distributed Word Representations. _Proceedings of the 11th International Conference on Language Resources and Evaluation (LREC)_.
- Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). Distributed Representations of Words and Phrases and their Compositionality. _Advances in Neural Information Processing Systems (NeurIPS)_, 26, 3111–3119.
- Pennington, J., Socher, R., & Manning, C. D. (2014). GloVe: Global Vectors for Word Representation. _Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)_, 1532–1543.
- Qwen Team. (2026). _Qwen3.5-2B_ [Language model]. Hugging Face. https://huggingface.co/Qwen/Qwen3.5-2B
- Sennrich, R., Haddow, B., & Birch, A. (2016). Neural Machine Translation of Rare Words with Subword Units. _Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (ACL)_, 1715–1725.
- Tang, D., Qin, B., Feng, X., & Liu, T. (2016). Effective LSTMs for Target-Dependent Sentiment Classification. _Proceedings of the 26th International Conference on Computational Linguistics (COLING): Technical Papers_, 3298–3307.
- Wang, S., & Manning, C. D. (2012). Baselines and Bigrams: Simple, Good Sentiment and Topic Classification. _Proceedings of the 50th Annual Meeting of the Association for Computational Linguistics (ACL), Short Papers_, 90–94.
- Wei, J., Wei, J., Tay, Y., Tran, D., Webson, A., Lu, Y., Chen, X., Liu, H., Huang, D., Zhou, D., & Ma, T. (2023). Larger Language Models Do In-Context Learning Differently. _arXiv preprint arXiv:2303.03846_.

## AI disclosure

We used Claude (Anthropic) as an AI assistant while writing this post. It corrected the grammar and spelling of our text, and helped us place paragraphs in a sensible order. We also used Claude Haiku (Anthropic) to annotate 10,000 reviews by category, that is, by how each review expresses its verdict (for example clear, mixed or ironic). Haiku did not see the labels, and we used its annotations only to analyse where the models make mistakes. We also used Claude as a coding assistant to help write and debug our experiment and analysis code. The ideas, experiments, results and conclusions are our own, and we checked all numbers against our results tables.
