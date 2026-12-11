Title: Sometimes Naive Is Better

Have you ever sat with friends trying to decide which movie to watch? It can be a draining experience. Why read through all the reviews to figure out whether a movie is good or not? Luckily, machine learning can do this part for us.

We asked ourselves four main questions. How can we clean our dataset and train the tokenizer on it? Which modelling choices capture the complexity and the relationships in our training data? How can we use LLMs to help us with our task? And finally, how should we evaluate our results?

Our dataset is IMDB (Maas et al., 2011), which is perfect for sentiment analysis. It is well balanced, it has a lot of reviews, and there is no ambiguity in the labels, since neutral reviews (scores of 5 or 6) are left out. Another thing to notice is that some reviews contain the movie's rating inside the text, so there is a label leak in our training data.

This large corpus of text needs some care, though. After discarding useless links, cleaning up the dataset and using the well-known BPE tokenizer (Sennrich et al., 2016), our main choice was how to represent our tokens. After a thorough hyperparameter search, we had a lot of modelling choices to make. We tried token indicators, BoW and TF-IDF, and we discovered that the best way of representing tokens is Bigrams + NB + TF-IDF, which had the highest accuracy among our MLPs and LR.

![Accuracy of each representation for LR and two MLPs](assets/blog/2026/group50/features.png)
_Out-of-fold accuracy for each representation, averaged over different data splits (error bars show the standard deviation across splits). Going from TF-IDF to bigrams + NB adds about 2 points, much more than swapping LR for a bigger MLP does._

This tells us that the modelling plays a huge role in the inductive biases of our architecture.
Bigrams capture the order of two words well, which plays a significant role in IMDB reviews, for example "funny" versus "not funny".

![Naive Bayes log-count ratios for words and their negated bigrams](assets/blog/2026/group50/bigrams.png)
_Naive Bayes log-count ratios computed on the IMDB training set (word-level tokens, to keep the example readable). On its own, "funny" is almost neutral, but "not funny" is about as negative as "waste" (−2.52). A unigram model can't see this._

NB features capture how strongly each word leans towards a positive or a negative review, an idea that goes back to Wang and Manning (2012), who showed that simple NB features are a surprisingly strong baseline for sentiment.

## What n-grams cannot see

N-grams cannot detect sarcasm, doubt followed by praise, or irony. The semantics of language cannot be captured by frequency counting alone, and certainly not by counts that ignore long-range dependencies in the text.

Embeddings are a powerful tool to fix that. Why learn the semantics from just a reviews dataset, when we can use pretrained embeddings from the whole internet? This approach seems very reasonable, since embeddings trained on a vastly larger corpus capture more relationships between words and meaning. The choice of embeddings really matters, though. We compared word2vec (Mikolov et al., 2013), GloVe (Pennington et al., 2014) and fastText (Bojanowski et al., 2017; Mikolov et al., 2018). FastText neighbours seem to focus on the plotline and storyline of a film, while for GloVe "plot" also means story and conspiracy.

When we experimented with other architectures like LSTMs and mean pooling, we didn't see much effect or higher accuracy. Mean pooling discards the order, and the LSTM doesn't perform well, maybe due to overfitting or optimization problems.

## Standing on the shoulders of giants

Pretrained language models are very powerful. They have been trained on a vast corpus of text, and a master's student working on an NLP project doesn't have the compute, the tricks or the time to do that amount of pretraining. So why not use it to our advantage and fine-tune it on our specific task? We used the Qwen3.5 models (Qwen Team, 2026) in two sizes, 0.8B and 2B. LoRA (Hu et al., 2022) is a foundational technique that captures this idea. By training only a small number of parameters (0.4% of the 2B model), we beat our naive approach and got the highest accuracy on our dataset, 95.1%, but with about a billion times more compute. The technique is also free at inference time: we simply merge the frozen weights with the two small matrices trained on our task, so test time has no extra overhead.

![Accuracy of all our approaches compared to the sparse baseline](assets/blog/2026/group50/ladder.png)
_Best result from each family of models. The dashed line is our bigram + NB MLP. Only the 2B prompted model and the LoRA models get past it (error bars: standard deviation over five folds)._

## Who tells us which model is better?

Evaluation is very important for sentiment analysis. Is a small percentage gain in accuracy enough to say that one model performs better than another? Why stick to the old frequentist way of thinking, when we can capture uncertainty properly by building it into our analysis? ROPE (region of practical equivalence) and Monte Carlo sampling capture uncertainty better than a mere confidence interval.

Here is an example from our own experiments. Pretrained fastText vectors that we fine-tune reached 89.72% with mean pooling, while the same model with random vectors reached 89.63%. That is a difference of only 23 reviews out of 25,000. A Bayesian logistic model of which reviews each encoder gets right put the gap at +0.06 points, with a 95% interval from −1.1 to +1.3. The interval covers zero and is wide in both directions. So we cannot claim that pretraining helps here, but we cannot claim that it doesn't help either. A single accuracy number would have hidden all of this.

So sometimes you don't need to overinvest in compute; maybe there are clever ways of modelling your problem.

## References

- Bojanowski, P., Grave, E., Joulin, A., & Mikolov, T. (2017). Enriching Word Vectors with Subword Information. *Transactions of the Association for Computational Linguistics*, 5, 135–146.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *International Conference on Learning Representations (ICLR)*.
- Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). Learning Word Vectors for Sentiment Analysis. *Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics (ACL)*, 142–150.
- Mikolov, T., Grave, E., Bojanowski, P., Puhrsch, C., & Joulin, A. (2018). Advances in Pre-Training Distributed Word Representations. *Proceedings of the 11th International Conference on Language Resources and Evaluation (LREC)*.
- Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). Distributed Representations of Words and Phrases and their Compositionality. *Advances in Neural Information Processing Systems (NeurIPS)*, 26, 3111–3119.
- Pennington, J., Socher, R., & Manning, C. D. (2014). GloVe: Global Vectors for Word Representation. *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 1532–1543.
- Qwen Team. (2026). *Qwen3.5-2B* [Language model]. Hugging Face. https://huggingface.co/Qwen/Qwen3.5-2B
- Sennrich, R., Haddow, B., & Birch, A. (2016). Neural Machine Translation of Rare Words with Subword Units. *Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (ACL)*, 1715–1725.
- Wang, S., & Manning, C. D. (2012). Baselines and Bigrams: Simple, Good Sentiment and Topic Classification. *Proceedings of the 50th Annual Meeting of the Association for Computational Linguistics (ACL), Short Papers*, 90–94.

## AI disclosure

We used Claude (Anthropic) as an AI assistant while writing this post. It corrected the grammar and spelling of our text, helped us place paragraphs in a sensible order, and wrote the code that produced the three figures from our saved results files. The ideas, experiments, results and conclusions are our own, and we checked all numbers against our results tables.
