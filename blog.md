Title: Sometimes Naive Is Better

Have you ever sat with friends trying to decide which movie to watch? It can be a draining experience. Why read through all the reviews to figure out whether a movie is good or not? Let's use AI for that.

Our dataset is IMDB (Maas et al., 2011), which is perfect for sentiment analysis. It is well balanced, it has a lot of reviews, and there is no ambiguity in the labels, since neutral reviews (scores of 5 or 6) are left out.

This large corpus of text needs some care, though. After discarding useless links, cleaning up the dataset and using the well-known BPE tokenizer (Sennrich et al., 2016), our main choice was how to represent our tokens. After a thorough hyperparameter search, we had a lot of modelling choices to make. We tried token indicators, BoW and TF-IDF, and we discovered that the best way of representing tokens is Bigrams + NB + TF-IDF, which had the highest accuracy among our MLPs and LR.

This tells us that the modelling plays a huge role in the inductive biases of our architecture.
Bigrams capture the order of two words well, which plays a significant role in IMDB reviews, e.g. some examples in here. NB features capture how strongly each word leans towards a positive or a negative review, an idea that goes back to Wang and Manning (2012), who showed that simple NB features are a surprisingly strong baseline for sentiment. When we experimented with other architectures like LSTMs and mean pooling, we didn't see much effect or higher accuracy. Mean pooling discards the order, and the LSTM doesn't perform well, maybe due to overfitting or optimization problems. Embeddings come in to fix this problem. By keeping the embeddings frozen and fine-tuning with LoRA (Hu et al., 2022), we finally beat our naive approach, but with about a billion times more compute. So sometimes you don't need to overinvest in compute; maybe there are clever ways of modelling your problem.
