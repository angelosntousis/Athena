"""Review features, Bayesian error analysis, and prompt-effect estimation."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src import ROOT
from src.embeddings import (
    DIMS, EMB_DIR, adapt_tokens, imdb_splitter, token_kind,
)

FEATURES_HELP = """
Describe IMDb training reviews with the features used in Bayesian error analysis.

Two steps, run from the repository root (Athena/):

    python run.py evaluate features text        # needs only the reviews
    python run.py evaluate features embedding   # needs .local/embeddings/imdb_<model>.txt.gz

`text` writes text_features.csv.gz and `embedding` writes embedding_features.csv.gz, both under
.local/runs/features by default, with one row per review (row_id = position in the IMDb train split).

Text features
    label              1 = positive, 0 = negative
    log_length         log of the number of words (tokens with a letter)
    negation_rate      negation words per 100 words
    contrast_rate      contrast words per 100 words
    hedge_rate         hedging words per 100 words
    rare_word_rate     share of content words seen in fewer than RARE_DOCS of the reviews the
                       model trained on (the 18,000 fitting reviews of the review's own fold)

Embedding features (one column per embedding)
    sentiment_strength_<model>   |mean over content words of cos(word, sentiment direction)|, where
                                 the direction is mean(positive lexicon words) - mean(negative ones)
                                 and word scores are centred on the IMDb average
    mismatch_<model>             mean over content words of 1 - (shared nearest neighbours / K),
                                 comparing <model> with fastText (glove and word2vec only)

Word lists are rates, not counts, so they are not just another measure of length.
Reviews use the same cleanup, word splitting and folds as the supervised encoder experiments.
"""
HERE = ROOT / "results" / "analysis"
TEXT_FEATURES = HERE / "text_features.csv.gz"
EMBEDDING_FEATURES = HERE / "embedding_features.csv.gz"

NEGATIONS = {"not", "no", "never", "n't", "cannot", "nothing", "nobody", "none", "neither", "nor", "without"}
CONTRASTS = {"but", "however", "although", "though", "yet", "despite", "nevertheless"}
HEDGES = {"somewhat", "bit", "almost", "rather", "fairly", "slightly", "kinda"}

RARE_DOCS = 20          # a word is rare if it occurs in fewer fitting reviews than this
COMMON_COUNT = 20       # words seen this often in IMDb train get nearest neighbours
NEIGHBOURS = 10         # K, the neighbours compared between two embeddings
EMBEDDINGS = ("glove", "word2vec", "fasttext")
REFERENCE = "fasttext"  # meaning mismatch is measured against this embedding


def load_reviews():
    """IMDb train texts and labels, in dataset order, with the shared word tokenizer."""
    from datasets import load_dataset
    data = load_dataset("stanfordnlp/imdb", split="train")
    split = imdb_splitter()
    return [split(text) for text in data["text"]], np.array(data["label"])


def stop_words():
    from nltk.corpus import stopwords
    return set(stopwords.words("english")) | NEGATIONS | CONTRASTS | HEDGES


def content_words(tokens, stop):
    """Tokens with a letter that are not stop words or contraction pieces (n't, 's, ...)."""
    return [t for t in tokens if token_kind(t) == "word" and t not in stop and "'" not in t]


# ---------------------------------------------------------------- text features

def text_features(reviews, labels):
    from src.training import prepare_folds
    stop = stop_words()
    content = [content_words(r, stop) for r in reviews]

    rare_rate = np.full(len(reviews), np.nan)
    for fold in prepare_folds(len(reviews)).values():
        docs = Counter(w for i in fold.fit for w in set(content[i]))
        for i in fold.evaluation:
            if content[i]:
                rare_rate[i] = np.mean([docs[w] < RARE_DOCS for w in content[i]])

    rows = []
    for i, tokens in enumerate(reviews):
        words = [t for t in tokens if token_kind(t) == "word"]
        n = max(len(words), 1)
        rows.append({
            "row_id": i,
            "label": int(labels[i]),
            "log_length": np.log(n),
            "negation_rate": 100 * sum(t in NEGATIONS for t in words) / n,
            "contrast_rate": 100 * sum(t in CONTRASTS for t in words) / n,
            "hedge_rate": 100 * sum(t in HEDGES for t in words) / n,
            "rare_word_rate": rare_rate[i],
        })
    table = pd.DataFrame(rows)
    table["rare_word_rate"] = table["rare_word_rate"].fillna(0.0)
    return table


# ---------------------------------------------------------------- embedding features

def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def load_embeddings(folder):
    from src.embeddings import PretrainedEmbeddings
    return {m: PretrainedEmbeddings(str(folder / f"imdb_{m}.txt.gz"), DIMS) for m in EMBEDDINGS}


def vectors(model, words):
    return np.stack([model.vectors[model.vocab.index(w)] for w in words]).astype(np.float32)


def sentiment_scores(models, reviews, stop):
    """Signed and absolute mean sentiment of each review, as read by each embedding."""
    from nltk.corpus import opinion_lexicon
    shared = lambda words: sorted(w for w in words if all(w in m.vocab for m in models.values()))
    positive, negative = shared(opinion_lexicon.positive()), shared(opinion_lexicon.negative())
    print(f"Sentiment direction from {len(positive):,} positive and {len(negative):,} negative lexicon words")

    columns = {}
    for name, model in models.items():
        direction = unit(unit(vectors(model, positive)).mean(0) - unit(vectors(model, negative)).mean(0))
        words = [[w for w in content_words(adapt_tokens(r, name), stop) if w in model.vocab] for r in reviews]
        vocab = sorted({w for ws in words for w in ws})
        score = dict(zip(vocab, unit(vectors(model, vocab)) @ direction))
        centre = np.mean([score[w] for ws in words for w in ws])  # the average IMDb word is neutral
        signed = np.array([np.mean([score[w] for w in ws]) - centre if ws else 0.0 for ws in words])
        columns[f"sentiment_score_{name}"] = signed
        columns[f"sentiment_strength_{name}"] = np.abs(signed)
    return columns


def nearest_neighbours(model, words, k, batch=2048):
    """For each word, the set of indices (into words) of its k closest other words by cosine."""
    x = unit(vectors(model, words))
    result = []
    for start in range(0, len(words), batch):
        sim = x[start:start + batch] @ x.T
        sim[np.arange(sim.shape[0]), np.arange(start, start + sim.shape[0])] = -np.inf  # not itself
        top = np.argpartition(-sim, k, axis=1)[:, :k]
        result.extend(set(row) for row in top)
    return result


def mismatch_scores(models, reviews, stop):
    """Mean share of each review's common content words whose neighbours differ from fastText's."""
    counts = Counter(w for r in reviews for w in content_words(r, stop))
    common = sorted(w for w, c in counts.items() if c >= COMMON_COUNT and all(w in m.vocab for m in models.values()))
    print(f"Nearest neighbours among {len(common):,} content words seen >= {COMMON_COUNT} times and known to all models")
    index = {w: i for i, w in enumerate(common)}
    reference = nearest_neighbours(models[REFERENCE], common, NEIGHBOURS)

    columns = {}
    for name in EMBEDDINGS:
        if name == REFERENCE:
            continue
        own = nearest_neighbours(models[name], common, NEIGHBOURS)
        word_mismatch = np.array([1 - len(a & b) / NEIGHBOURS for a, b in zip(own, reference)])
        print(f"  {name} vs {REFERENCE}: mean word mismatch {word_mismatch.mean():.2f}")
        columns[f"mismatch_{name}"] = np.array([
            np.mean([word_mismatch[index[w]] for w in ws]) if ws else 0.0
            for ws in ([w for w in content_words(r, stop) if w in index] for r in reviews)
        ])
    return columns


def embedding_features(reviews, folder):
    models = load_embeddings(folder)
    stop = stop_words()
    columns = {"row_id": np.arange(len(reviews))}
    columns.update(sentiment_scores(models, reviews, stop))
    columns.update(mismatch_scores(models, reviews, stop))
    return pd.DataFrame(columns)


def features_main(argv=None):
    parser = argparse.ArgumentParser(description=FEATURES_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["text", "embedding"])
    parser.add_argument("--embeddings-dir", type=Path, default=EMB_DIR)
    parser.add_argument("--out", type=Path, default=ROOT / ".local" / "runs" / "features")
    args = parser.parse_args(argv)
    reviews, labels = load_reviews()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.step == "text":
        table, name = text_features(reviews, labels), "text_features.csv.gz"
    else:
        table, name = embedding_features(reviews, args.embeddings_dir), "embedding_features.csv.gz"
    table.to_csv(args.out / name, index=False, float_format="%.6g")
    print(f"Wrote {len(table)} rows to {args.out / name}")


def numpyro_model(num_systems, sys_id, features, correctness=None, s_std=1., w_std=1.):
    """
    Defines a Bayesian regressor for correctness.

    The model looks roughly as follows.

    Observables:
        * c[n] is the correctness label for the nth observation
        * s[n] is the system that produced the nth observation
        * f[n] is the vector of I features that describe the nth input
    Latent parameters:
        * global_mean: a scalar
        * sys_shift: a vector of scalars, one per system
        * w: a collection of I-dimensional weights, one I-dimensional vector per system

    Likelihood function:

        c[n] | s[n], f[n] ~ Bernoulli(sigmoid(logit[n]))
            where logit[n] = global_mean + sys_shift[s[n]] + dot(w[s[n]], f[n])

    Priors:
        * Laplace(0,1) priors on all parameters


    num_systems: (int) a number S of systems
    sys_id: [N] a vector of size N, each position indicates which system (from 0 to S-1) produced the measurement
    features: [N, I] for each observation this is an I-dimensional vector of features
    correctness: [N] a vector of size N, each position indicates whether the system made a correct prediction or not
    """
    import jax
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    n, d = features.shape

    # a prior for the global mean logit
    global_mean = numpyro.sample("global_mean", dist.Normal(0.0, 2.0))

    # per system, a prior for the linear shift and for the slope of each feature
    with numpyro.plate("systems", num_systems):
        sys_shift = numpyro.sample(
            "sys_shift", dist.Laplace(0.0, s_std)
        )

        # One D-dimensional vector per system: shape (num_systems, d).
        w = numpyro.sample(
            "w",
            dist.Laplace(0.0, w_std).expand([d]).to_event(1),
        )

    # Define the logit as a linear combination of latent parameters and their linear interaction with features
    mu = (
        global_mean
        + sys_shift[sys_id]
        + jnp.sum(w[sys_id] * features, axis=-1)
    )

    mu = numpyro.deterministic('logit', mu)

    # Using logits directly is more numerically stable than sigmoid (ie, the Bernoulli distribution implementation uses sigmoid where necessary)
    numpyro.sample(
        "correctness",
        dist.Bernoulli(logits=mu),
        obs=correctness,
    )

    # Evaluate EVERY system on the SAME feature/item/class settings.
    # Shape: (n_observations, num_systems).
    comparison_logits = (
        global_mean
        + sys_shift[None, :]
        + features @ w.T
    )

    # Average correctness probability over this shared evaluation set.
    # Shape: (num_systems,).
    mean_probability = numpyro.deterministic(
        "accuracy",
        jnp.mean(jax.nn.sigmoid(comparison_logits), axis=0),
    )

    # Shape: (num_systems, num_systems).
    numpyro.deterministic(
        "accuracy_difference",
        mean_probability[:, None] - mean_probability[None, :],
    )

ERROR_ANALYSIS_HELP = """
Which review features predict where the IMDb classifiers succeed or fail?

Fits the Bayesian logistic model implemented here, a regression of
"was this prediction correct?", to the out-of-fold predictions of the 9 systems in SYSTEMS, using
the review features extracted by this module. Run from the repository root (Athena/):

    python run.py evaluate features text
    python run.py evaluate features embedding
    python run.py evaluate error-analysis --features-dir .local/runs/features

Options: --reviews (random subset size, default 5000), --chains, --warmup, --samples, --seed,
--text-only (skip the embedding features), --out (default .local/runs/error-analysis/).

Writes to --out:
    accuracy.csv      observed and posterior accuracy of each system on the subset
    weights.csv       each system's weight per feature: median, 95% interval, P(weight > 0)
    comparisons.csv   the design-choice comparisons in COMPARISONS: accuracy difference and the
                      difference in each feature weight, with P(first system > second)
    correlations.csv  correlations between the features, to spot near-duplicates
    convergence.txt   divergences, worst r_hat and smallest effective sample size
    accuracy.png, weights.png
    posterior.npz     every sample, shaped (chain, draw, ...), with the system, feature and review
                      ids; az.from_dict(posterior={...}) turns it into arviz data if needed

Features are standardised, so a weight is the change in log-odds of a correct prediction per
standard deviation of the feature. A system's accuracy is its average probability of being
correct over the same reviews as every other system, so accuracies are directly comparable.
"""

PREDICTIONS = ROOT / "results" / "encoders"

# name: (W&B run id, encoder, embedding, weights). All LSTMs are the 1-layer, 20-unit baseline.
SYSTEMS = {
    "pool-glove": ("dl4cj64u", "embed-and-pool", "glove", "frozen"),
    "pool-word2vec": ("3ut26gpz", "embed-and-pool", "word2vec", "frozen"),
    "pool-fasttext": ("rsa2q3qs", "embed-and-pool", "fasttext", "frozen"),
    "pool-fasttext-tuned": ("zr17jbgj", "embed-and-pool", "fasttext", "fine-tuned"),
    "pool-random": ("f774fbb1", "embed-and-pool", "fasttext", "random-trainable"),
    "lstm-glove": ("7e5avnkt", "lstm", "glove", "frozen"),
    "lstm-word2vec": ("3cwzsntd", "lstm", "word2vec", "frozen"),
    "lstm-fasttext": ("7h58qpb5", "lstm", "fasttext", "frozen"),
    "lstm-fasttext-tuned": ("zxn1n2hg", "lstm", "fasttext", "fine-tuned"),
}

TEXT_COLUMNS = ["label", "log_length", "negation_rate", "contrast_rate", "hedge_rate", "rare_word_rate"]
# sentiment_strength_word2vec is left out: it correlates 0.95 with fastText's, so the two weights
# could not be told apart. features.py still computes it.
EMBEDDING_COLUMNS = ["sentiment_strength_glove", "sentiment_strength_fasttext", "mismatch_glove", "mismatch_word2vec"]

# (first, second, design choice): "is first better than second, and on which reviews?"
COMPARISONS = [
    ("pool-fasttext", "pool-glove", "embedding (pool)"),
    ("pool-word2vec", "pool-glove", "embedding (pool)"),
    ("pool-fasttext", "pool-word2vec", "embedding (pool)"),
    ("lstm-fasttext", "lstm-glove", "embedding (lstm)"),
    ("lstm-word2vec", "lstm-glove", "embedding (lstm)"),
    ("lstm-fasttext", "lstm-word2vec", "embedding (lstm)"),
    ("pool-fasttext-tuned", "pool-fasttext", "fine-tuning (pool)"),
    ("lstm-fasttext-tuned", "lstm-fasttext", "fine-tuning (lstm)"),
    ("pool-fasttext-tuned", "pool-random", "pretraining (pool)"),
    ("lstm-glove", "pool-glove", "encoder"),
    ("lstm-word2vec", "pool-word2vec", "encoder"),
    ("lstm-fasttext", "pool-fasttext", "encoder"),
    ("lstm-fasttext-tuned", "pool-fasttext-tuned", "encoder"),
]


def check_systems():
    """Make sure every run id is the configuration its name claims."""
    configs = pd.read_csv(PREDICTIONS / "configurations.csv").set_index("run_id")
    for name, (run_id, encoder, embedding, weights) in SYSTEMS.items():
        row = configs.loc[run_id]
        found = (row.encoder, row.embedding, row.weights, row.fit_fraction)
        if found != (encoder, embedding, weights, 1) or (encoder == "lstm" and (row.hidden_size, row.num_layers) != (20, 1)):
            raise ValueError(f"{name}: run {run_id} is {found}")


def load_table(text_only):
    columns = ["row_id", "true_label"] + [f"{run_id}_prediction" for run_id, *_ in SYSTEMS.values()]
    table = pd.read_csv(PREDICTIONS / "all_configurations_oof.csv.gz", usecols=columns)
    for path in [TEXT_FEATURES] + ([] if text_only else [EMBEDDING_FEATURES]):
        if not path.exists():
            step = "text" if path == TEXT_FEATURES else "embedding"
            raise FileNotFoundError(f"{path.name} is missing. Extract with: python run.py evaluate features {step}; then use error-analysis --features-dir .local/runs/features")
        table = table.merge(pd.read_csv(path), on="row_id", validate="one_to_one")
    if not (table["label"] == table["true_label"]).all():
        raise ValueError("Feature labels do not match the prediction labels.")
    return table


def fit(sys_id, x, correct, args):
    """NUTS on the tutorial model, without storing one logit per row and sample."""
    import jax.numpy as jnp
    from jax import random
    from numpyro.handlers import block
    from numpyro.infer import MCMC, NUTS


    mcmc = MCMC(
        NUTS(block(numpyro_model, hide=["logit"]), target_accept_prob=0.9),
        num_warmup=args.warmup, num_samples=args.samples, num_chains=args.chains,
        chain_method="parallel", progress_bar=True,
    )
    mcmc.run(random.PRNGKey(args.seed), num_systems=len(SYSTEMS), sys_id=jnp.asarray(sys_id, dtype=jnp.int32),
             features=jnp.asarray(x), correctness=jnp.asarray(correct, dtype=jnp.int32))
    return mcmc


def interval(samples, axis=0):
    lo, mid, hi = np.percentile(samples, [2.5, 50, 97.5], axis=axis)
    return mid, lo, hi


def summarise(mcmc, systems, features, observed, out):
    from numpyro.diagnostics import summary
    s = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}

    acc = pd.DataFrame({"system": systems, "observed": observed})
    acc["median"], acc["low_95"], acc["high_95"] = interval(s["accuracy"])
    acc.to_csv(out / "accuracy.csv", index=False, float_format="%.4f")

    rows = []
    for i, system in enumerate(systems):
        for j, feature in enumerate(features):
            w = s["w"][:, i, j]
            rows.append([system, feature, *interval(w), (w > 0).mean()])
    weights = pd.DataFrame(rows, columns=["system", "feature", "median", "low_95", "high_95", "p_positive"])
    weights.to_csv(out / "weights.csv", index=False, float_format="%.4f")

    rows, index = [], {name: i for i, name in enumerate(systems)}
    for a, b, choice in COMPARISONS:
        ia, ib = index[a], index[b]
        quantities = {"accuracy": s["accuracy"][:, ia] - s["accuracy"][:, ib]}
        quantities.update({f: s["w"][:, ia, j] - s["w"][:, ib, j] for j, f in enumerate(features)})
        for quantity, diff in quantities.items():
            rows.append([choice, a, b, quantity, *interval(diff), (diff > 0).mean()])
    comparisons = pd.DataFrame(rows, columns=["design_choice", "first", "second", "quantity",
                                              "median_difference", "low_95", "high_95", "p_first_higher"])
    comparisons.to_csv(out / "comparisons.csv", index=False, float_format="%.4f")

    stats = summary(mcmc.get_samples(group_by_chain=True), group_by_chain=True)
    params = ["global_mean", "sys_shift", "w"]
    r_hat = max(float(np.max(stats[p]["r_hat"])) for p in params)
    n_eff = min(float(np.min(stats[p]["n_eff"])) for p in params)
    divergences = int(np.asarray(mcmc.get_extra_fields()["diverging"]).sum())
    verdict = "OK" if r_hat < 1.01 and divergences == 0 else "CHECK: do not trust these results yet"
    report = (f"divergences: {divergences}\nworst r_hat: {r_hat:.4f} (want < 1.01)\n"
              f"smallest effective sample size: {n_eff:.0f}\nverdict: {verdict}\n")
    (out / "convergence.txt").write_text(report)
    return acc, weights, comparisons, report


def plot(acc, weights, systems, features, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colour = {s: ("tab:blue" if s.startswith("pool") else "tab:orange") for s in systems}
    y = np.arange(len(systems))[::-1]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(acc["median"], y, xerr=[acc["median"] - acc["low_95"], acc["high_95"] - acc["median"]],
                fmt="none", ecolor="grey")
    ax.scatter(acc["median"], y, c=[colour[s] for s in systems], zorder=3)
    ax.set_yticks(y, systems)
    ax.set_xlabel("posterior accuracy (median, 95% interval)")
    fig.tight_layout()
    fig.savefig(out / "accuracy.png", dpi=150)

    cols = 3
    fig, axes = plt.subplots(-(-len(features) // cols), cols, figsize=(4 * cols, 2.6 * -(-len(features) // cols)),
                             sharey=True, squeeze=False)
    for ax, feature in zip(axes.flat, features):
        w = weights[weights.feature == feature].set_index("system").loc[systems]
        ax.axvline(0, color="black", lw=0.8)
        ax.errorbar(w["median"], y, xerr=[w["median"] - w["low_95"], w["high_95"] - w["median"]],
                    fmt="none", ecolor="grey")
        ax.scatter(w["median"], y, c=[colour[s] for s in systems], zorder=3, s=15)
        ax.set_title(feature, fontsize=10)
        ax.set_yticks(y, systems, fontsize=8)
    for ax in axes.flat[len(features):]:
        ax.axis("off")
    fig.supxlabel("weight: change in log-odds of a correct prediction per standard deviation")
    fig.tight_layout()
    fig.savefig(out / "weights.png", dpi=150)


def error_analysis_main(argv=None):
    global TEXT_FEATURES, EMBEDDING_FEATURES
    parser = argparse.ArgumentParser(description=ERROR_ANALYSIS_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reviews", type=int, default=5000, help="Random subset of reviews (all 9 systems each)")
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0, help="Seed for the review subset and for MCMC")
    parser.add_argument("--text-only", action="store_true", help="Leave out the embedding features")
    parser.add_argument("--out", type=Path, default=ROOT / ".local" / "runs" / "error-analysis")
    parser.add_argument("--features-dir", type=Path, default=ROOT / "results" / "analysis")
    args = parser.parse_args(argv)
    TEXT_FEATURES = args.features_dir / "text_features.csv.gz"
    EMBEDDING_FEATURES = args.features_dir / "embedding_features.csv.gz"

    # Must happen before JAX starts, so that the chains run in parallel on CPU cores.
    import numpyro
    numpyro.set_host_device_count(args.chains)

    check_systems()
    table = load_table(args.text_only)
    features = TEXT_COLUMNS + ([] if args.text_only else EMBEDDING_COLUMNS)
    rng = np.random.default_rng(args.seed)
    if args.reviews < len(table):
        table = table.iloc[np.sort(rng.choice(len(table), args.reviews, replace=False))]
    args.out.mkdir(parents=True, exist_ok=True)

    corr = table[features].corr()
    corr.to_csv(args.out / "correlations.csv", float_format="%.3f")
    pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(features) for b in features[i + 1:] if abs(corr.loc[a, b]) > 0.7]
    for a, b, r in pairs:
        print(f"Warning: {a} and {b} are strongly correlated (r = {r:.2f}); their weights will be hard to separate.")

    systems = list(SYSTEMS)
    x = table[features].to_numpy(dtype=float)
    x = (x - x.mean(0)) / np.sqrt(x.var(0) + 1e-5)  # Stabilized standardization used in the original analysis
    sys_id = np.repeat(np.arange(len(systems)), len(table))
    correct = np.concatenate([(table[f"{SYSTEMS[s][0]}_prediction"] == table.true_label).to_numpy() for s in systems])
    observed = correct.reshape(len(systems), -1).mean(1)
    print(f"Fitting {len(systems)} systems x {len(table):,} reviews = {len(correct):,} rows, {len(features)} features")

    mcmc = fit(sys_id, np.tile(x, (len(systems), 1)), correct, args)

    acc, weights, comparisons, report = summarise(mcmc, systems, features, observed, args.out)
    plot(acc, weights, systems, features, args.out)
    samples = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=True).items()}
    np.savez_compressed(args.out / "posterior.npz", systems=systems, features=features,
                        review_ids=table.row_id.to_numpy(), **samples)

    print("\n" + report)
    print(acc.to_string(index=False, float_format="%.4f"))
    print(f"\nResults in {args.out}")


PROMPT_EFFECTS_HELP = """Bayesian estimate of how much each prompt / decoding parameter changes accuracy, one model size at a time.

All per-fold accuracies of one model (zero-shot and few-shot CSVs in results/prompting) go into one linear model:

    accuracy[config, fold] ~ Normal(alpha + fold[f] + X[config] @ beta, sigma[config])

- Reference prompt (all indicators 0): multiple choice, no role, triple quotes, space after "Review:",
  "Pick a correct option.", greedy decoding, zero-shot.
- beta: one coefficient per changed setting (treatment coding against the reference). Where a setting was run under
  both framings, a "<setting> x direct" interaction is added, so the effect is reported for each framing separately.
- "Examples: k per class" is the effect of random examples in random order; the order and selection effects are added
  on top of it and are shared by 1 and 2 examples per class (no k x order or k x selection interaction).
- fold[f]: shared fold offsets, so configurations are compared within the same test reviews (paired).
- sigma[config]: each configuration has its own noise level (0.8B few-shot configurations range from 1.3 to 9 points
  SD over folds), pooled within its group (zero-shot greedy, zero-shot sampled, few-shot with 1 or 2 examples per
  class): log sigma[config] ~ Normal(log_sigma[group], s), so 5 folds per configuration are enough.
- Priors: alpha ~ N(0.9, 0.1), beta ~ N(0, 0.05) (5 points), fold ~ N(0, tau), tau ~ HalfNormal(0.02),
  log_sigma[group] ~ N(log 0.01, 1), s ~ HalfNormal(0.5).

Besides one row per setting, every few-shot setup that was run (examples per class x order x choice) is reported against
zero-shot with the same framing ("Few-shot vs zero-shot: ..."), i.e. against the best prompt for multiple choice.

Output per effect: posterior mean and 95% HDI in accuracy points, P(effect > 0), and P(|effect| < ROPE) with the same
ROPE as the correlated t-tests (0.5 points). Written to .local/runs/prompt-effects/bayes_effects_<model>.csv.

usage: python run.py evaluate prompt-effects --model_name qwen3.5-0.8b [--draws 2000]
"""
RESULTS = ROOT / "results" / "prompting"
ROPE = 0.005

# column name -> (label, predicate on a row)
SETTINGS = {
    "direct": ("Framing: direct (vs multiple choice)", lambda r: r.framing == "direct"),
    "role_bot": ("Role: bot (vs none)", lambda r: r.role == "bot"),
    "quotes_none": ('Quotes: none (vs """)', lambda r: r.quotes == "none"),
    "quotes_single": ('Quotes: single " (vs """)', lambda r: r.quotes == "single"),
    "sep_newline": ('New line after "Review:" (vs space)', lambda r: r.sep == "newline"),
    "instr_letter": ('Instruction: "Answer with one letter."', lambda r: r.instr == "letter"),
    "instr_keywords": ("Instruction: keywords first", lambda r: r.instr == "keywords"),
    "top_p_0.5": ("Sampling: top-p 0.5 (vs greedy)", lambda r: r.sampling == "t1-p0.5-k0"),
    "top_p_0.8": ("Sampling: top-p 0.8", lambda r: r.sampling == "t1-p0.8-k0"),
    "top_p_0.95": ("Sampling: top-p 0.95", lambda r: r.sampling == "t1-p0.95-k0"),
    "top_k_5": ("Sampling: top-k 5", lambda r: r.sampling == "t1-p1-k5"),
    "top_k_20": ("Sampling: top-k 20", lambda r: r.sampling == "t1-p1-k20"),
    "top_k_50": ("Sampling: top-k 50", lambda r: r.sampling == "t1-p1-k50"),
    "k1": ("Examples: 1 per class (vs zero-shot)", lambda r: r.k == 1),
    "k2": ("Examples: 2 per class (vs zero-shot)", lambda r: r.k == 2),
    "order_pos_first": ("Example order: positives first (vs random)", lambda r: r.order == "pos-first"),
    "order_neg_first": ("Example order: negatives first (vs random)", lambda r: r.order == "neg-first"),
    "sel_hard": ("Example choice: hard (vs random)", lambda r: r.selection == "hard"),
    "sel_easy": ("Example choice: easy (vs random)", lambda r: r.selection == "easy"),
}


EXAMPLE_COLS = {"k1", "k2", "order_pos_first", "order_neg_first", "sel_hard", "sel_easy"}


ORDER_NAMES = {"random": "random order", "pos-first": "positives first", "neg-first": "negatives first"}


def few_shot_label(k, order, selection):
    """Name of a few-shot setup compared with zero-shot, e.g. 'Few-shot vs zero-shot: 1 per class, hard, random order'."""
    return f"Few-shot vs zero-shot: {k} per class, {selection}, {ORDER_NAMES[order]}"


def hdi(samples, prob):
    """Narrowest interval holding `prob` of the samples."""
    s = np.sort(samples)
    n = int(np.ceil(prob * len(s)))
    i = np.argmin(s[n - 1:] - s[:len(s) - n + 1])
    return s[i], s[i + n - 1]


def load(model, results=RESULTS):
    zs = pd.read_csv(results / f"zero-shot_{model}_folds.csv")
    zs["k"], zs["order"], zs["selection"] = 0, "", ""
    zs["group"] = np.where(zs.sampling == "greedy", "zero-shot greedy", "zero-shot sampled")
    frames = [zs]
    fs_path = results / f"few-shot_{model}_folds.csv"
    if fs_path.exists():
        fs = pd.read_csv(fs_path)
        fs["sep"], fs["instr"], fs["sampling"] = "space", "pick", "greedy"
        fs["group"] = "few-shot k=" + fs.k.astype(str)
        frames.append(fs)
    cols = ["config", "framing", "role", "quotes", "sep", "instr", "sampling", "k", "order", "selection", "group",
            "fold", "accuracy"]
    return pd.concat([f[cols] for f in frames], ignore_index=True)


def design(df):
    X = pd.DataFrame({c: df.apply(f, axis=1).astype(float) for c, (_, f) in SETTINGS.items()})
    X = X.loc[:, X.any()]
    direct = X["direct"] if "direct" in X else pd.Series(0.0, index=X.index)
    for c in list(X.columns):
        if c == "direct":
            continue
        inter = X[c] * direct
        # identifiable only if the setting was also run under multiple choice and under direct
        if inter.any() and (X[c] * (1 - direct)).any():
            X[f"{c}:direct"] = inter
    return X


def prompt_effects_main(argv=None):
    ap = argparse.ArgumentParser(description=PROMPT_EFFECTS_HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results", type=Path, default=RESULTS, help="directory of prompt fold CSVs")
    ap.add_argument("--out", type=Path, default=ROOT / ".local" / "runs" / "prompt-effects")
    args = ap.parse_args(argv)

    import arviz as az
    import pymc as pm

    df = load(args.model_name, args.results)
    X = design(df)
    folds = df.fold.astype(int).values
    groups, g_idx = np.unique(df.group, return_inverse=True)
    print(f"{args.model_name}: {len(df)} fold results, {df.config.nunique()} configurations, "
          f"{X.shape[1]} coefficients, noise groups {list(groups)}")

    configs, c_idx = np.unique(df.config, return_inverse=True)
    cfg_group = np.array([g_idx[c_idx == i][0] for i in range(len(configs))])
    with pm.Model(coords={"coef": list(X.columns), "fold": np.arange(folds.max() + 1), "group": list(groups),
                          "config": list(configs)}):
        alpha = pm.Normal("alpha", 0.9, 0.1)
        beta = pm.Normal("beta", 0, 0.05, dims="coef")
        tau = pm.HalfNormal("tau", 0.02)
        fold_z = pm.Normal("fold_z", 0, 1, dims="fold")
        log_sigma = pm.Normal("log_sigma", np.log(0.01), 1, dims="group")
        s = pm.HalfNormal("s", 0.5)
        sigma_z = pm.Normal("sigma_z", 0, 1, dims="config")
        sigma = pm.Deterministic("sigma", pm.math.exp(log_sigma[cfg_group] + s * sigma_z), dims="config")
        mu = alpha + tau * fold_z[folds] + pm.math.dot(X.values, beta)
        pm.Normal("y", mu, sigma[c_idx], observed=df.accuracy.values)
        idata = pm.sample(args.draws, tune=2000, chains=4, target_accept=0.99, random_seed=args.seed,
                          progressbar=False)

    summ = az.summary(idata, var_names=["beta", "sigma", "tau", "log_sigma", "s"])
    print(f"max r_hat {summ.r_hat.max():.3f}, min ess_bulk {summ.ess_bulk.min():.0f}, "
          f"divergences {int(idata.sample_stats.diverging.sum())}")
    post = idata.posterior["beta"].stack(s=("chain", "draw")).transpose("s", "coef").values
    post = pd.DataFrame(post, columns=X.columns)

    # effect of each setting under each framing it was run with
    effects = {}
    for c in X.columns:
        if c.endswith(":direct"):
            continue
        label = SETTINGS[c][0]
        if c == "direct":
            effects[(label, "multiple choice -> direct")] = post[c]
            continue
        on_mcq = ((X[c] == 1) & (X.get("direct", 0) == 0)).any()
        if on_mcq:
            effects[(label, "multiple choice")] = post[c]
        if f"{c}:direct" in X:
            effects[(label, "direct")] = post[c] + post[f"{c}:direct"]
        elif not on_mcq:
            effects[(label, "direct")] = post[c]

    n_cfgs = {}
    for c in X.columns:
        if not c.endswith(":direct"):
            n_cfgs[SETTINGS[c][0]] = df.loc[X[c] == 1, "config"].nunique()

    # every few-shot setup against zero-shot with the same framing, role and quotes (for multiple choice: the best
    # prompt): the sum of its example coefficients, including the direct interactions
    ex_cols = [c for c in X.columns if c.split(":")[0] in EXAMPLE_COLS]
    shots = df[df.k > 0].assign(_i=lambda d: d.index).drop_duplicates(["framing", "k", "order", "selection"])
    for _, r in shots.sort_values(["framing", "k", "order", "selection"], ascending=[False, True, False, False]).iterrows():
        x = X.loc[r._i, ex_cols]
        label = few_shot_label(r.k, r.order, r.selection)
        effects[(label, "multiple choice" if r.framing == "mcq" else "direct")] = post[ex_cols] @ x.values
        n_cfgs[label] = df.loc[(df.framing == r.framing) & (df.k == r.k) & (df.order == r.order) &
                               (df.selection == r.selection), "config"].nunique()

    rows = []
    for (label, framing), s in effects.items():
        s = s.values
        lo, hi = hdi(s, 0.95)
        n_cfg = n_cfgs[label]
        rows.append({"model": args.model_name, "parameter": label, "framing": framing,
                     "effect_points": 100 * s.mean(), "hdi95_low": 100 * lo, "hdi95_high": 100 * hi,
                     "p_positive": (s > 0).mean(), "p_rope": (np.abs(s) < ROPE).mean(),
                     "p_better_than_rope": (s > ROPE).mean(), "p_worse_than_rope": (s < -ROPE).mean(),
                     "configs_with_setting": n_cfg})
    out = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"bayes_effects_{args.model_name}.csv"
    out.to_csv(path, index=False)
    pd.set_option("display.width", 200)
    print(out.drop(columns="model").round(3).to_string(index=False))
    print(f"baseline (reference prompt, mean over folds): {idata.posterior['alpha'].mean().item():.4f}")
    sd = 100 * idata.posterior["sigma"].mean(("chain", "draw")).to_series()
    print("noise SD per configuration (points): min", round(sd.min(), 2), sd.idxmin(), "max", round(sd.max(), 2), sd.idxmax())
    print("wrote", path)


