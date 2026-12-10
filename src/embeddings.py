"""Pretrained word representations: vocabulary, text adaptation, coverage and export.

This module loads existing GloVe/fastText/word2vec representations; it does not
pretrain those models. Export only the IMDb vocabulary before neural training.
Run ``python run.py representations --help`` for the preparation commands.
"""

import argparse
import gzip
import re
import sys
from collections import Counter
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from src import ROOT
EMB_DIR = ROOT / ".local" / "embeddings"
DIMS = 300

MODELS = {
    "glove": {"file": "glove.2024.wikigiga.300d.zip", "format": "text", "header": False},
    "fasttext": {"file": "crawl-300d-2M.vec.zip", "format": "text", "header": True},
    "word2vec": {"file": "word2vec-google-news-300.gz", "format": "binary", "header": True},
}

MODEL_RULES = {
    "glove": {"replace": {"cannot": ["can", "not"]}},
    "fasttext": {"replace": {"n't": ["'t"]}, "before_nt": {"ca": "can", "wo": "won"}, "add_n_before_nt": True},
    "word2vec": {"replace": {"n't": ["not"]}, "before_nt": {"ca": "can", "wo": "will", "sha": "shall"},
                 "hash_digits": True, "drop_punctuation": True},
}

PROBES = {
    "contractions": ["n't", "did", "didn't", "didn", "'t", "t", "ca", "can't", "wo", "won't",
                     "'s", "it's", "'re", "'ll", "'ve", "'m", "'d"],
    "punctuation": [".", ",", "!", "?", "...", "…", "!!", "?!", '"', "``", "''", "'", "-", "--",
                    "(", "-lrb-", ":", ";", "/", "&", "*", ":)"],
    "hyphens": ["well-made", "over-the-top", "b-movie", "must-see", "low-budget", "made-for-tv",
                "well_made", "over_the_top", "must_see", "low_budget"],
    "numbers": ["8", "10", "8/10", "7/10", "1/10", "2", "1990", "1990s", "80s", "#", "##", "####",
                "#/##", "##s"],
    "function words": ["a", "the", "of", "to", "and", "is", "not", "no", "never", "but"],
    "case": ["good", "Good", "GOOD", "kubrick", "Kubrick", "imdb", "IMDb", "IMDB"],
    "phrases": ["New_York", "special_effects", "waste_of_time", "must_see", "worth_watching"],
    "review words": ["movie", "film", "cheesy", "meh", "lame", "rewatchable", "unwatchable",
                     "overacted", "underrated", "overrated", "cringe", "spoilers"],
}

class Vocabulary:
    """
    This is a helper class that wraps around a list of symbols/words/tokens and provides
    functions to map from str to int.
    """

    def __init__(self, init: list, default: str, frozen=False):
        if default not in init:
            raise ValueError("The default token must be in the init list")
        self.words = list(init)
        self._str2int = {w: i for i, w in enumerate(self.words)}
        self._default_word = default
        self._default_index = self._str2int[self._default_word]
        self._frozen = frozen

    @property
    def default_word(self):
        return self._default_word

    @property
    def default_index(self):
        return self._default_index

    def freeze(self):
        """After this operation add(.) no longer expands the vocabulary"""
        self._frozen = True

    def add(self, word: str) -> int:
        """
        Add a word to the vocabulary and return its id (existing words are not added again).
        If the vocabulary is frozen this adds nothing and returns the id of the default.
        """
        if self._frozen:
            return self.index(word)

        i = self._str2int.get(word, -1)
        if i < 0:
            i = len(self.words)
            self.words.append(word)
            self._str2int[word] = i
        return i

    def index(self, word: str) -> int:
        """Convert word to 0-based integer (0-based because Python lists are 0-based)"""
        return self._str2int.get(word, self.default_index)

    def word(self, index: int) -> str:
        """Convert an 0-based integer to a word"""
        if index >= len(self):  # if the index is out of bounds, we return the default str
            return self.default_word
        else:
            return self.words[index]

    def __contains__(self, word: str):
        return word in self._str2int

    def __len__(self):
        """Size of vocabulary"""
        return len(self.words)

    def __iter__(self):
        """Iterate over words"""
        return iter(self.words)

    def items(self):
        """Iterates over pairs of the kind (index, word) for all words in the vocabulary"""
        return enumerate(self.words)

    def __str__(self):
        return "\n".join(f"{i} {w}" for i, w in self.items())

def read_lines_from_file(path, encoding="utf-8"):
    if path.endswith('.txt'):
        with open(path, 'r', encoding=encoding) as f:
            for line in f:
                yield line.strip()
    elif path.endswith('.gz'):
        with gzip.open(path, 'rt', encoding=encoding) as f:
            for line in f:
                yield line.strip()
    elif path.endswith('.zip'):
        with ZipFile(path) as archive:
            members = archive.namelist()

            if len(members) != 1:
                raise ValueError(
                    f"Expected exactly one .txt file in {path}, "
                    f"found {len(members)}: {members}"
                )

            with archive.open(members[0]) as f:
                with TextIOWrapper(f, encoding=encoding) as text:
                    for line in text:
                        yield line.strip()
    else:
        raise ValueError(f"Unknown format: {path}")

class PretrainedEmbeddings:
    """
    Load an embedding matrix (stored in one of the supported files, see read_lines_from_file)
     and gives structured access to it.
    """

    def __init__(self, path, num_dims, unk_token="<unk>", pad_token="<pad>", encoding="utf-8", skip_first_line=False):
        """
        path: text/gz/zip file with embeddings
        num_dims: dimensionality of embeddings
        unk_token: special token reserve for words not in the table, we use the average of all embeddings as the unk embedding
        pad_token: special token used for batching sequences of variable length, we use a vector of zeros
        encoding: encoding of the embeddings file
        skip_first_line: some embedding files have metadata in the first line
        """
        vectors = [
            np.zeros(num_dims, dtype=np.float32),  # pad
            np.zeros(num_dims, dtype=np.float32) # unk placeholder
        ]
        self.vocab = Vocabulary(init=[pad_token, unk_token], default=unk_token)
        self.num_dims = num_dims
        self.unk_token = unk_token
        self.pad_token = pad_token

        for line_num, line in enumerate(read_lines_from_file(path, encoding=encoding)):
            if skip_first_line and line_num == 0:
                continue
            parts = line.split()
            word = parts[0].lower() # as we don't know much about their preprocessing, let's lowercase words here
            values = parts[1:]
            if len(values) != num_dims: # avoids some known problems with these files
                continue
            vector = np.array(values).astype(np.float32)
            if word in self.vocab:
                continue  # better skip clashes, if any
            self.vocab.add(word)
            vectors.append(vector)

        # [num_words, num_dims]
        vectors = np.stack(vectors, axis=0)
        # unk embedding is the mean of all others after pad (that's the "center" of the space)
        vectors[self.vocab.default_index] = np.mean(vectors[2:, :], 0)
        self.vectors = vectors
        # we freeze the vocab to avoid having it out of sync with the vectors
        self.vocab.freeze()
        assert self.vectors.shape[0] == len(self.vocab), "Mismatch between vocab and vectors"

    def __contains__(self, word: str):
        """Test whether or not a word (or its lowercased version) is in the vocabulary"""
        return word.lower() in self.vocab

    def index(self, word: str):
        """Return the id of a word (or of its lowercased version) or 0 (by definition, id of unk_token)"""
        return self.vocab.index(word.lower())

    def word(self, i: int):
        """Return the word associated with an id"""
        return self.vocab.word(i)

    def __getitem__(self, i: int):
        """Return self.vectors[i]"""
        return self.vectors[i]  # this will raise an exceptino if i is out of bounds

    def embed_word(self, word: str):
        """Return the vector representation of the word (or its lowercased version, or unk)"""
        i = self.index(word)
        return self.vectors[i]

    def embed_sequence(self, tokens: list):
        """Return a list of embeddings, one for each token in the input list"""
        return [self.embed_word(t) for t in tokens]

def _open_text(path):
    """Text stream of a .zip (with exactly one member), .gz or plain text file."""
    if path.suffix == ".zip":
        archive = ZipFile(path)
        members = archive.namelist()
        if len(members) != 1:
            raise ValueError(f"Expected one file in {path}, found {members}")
        return TextIOWrapper(archive.open(members[0]), encoding="utf-8", errors="replace")
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")

def iter_text_entries(path, header):
    """
    Yields (word, values) for each line "word v1 ... v300" of a text embedding file, where values
    is the unparsed string of numbers. Lines that PretrainedEmbeddings would skip (a word that
    contains whitespace, or the wrong number of values) are skipped here too.
    """
    with _open_text(path) as f:
        if header:
            next(f)
        for line in f:
            parts = line.rstrip("\n").rsplit(" ", DIMS)
            if len(parts) != DIMS + 1 or not parts[0] or len(parts[0].split()) != 1:
                continue
            yield parts[0], " ".join(parts[1:])

def iter_binary_entries(path, chunk_size=1 << 22):
    """
    Yields (word, raw_bytes) for each entry of a word2vec binary file: a header line
    "<num_words> <dims>", then for each entry the word, a space and dims float32 values.
    """
    with gzip.open(path, "rb") as f:
        num_words, dims = map(int, f.readline().split())
        vec_bytes = 4 * dims
        buf, pos = f.read(chunk_size), 0
        for _ in range(num_words):
            space = buf.find(b" ", pos)
            while space < 0 or space + 1 + vec_bytes > len(buf):
                more = f.read(chunk_size)
                if not more:
                    raise ValueError(f"{path} ended early")
                buf, pos = buf[pos:] + more, 0
                space = buf.find(b" ", pos)
            word = buf[pos:space].lstrip(b"\n").decode("utf-8", errors="replace")
            yield word, buf[space + 1:space + 1 + vec_bytes]
            pos = space + 1 + vec_bytes

def fetch_vectors(name, words):
    """Vectors (numpy float32) of the given lowercase words, read from the full model file."""
    import numpy as np
    wanted, found = set(words), {}
    for word, values in iter_entries(name):
        word = word.lower()
        if word in wanted and word not in found:
            if isinstance(values, bytes):
                found[word] = np.frombuffer(values, dtype=np.float32)
            else:
                found[word] = np.array(values.split(), dtype=np.float32)
    return found

def iter_entries(name):
    spec = MODELS[name]
    path = EMB_DIR / spec["file"]
    if spec["format"] == "binary":
        return iter_binary_entries(path)
    return iter_text_entries(path, spec["header"])

def load_words(name):
    """The model's words in file order (original case), cached in .local/embeddings/vocab_<name>.txt."""
    cache = EMB_DIR / f"vocab_{name}.txt"
    if not cache.exists():
        print(f"Reading the vocabulary of {name} (first time only)...", file=sys.stderr)
        words = [word for word, _ in iter_entries(name)]
        cache.write_text("\n".join(words), encoding="utf-8")
    return cache.read_text(encoding="utf-8").split("\n")

def lowercase_lookup(words):
    """Lowercased word -> rank (1-based) of the first entry with that lowercased form."""
    lookup = {}
    for rank, word in enumerate(words, 1):
        lookup.setdefault(word.lower(), rank)
    return lookup

def imdb_splitter():
    """Function text -> list of words: the sparse baseline's cleanup and word splitting, no vocabulary."""
    from .baselines import get_tokenizer
    tokenizer = get_tokenizer("word", 32000, folder=str(ROOT / ".local" / "runs" / "tokenizers"))
    normalizer, pre_tokenizer = tokenizer.normalizer, tokenizer.pre_tokenizer

    def split(text):
        return [word for word, _ in pre_tokenizer.pre_tokenize_str(normalizer.normalize_str(text))]
    return split

class ImdbTokenizer:
    """
    Tokenizer for the pooling and recurrent experiments, usable wherever the tutorial expects one (src.training.train,
    predict_logprobs): the sparse baseline's cleanup and word splitting, then adapt_tokens for `model`, then the
    ids of `emb_model` (a PretrainedEmbeddings; unknown words get its unk id).

        emb = PretrainedEmbeddings(".local/embeddings/imdb_fasttext.txt.gz", 300)
        tokenizer = ImdbTokenizer(emb, "fasttext")
    """

    def __init__(self, emb_model, model):
        self.vocab = emb_model.vocab
        self.model = model
        self._split = imdb_splitter()

    def tokens(self, text):
        return adapt_tokens(self._split(text), self.model)

    def ids(self, text):
        return [self.vocab.index(t) for t in self.tokens(text)]

def token_kind(token):
    if re.search(r"[^\W\d_]", token):
        return "word"      # contains a letter
    if re.search(r"\d", token):
        return "number"
    return "punctuation"

def adapt_tokens(tokens, model):
    """Rewrite tokens split as in the sparse baseline into the convention of `model` (see MODEL_RULES)."""
    rules = MODEL_RULES[model]
    replace = rules.get("replace", {})
    before_nt = rules.get("before_nt", {})
    adapted = []
    for i, token in enumerate(tokens):
        if i + 1 < len(tokens) and tokens[i + 1] == "n't" and token in before_nt:
            adapted.append(before_nt[token])
        elif i + 1 < len(tokens) and tokens[i + 1] == "n't" and rules.get("add_n_before_nt"):
            adapted.append(token + "n")
        elif token in replace:
            adapted.extend(replace[token])
        elif rules.get("drop_punctuation") and token_kind(token) == "punctuation":
            continue
        elif rules.get("hash_digits") and sum(c.isdigit() for c in token) >= 2:
            adapted.append(re.sub(r"\d", "#", token))
        else:
            adapted.append(token)
    return adapted

def conventions(names):
    vocab = {name: load_words(name) for name in names}
    exact = {name: {w: r for r, w in reversed(list(enumerate(words, 1)))} for name, words in vocab.items()}
    lower = {name: lowercase_lookup(words) for name, words in vocab.items()}

    print("Vocabulary size and what kind of entries each model has")
    rows = {
        "entries": lambda ws: len(ws),
        "with an uppercase letter": lambda ws: sum(any(c.isupper() for c in w) for w in ws),
        "lowercase forms (what the loader keeps)": lambda ws: len({w.lower() for w in ws}),
        "with a digit": lambda ws: sum(any(c.isdigit() for c in w) for w in ws),
        "with #": lambda ws: sum("#" in w for w in ws),
        "with _ (phrases)": lambda ws: sum("_" in w for w in ws),
        "with a hyphen between letters": lambda ws: sum(bool(re.search(r"[^\W\d_]-[^\W\d_]", w)) for w in ws),
        "punctuation only": lambda ws: sum(token_kind(w) == "punctuation" for w in ws),
    }
    print(f"{'':42}" + "".join(f"{n:>12}" for n in names))
    for label, fn in rows.items():
        print(f"{label:42}" + "".join(f"{fn(vocab[n]):>12,}" for n in names))

    print("\nProbes: rank of the exact entry (1 = most frequent); (lc N) = only a different case, at rank N; - = absent")
    for group, probes in PROBES.items():
        print(f"\n[{group}]")
        for probe in probes:
            cells = []
            for n in names:
                if probe in exact[n]:
                    cells.append(f"{exact[n][probe]:,}")
                elif probe.lower() in lower[n]:
                    cells.append(f"(lc {lower[n][probe.lower()]:,})")
                else:
                    cells.append("-")
            print(f"  {probe:18}" + "".join(f"{c:>16}" for c in cells))

def coverage_stats(reviews, known, lexicon, min_count=5):
    """
    Coverage of tokenized reviews by a model's vocabulary `known` (lowercased words).
    Returns (dict of percentages, Counter of unknown tokens).
    """
    counts = Counter(token for review in reviews for token in review)
    total = sum(counts.values())
    kinds, unknown_kinds = Counter(), Counter()
    unknown = Counter()
    for token, c in counts.items():
        kinds[token_kind(token)] += c
        if token not in known:
            unknown[token] = c
            unknown_kinds[token_kind(token)] += c
    frequent = [t for t, c in counts.items() if c >= min_count]
    lexicon_counts = {w: c for w, c in counts.items() if w in lexicon}
    lexicon_known = [w for w in lexicon_counts if w in known]
    reviews_over_5 = sum(sum(t not in known for t in r) > 0.05 * len(r) for r in reviews if r)

    def share_known(kind):
        return 100 * (1 - unknown_kinds[kind] / kinds[kind]) if kinds[kind] else float("nan")

    stats = {
        "tokens looked up (millions)": total / 1e6,
        "token coverage": 100 * (1 - sum(unknown.values()) / total),
        "  word tokens": share_known("word"),
        "  number tokens": share_known("number"),
        "  punctuation tokens": share_known("punctuation"),
        "type coverage (all distinct tokens)": 100 * (1 - len(unknown) / len(counts)),
        f"type coverage (tokens seen >= {min_count} times)": 100 * sum(t in known for t in frequent) / len(frequent),
        "reviews with > 5% unknown tokens": 100 * reviews_over_5 / len(reviews),
        "opinion-lexicon types covered": 100 * len(lexicon_known) / len(lexicon_counts),
        "opinion-lexicon tokens covered": 100 * sum(lexicon_counts[w] for w in lexicon_known) / sum(lexicon_counts.values()),
    }
    return stats, unknown

def coverage(names, split_name="train", top_unknown=40):
    """Coverage of IMDb by each model, before and after adapt_tokens."""
    from datasets import load_dataset
    from nltk.corpus import opinion_lexicon
    split = imdb_splitter()
    texts = load_dataset("stanfordnlp/imdb", split=split_name)["text"]
    reviews = [split(text) for text in texts]
    lexicon = set(opinion_lexicon.positive()) | set(opinion_lexicon.negative())
    print(f"IMDb {split_name}: {len(reviews):,} reviews, split as in the sparse baseline\n")

    columns, unknown_after = {}, {}
    for n in names:
        known = lowercase_lookup(load_words(n))
        columns[f"{n} raw"], _ = coverage_stats(reviews, known, lexicon)
        columns[f"{n} fixed"], unknown_after[n] = coverage_stats([adapt_tokens(r, n) for r in reviews], known, lexicon)

    print(f"{'(%)':48}" + "".join(f"{c:>15}" for c in columns))
    for label in columns[next(iter(columns))]:
        print(f"{label:48}" + "".join(f"{col[label]:>15.2f}" for col in columns.values()))

    for n in names:
        words = Counter({t: c for t, c in unknown_after[n].items() if token_kind(t) == "word"})
        print(f"\nMost frequent unknown tokens for {n}, after the fixes (count):")
        print("  " + ", ".join(f"{t} ({c:,})" for t, c in unknown_after[n].most_common(top_unknown)))
        print(f"Most frequent unknown words (with a letter) for {n}, after the fixes:")
        print("  " + ", ".join(f"{t} ({c:,})" for t, c in words.most_common(top_unknown)))

def export_imdb_vectors(names, splits=("train", "test")):
    """
    For each model, write .local/embeddings/imdb_<model>.txt.gz: the vectors of every word that occurs in
    the IMDb `splits` (split as in the sparse baseline, then adapt_tokens), in the model's file order and in the
    text format src.embeddings.PretrainedEmbeddings reads:

        emb = PretrainedEmbeddings(".local/embeddings/imdb_glove.txt.gz", 300)

    Words are lowercased, and the first entry of each lowercased form wins, as in PretrainedEmbeddings.
    The vectors come from the pretrained model, not from IMDb, so including the test split's words
    gives the test reviews no more coverage than the full model would, and uses none of their labels.
    """
    import numpy as np
    from datasets import load_dataset
    split = imdb_splitter()
    reviews = [split(text) for name in splits for text in load_dataset("stanfordnlp/imdb", split=name)["text"]]
    for n in names:
        wanted = {token for review in reviews for token in adapt_tokens(review, n)}
        out = EMB_DIR / f"imdb_{n}.txt.gz"
        kept = set()
        with gzip.open(out, "wt", encoding="utf-8") as f:
            for word, values in iter_entries(n):
                word = word.lower()
                if word not in wanted or word in kept:
                    continue
                kept.add(word)
                if MODELS[n]["format"] == "binary":
                    values = " ".join(f"{v:.6g}" for v in np.frombuffer(values, dtype=np.float32))
                f.write(f"{word} {values}\n")
        print(f"{n}: {len(kept):,} of {len(wanted):,} IMDb word types written to {out}")

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", choices=["conventions", "coverage", "export"])
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    args = parser.parse_args(argv)
    if args.report == "conventions":
        conventions(args.models)
    elif args.report == "coverage":
        coverage(args.models)
    else:
        export_imdb_vectors(args.models)


SEED = 0

def load_models(names=tuple(MODELS)):
    return {n: PretrainedEmbeddings(str(EMB_DIR / f"imdb_{n}.txt.gz"), DIMS) for n in names}

def common_words(models, min_count=20):
    """Words (with a letter) seen >= min_count times in IMDb train (split as in part 1) and known to every model."""
    from datasets import load_dataset
    split = imdb_splitter()
    counts = Counter(token for text in load_dataset("stanfordnlp/imdb", split="train")["text"] for token in split(text))
    return sorted(w for w, c in counts.items()
                  if c >= min_count and token_kind(w) == "word" and all(w in m.vocab for m in models.values()))

def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)

def cos(u, v):
    return float(unit(u) @ unit(v))

REVIEW_WORDS = ["plot", "acting", "waste", "lame", "sick", "cheesy", "flick", "overrated", "underrated"]

def neighbours(models, words, k=5):
    """
    The k closest words (by cosine) to common review words, among the words all models know.
    Shows which meaning of a review word each model has learned.
    """
    print(f"Test 1: closest words to review words (among {len(words):,} common IMDb words)")
    for n, m in models.items():
        x = unit(np.stack([m.embed_word(w) for w in words]))
        print(f"  [{n}]")
        for w in REVIEW_WORDS:
            sim = x @ unit(m.embed_word(w))
            top = [words[i] for i in np.argsort(-sim) if words[i] != w][:k]
            print(f"    {w:11} {', '.join(top)}")

OPPOSITES = [("good", "bad"), ("great", "terrible"), ("best", "worst"), ("love", "hate"),
             ("beautiful", "ugly"), ("interesting", "boring"), ("brilliant", "awful"),
             ("excellent", "poor"), ("entertaining", "dull"), ("overrated", "underrated")]

SAME_MEANING = [("good", "great"), ("bad", "terrible"), ("best", "finest"), ("love", "adore"),
                ("beautiful", "gorgeous"), ("boring", "dull"), ("brilliant", "superb"),
                ("awful", "horrible"), ("funny", "hilarious"), ("excellent", "outstanding")]

NEGATED = [("good", "bad"), ("great", "terrible"), ("funny", "boring"), ("interesting", "boring"),
           ("brilliant", "awful"), ("excellent", "poor"), ("beautiful", "ugly"), ("entertaining", "dull")]

def blind_spots(models, words, samples=2000):
    """
    Opposites: mean cosine of opposite pairs vs same-meaning pairs vs random pairs of common words.
    Negation:  is the average of "not" and w closer to w or to its opposite?
               (what an embed-and-pool encoder sees for "not w")
    """
    rng = np.random.default_rng(SEED)
    pairs = [(i, j) for i, j in rng.choice(len(words), size=(samples, 2)) if i != j]
    print("\nTest 2a: opposites look alike (mean cosine; -1 opposite direction, 1 identical)")
    print(f"  {'':10}{'opposites':>11}{'same meaning':>14}{'random words':>14}   cos(overrated, underrated)")
    for n, m in models.items():
        opp = np.mean([cos(m.embed_word(a), m.embed_word(b)) for a, b in OPPOSITES])
        same = np.mean([cos(m.embed_word(a), m.embed_word(b)) for a, b in SAME_MEANING])
        rand = np.mean([cos(m.embed_word(words[i]), m.embed_word(words[j])) for i, j in pairs])
        print(f"  {n:10}{opp:>11.2f}{same:>14.2f}{rand:>14.2f}   "
              f"{cos(m.embed_word('overrated'), m.embed_word('underrated')):.2f}")
    print("  opposite pairs:", ", ".join(f"{a}/{b}" for a, b in OPPOSITES))

    print("\nTest 2b: averaging cannot express negation: cos(mean(not, w), w) vs cos(mean(not, w), opposite of w)")
    for n, m in models.items():
        closer_to_w, cells = 0, []
        for w, opposite in NEGATED:
            v = (m.embed_word("not") + m.embed_word(w)) / 2
            to_w, to_opposite = cos(v, m.embed_word(w)), cos(v, m.embed_word(opposite))
            closer_to_w += to_w > to_opposite
            cells.append(f"not {w}: {to_w:.2f} vs {to_opposite:.2f}")
        print(f"  {n:10}closer to w in {closer_to_w}/{len(NEGATED)} pairs   ({'; '.join(cells[:2])})")

def probe_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("test", nargs="?", choices=["neighbours", "blindspots", "all"], default="all")
    args = parser.parse_args(argv)
    models = load_models()
    words = common_words(models)
    if args.test in ("neighbours", "all"):
            neighbours(models, words)
    if args.test in ("blindspots", "all"):
            blind_spots(models, words)

if __name__ == "__main__":
    main()

