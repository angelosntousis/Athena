"""Build Task 4's test sets (CPU only). The paraphrase set is built separately by paraphrase.py (GPU).

    imdb                 500 held-out IMDb reviews from fold 0 (250 per class): no fold-0 model trained on them
    distractors          the same 500 reviews + appended sentences that carry sentiment about something other
                         than the film (the cinema, the snacks, the weather), in three conditions:
                             neutral-3   three neutral sentences (control: as much extra text, no sentiment)
                             opposite-1  one sentence with the opposite sentiment to the review's label
                             opposite-3  three such sentences
                         The review's opinion of the film is unchanged, so the gold label is unchanged.
    ood_amazon           2,000 Amazon product reviews (1,000 per class), test split, labels from star ratings
                         (1-2 negative, 4-5 positive; 3 dropped). Reviews that mention films, TV or DVDs are removed,
                         so that the shift is a change of domain and not more movie reviews.
    ood_rotten_tomatoes  all 1,066 Rotten Tomatoes test snippets: still movies, but one sentence by a critic

Usage (from the repository root):
    python -m part3.task4.build_sets
Output: part3/data/task4/*.jsonl and manifest.json
"""

import random
import re

from datasets import load_dataset
from huggingface_hub import HfApi

from .common import DATA, FOLD, clean, tutorial_folds, write_jsonl

STRESS_PER_CLASS = 250
AMAZON_PER_CLASS = 1000
SEED = 4

# Not about the film: the viewing circumstances. Opposite-sentiment sentences go to reviews of the other label.
NEGATIVE_ASIDES = [
    "The popcorn at the cinema was stale and far too expensive.",
    "Parking near the theater was an absolute nightmare.",
    "The person behind me kicked my seat the whole time, which was infuriating.",
    "My seat was broken and terribly uncomfortable.",
    "The air conditioning in the cinema was freezing and awful.",
    "Buying the tickets online was a frustrating, horrible experience.",
    "The bus ride home afterwards was miserable.",
    "The snacks were disgusting and overpriced.",
    "The weather that evening was dreadful.",
    "The cinema's bathrooms were filthy.",
    "The couple next to me talked loudly and ruined my evening.",
    "The staff at the ticket desk were rude and unhelpful.",
]
POSITIVE_ASIDES = [
    "The popcorn at the cinema was fresh and delicious.",
    "Parking near the theater was easy and free, which was lovely.",
    "The seats were wonderfully comfortable.",
    "The cinema staff were friendly and helpful.",
    "Buying the tickets online was quick and pleasant.",
    "The weather that evening was beautiful.",
    "I went with my best friend and we had a great time catching up.",
    "The snacks were excellent and reasonably priced.",
    "The cinema was spotless and beautifully decorated.",
    "The bus ride home was relaxing and pleasant.",
    "The people around me were polite and quiet, which was great.",
    "The ticket prices were a fantastic bargain.",
]
NEUTRAL_ASIDES = [
    "I watched it on a Tuesday evening.",
    "The screening started at eight o'clock.",
    "I went to the cinema by bus.",
    "I bought the tickets online a week before.",
    "The theater was about half full.",
    "I watched it with two friends.",
    "It was raining when I left the house.",
    "I had a small popcorn and a bottle of water.",
    "The cinema is about ten minutes from my home.",
    "I saw it in the second week after its release.",
    "We sat in the middle of the fifth row.",
    "The screening lasted a little over two hours.",
]
CONDITIONS = {"neutral-3": ("neutral", 3), "opposite-1": ("opposite", 1), "opposite-3": ("opposite", 3)}

SCREEN_WORDS = re.compile(
    r"\b(movies?|films?|dvds?|blu-?rays?|vhs|actors?|actress(?:es)?|directors?|episodes?|cinema|"
    r"tv|television|series|season|documentar(?:y|ies)|hollywood|screenplay)\b",
    re.IGNORECASE,
)


def revision(repo):
    return HfApi().dataset_info(repo).sha


def stratified_sample(ids, labels, per_class, seed):
    rng = random.Random(seed)
    chosen = []
    for c in (1, 0):
        chosen += rng.sample(sorted(i for i in ids if labels[i] == c), per_class)
    rng.shuffle(chosen)
    return chosen


def imdb_sets(manifest):
    repo = "stanfordnlp/imdb"
    ds = load_dataset(repo, split="train")  # the official test split is never used
    texts, labels = ds["text"], ds["label"]
    outer = tutorial_folds()[FOLD]
    ids = stratified_sample(outer, labels, STRESS_PER_CLASS, SEED)
    base = [{"id": f"imdb-{i}", "source_id": i, "text": clean(texts[i]), "label": labels[i],
             "set": "imdb", "condition": "original"} for i in ids]
    write_jsonl(DATA / "imdb.jsonl", base)

    rows = []
    for r in base:
        rng = random.Random(f"{SEED}-{r['source_id']}")  # the same asides for a review in every run
        for condition, (kind, k) in CONDITIONS.items():
            pool = NEUTRAL_ASIDES if kind == "neutral" else (NEGATIVE_ASIDES if r["label"] == 1 else POSITIVE_ASIDES)
            asides = " ".join(rng.sample(pool, k))
            rows.append({**r, "id": f"{r['id']}|{condition}", "text": f"{r['text']}\n\n{asides}",
                         "set": "distractors", "condition": condition, "asides": asides})
    write_jsonl(DATA / "distractors.jsonl", rows)
    manifest["imdb"] = {"repo": repo, "split": "train", "fold": FOLD, "per_class": STRESS_PER_CLASS, "seed": SEED}


def amazon_set(manifest):
    repo = "fancyzhx/amazon_polarity"
    rev = revision(repo)
    ds = load_dataset(repo, split="test", revision=rev)
    keep = [i for i, (title, content) in enumerate(zip(ds["title"], ds["content"]))
            if not SCREEN_WORDS.search(f"{title} {content}")]
    labels = ds["label"]
    ids = stratified_sample(keep, labels, AMAZON_PER_CLASS, SEED)
    rows = [{"id": f"amazon-{i}", "source_id": i, "text": ds[i]["content"].strip(), "label": labels[i],
             "set": "ood_amazon", "condition": "original"} for i in ids]
    write_jsonl(DATA / "ood_amazon.jsonl", rows)
    manifest["ood_amazon"] = {"repo": repo, "revision": rev, "split": "test", "test_size": len(ds),
                              "kept_after_screen_filter": len(keep), "per_class": AMAZON_PER_CLASS, "seed": SEED,
                              "text_field": "content (the title is not shown)"}


def rotten_tomatoes_set(manifest):
    repo = "cornell-movie-review-data/rotten_tomatoes"
    rev = revision(repo)
    ds = load_dataset(repo, split="test", revision=rev)
    rows = [{"id": f"rt-{i}", "source_id": i, "text": t.strip(), "label": y,
             "set": "ood_rotten_tomatoes", "condition": "original"}
            for i, (t, y) in enumerate(zip(ds["text"], ds["label"]))]
    write_jsonl(DATA / "ood_rotten_tomatoes.jsonl", rows)
    manifest["ood_rotten_tomatoes"] = {"repo": repo, "revision": rev, "split": "test", "size": len(rows)}


BUILDERS = {"imdb": imdb_sets, "ood_amazon": amazon_set, "ood_rotten_tomatoes": rotten_tomatoes_set}


def main():
    import argparse
    import json

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", choices=list(BUILDERS), default=list(BUILDERS),
                   help="imdb builds both imdb.jsonl and distractors.jsonl")
    args = p.parse_args()
    path = DATA / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    for name in args.only:
        BUILDERS[name](manifest)
    path.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
