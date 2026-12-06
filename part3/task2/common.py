"""Data/prompt contracts shared by training, baselines, and tests."""

import hashlib
import json
import random
from pathlib import Path

MODELS = {"0.8b": "Qwen/Qwen3.5-0.8B", "2b": "Qwen/Qwen3.5-2B"}
PROMPT_NAME = "mcq_role-none_quotes-triple"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def fold_ids(n, seed=0, k=5):
    """Exactly Task 1's random.Random(seed).shuffle + np.array_split order."""
    ids = list(range(n))
    random.Random(seed).shuffle(ids)
    q, remainder = divmod(n, k)
    result, start = [], 0
    for i in range(k):
        stop = start + q + (i < remainder)
        result.append(ids[start:stop])
        start = stop
    return result


def stratified_prefix(ids, labels, size, seed):
    """Deterministic approximately proportionate subset; never sample with replacement."""
    if not size or size >= len(ids):
        return list(ids)
    rng = random.Random(seed)
    groups = {c: [i for i in ids if labels[i] == c] for c in sorted(set(labels))}
    result = []
    remaining = size
    for j, (c, group) in enumerate(groups.items()):
        rng.shuffle(group)
        count = (
            remaining if j == len(groups) - 1 else round(size * len(group) / len(ids))
        )
        result.extend(group[:count])
        remaining -= count
    rng.shuffle(result)
    return result


def split_ids(labels, fold, split_seed=0, inner_size=2000):
    folds = fold_ids(len(labels), split_seed)
    if not 0 <= fold < len(folds):
        raise ValueError("fold must be 0..4")
    outer = folds[fold]
    available = [i for f, ids in enumerate(folds) if f != fold for i in ids]
    if inner_size >= len(available):
        raise ValueError("Inner validation must leave training examples")
    inner = stratified_prefix(available, labels, inner_size, split_seed + 100 + fold)
    inner_set = set(inner)
    training = [i for i in available if i not in inner_set]
    assert not (set(training) & inner_set or set(outer) & (set(training) | inner_set))
    return {"training": training, "validation": inner, "outer": outer}


def messages(review):
    review = review.replace("<br />", "\n").replace("<br/>", "\n").strip()
    return [
        {
            "role": "user",
            "content": (
                "What is the sentiment of this movie review? Pick a correct option.\n\n"
                'Review: """' + review + '"""\n\n'
                "Options:\nA. Positive\nB. Negative\n\nAnswer:"
            ),
        }
    ]


def prompt_tokens(tokenizer, review, max_length):
    """Truncate only the review, keeping instruction/options and two target slots."""

    def render(text):
        value = tokenizer.apply_chat_template(
            messages(text),
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        # Transformers 5 can return BatchEncoding even for a single conversation.
        if hasattr(value, "keys"):
            value = value["input_ids"]
        if hasattr(value, "tolist"):
            value = value.tolist()
        if value and isinstance(value[0], list):
            if len(value) != 1:
                raise ValueError("Expected one conversation")
            value = value[0]
        return list(value)

    original = render(review)
    if len(original) <= max_length - 2:
        return original, False
    tokens = tokenizer.encode(review, add_special_tokens=False)
    budget = max_length - 2 - len(render("")) - 8
    if budget < 1:
        raise ValueError("max_length leaves no room for review tokens")
    # Head truncation is fixed for all four experimental arms.
    while budget > 0:
        candidate = render(tokenizer.decode(tokens[:budget], skip_special_tokens=False))
        if len(candidate) <= max_length - 2:
            return candidate, True
        budget -= max(1, len(candidate) - (max_length - 2))
    raise ValueError("Could not fit prompt")


def answer_ids(tokenizer):
    a = tokenizer.encode("A", add_special_tokens=False)
    b = tokenizer.encode("B", add_special_tokens=False)
    if len(a) != 1 or len(b) != 1 or a == b:
        raise ValueError("This evaluator requires distinct single-token A/B answers")
    eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if eos is None or eos == tokenizer.unk_token_id:
        raise ValueError("Expected Qwen's <|im_end|> end-of-answer token")
    return {0: b[0], 1: a[0]}, eos


def collate(records, tokenizer, training=False, device="cpu"):
    import torch

    mapping, eos = answer_ids(tokenizer)
    sequences = [
        r["prompt_ids"] + ([mapping[r["label"]], eos] if training else [])
        for r in records
    ]
    width = max(map(len, sequences))
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    inputs = torch.full((len(sequences), width), pad, dtype=torch.long, device=device)
    mask = torch.zeros_like(inputs)
    labels = torch.full_like(inputs, -100)
    for i, sequence in enumerate(sequences):
        inputs[i, -len(sequence) :] = torch.tensor(sequence, device=device)
        mask[i, -len(sequence) :] = 1
        if training:
            labels[i, -2:] = inputs[i, -2:]
    # Explicit positions make left padding independent of other examples' lengths.
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    return {
        "input_ids": inputs,
        "attention_mask": mask,
        "position_ids": positions,
    }, labels


def answer_loss(logits, labels):
    """Only A/B and EOS are supervised. logits are the LAST THREE positions."""
    import torch.nn.functional as F

    return F.cross_entropy(
        logits[:, -3:-1, :].float().reshape(-1, logits.shape[-1]),
        labels[:, -2:].reshape(-1),
    )


def metrics(rows):
    from sklearn.metrics import accuracy_score, f1_score

    truth = [r["label"] for r in rows]
    pred = [r["prediction"] for r in rows]
    return {
        "n": len(rows),
        "accuracy": accuracy_score(truth, pred),
        "macro_f1": f1_score(
            truth, pred, labels=[0, 1], average="macro", zero_division=0
        ),
        "raw_first_token_invalid_rate": sum(r["raw_prediction"] == -1 for r in rows)
        / len(rows),
    }
