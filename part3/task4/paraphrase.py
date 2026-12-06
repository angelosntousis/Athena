"""Paraphrase the 500 held-out IMDb reviews with DIPPER (GPU). Builds part3/data/task4/paraphrase.jsonl.

DIPPER (Krishna et al., 2023) is a T5-XXL model trained to paraphrase paragraphs: it rewrites three sentences at a
time while seeing the previous output as context, so whole reviews can be paraphrased. It is the tutorial's
paraphraser (part3/utils/paraphrase.py); we reuse its paraphrase() unchanged, with the tutorial's settings
(lexical diversity 40, order diversity 20, nucleus sampling top_p = 0.75), but load the model in bfloat16:
T5 models are known to overflow in float16.

The output is written after every review, so a job that runs out of time can be resubmitted and continues.

Usage (from the repository root, on a GPU node):
    python -m part3.task4.paraphrase --model kalpeshk2011/dipper-paraphraser-xxl
"""

import argparse
import time

import torch

from ..utils.paraphrase import DipperParaphraser
from .common import DATA, read_jsonl, write_jsonl


class Dipper(DipperParaphraser):
    def __init__(self, model, tokenizer):  # noqa: D401 - same object, bfloat16 instead of float16
        from transformers import T5ForConditionalGeneration, T5Tokenizer

        start = time.time()
        self.tokenizer = T5Tokenizer.from_pretrained(tokenizer)
        self.model = T5ForConditionalGeneration.from_pretrained(model, dtype=torch.bfloat16).cuda().eval()
        print(f"DIPPER loaded in {time.time() - start:.0f} s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="kalpeshk2011/dipper-paraphraser-xxl")
    p.add_argument("--tokenizer", default="google/t5-v1_1-xxl")
    p.add_argument("--lex_diversity", type=int, default=40)
    p.add_argument("--order_diversity", type=int, default=20)
    p.add_argument("--top_p", type=float, default=0.75)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None, help="paraphrase only the first N reviews (a quick check)")
    args = p.parse_args()

    out = DATA / "paraphrase.jsonl"
    done = {r["source_id"]: r for r in read_jsonl(out)} if out.exists() else {}
    todo = [r for r in read_jsonl(DATA / "imdb.jsonl") if r["source_id"] not in done][: args.limit]
    print(f"{len(done)} reviews already paraphrased, {len(todo)} to go", flush=True)

    dipper = Dipper(args.model, args.tokenizer)
    condition = f"dipper-lex{args.lex_diversity}-order{args.order_diversity}"
    for n, r in enumerate(todo, 1):
        torch.manual_seed(args.seed + r["source_id"])  # reproducible sampling per review
        start = time.time()
        text = dipper.paraphrase(r["text"], lex_diversity=args.lex_diversity, order_diversity=args.order_diversity,
                                 do_sample=True, top_p=args.top_p, top_k=None, max_length=args.max_length).strip()
        done[r["source_id"]] = {**r, "id": f"{r['id']}|paraphrase", "text": text, "original_text": r["text"],
                                "set": "paraphrase", "condition": condition}
        write_jsonl(out, list(done.values()))
        print(f"{n}/{len(todo)} review {r['source_id']}: {time.time() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
