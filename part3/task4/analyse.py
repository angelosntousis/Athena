"""Task 4: tables and figures from the predictions of every system on every test set (CPU).

Uncertainty. Each system here is one model (its fold-0 version), so there are no folds to compare over, as in
Task 3. What varies is which test items we happened to draw, so we use a paired bootstrap over items: resample the
items (for the stress tests: the 500 source reviews, keeping each review together with all its variants) 10,000
times, recompute every accuracy, and read 95% intervals and probabilities off the resamples. Paired, because all
systems and conditions are scored on the same items. Differences within +-0.5 points count as a practical tie
(the ROPE of Task 3).

Usage (from the repository root):
    python -m part3.task4.analyse
Outputs in part3/results/task4/: tables (csv), figures/, paraphrase_check.csv (pairs to check by hand)
"""

import re

import matplotlib
import numpy as np
import pandas as pd

from .common import DATA, FOLD, PREDICTIONS, RESULTS, ROOT, SYSTEMS, read_jsonl

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

B = 10_000
ROPE = 0.005
FIGURES = RESULTS / "figures"

# Task 3's palette: family colour + marker; the two sizes differ by line style
STYLE = {
    "part1-lr": ("#257de0", "s", "-"),
    "zs-0.8b": ("#f47230", "o", "--"),
    "zs-2b": ("#f47230", "o", "-"),
    "lora-0.8b": ("#00b894", "D", "--"),
    "lora-2b": ("#00b894", "D", "-"),
}
LABEL = {"part1-lr": "Part 1 LR", "zs-0.8b": "0.8B zero-shot", "zs-2b": "2B zero-shot",
         "lora-0.8b": "0.8B LoRA", "lora-2b": "2B LoRA"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
CONDITION_TITLE = {"neutral-3": "+3 neutral sentences (control)", "opposite-1": "+1 opposite-sentiment sentence",
                   "opposite-3": "+3 opposite-sentiment sentences"}


# ---------------------------------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------------------------------

def load(set_name):
    """{system: DataFrame indexed by id} for every system that has predictions for this set."""
    out = {}
    for system in SYSTEMS:
        path = PREDICTIONS / system / f"{set_name}.jsonl"
        if path.exists():
            out[system] = pd.DataFrame(read_jsonl(path)).set_index("id")
    return out


def in_domain_fold0():
    """Each system's accuracy on all 5,000 fold-0 reviews, from Parts 1-3's saved results."""
    p3 = ROOT / "part3" / "results"
    npz = np.load(ROOT / "results" / "final_predictions" / "lr_tf-idf-bigrams-nb_seed-0.npz")
    sel = npz["fold"] == FOLD
    acc = {"part1-lr": float((npz["prediction"][sel] == npz["label"][sel]).mean())}
    for size in ("0.8b", "2b"):
        zs = pd.read_csv(p3 / f"zero-shot_qwen3.5-{size}_folds.csv")
        acc[f"zs-{size}"] = float(zs.query("config == 'mcq_role-none_quotes-triple' and fold == @FOLD")["accuracy"].iloc[0])
        t2 = pd.read_csv(p3 / "task2" / "retry-a100-v4" / "main" / "report" / "folds.csv")
        acc[f"lora-{size}"] = float(t2.query("model == @size and fold == @FOLD")["adapted_accuracy"].iloc[0])
    return acc


# ---------------------------------------------------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------------------------------------------------

def resamples(n, seed=0):
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def summary(draws, point):
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"est": 100 * point, "lo": 100 * lo, "hi": 100 * hi,
            "p_up": float((draws > ROPE).mean()), "p_tie": float((np.abs(draws) <= ROPE).mean()),
            "p_down": float((draws < -ROPE).mean())}


# ---------------------------------------------------------------------------------------------------------------------
# 1. Domain shift
# ---------------------------------------------------------------------------------------------------------------------

def domain_shift(ref):
    rows, compare = [], []
    for set_name in ("ood_amazon", "ood_rotten_tomatoes"):
        preds = load(set_name)
        if not preds:
            continue
        ids = sorted(set.intersection(*(set(df.index) for df in preds.values())))
        correct = {s: (df.loc[ids, "prediction"] == df.loc[ids, "label"]).to_numpy(float) for s, df in preds.items()}
        idx = resamples(len(ids), seed=1)
        boot = {s: c[idx].mean(1) for s, c in correct.items()}
        for s, c in correct.items():
            # the drop also carries the in-domain estimate's own noise (5,000 reviews, binomial)
            ref_draws = np.random.default_rng(2).normal(ref[s], np.sqrt(ref[s] * (1 - ref[s]) / 5000), B)
            acc, drop = summary(boot[s], c.mean()), summary(boot[s] - ref_draws, c.mean() - ref[s])
            rows.append({"set": set_name, "system": s, "n": len(ids), "in_domain_fold0": 100 * ref[s],
                         "accuracy": acc["est"], "acc_lo": acc["lo"], "acc_hi": acc["hi"],
                         "drop": drop["est"], "drop_lo": drop["lo"], "drop_hi": drop["hi"],
                         "invalid_rate": float((preds[s].loc[ids, "prediction"] == -1).mean())})
        for s in correct:
            if s != "part1-lr" and "part1-lr" in correct:
                d = summary(boot[s] - boot["part1-lr"], correct[s].mean() - correct["part1-lr"].mean())
                compare.append({"set": set_name, "question": f"{LABEL[s]} beats Part 1 LR?", **d})
    return pd.DataFrame(rows), pd.DataFrame(compare)


# ---------------------------------------------------------------------------------------------------------------------
# 2-3. In-domain stress tests: paraphrases and distractors, paired with the unchanged reviews
# ---------------------------------------------------------------------------------------------------------------------

def stress(set_name):
    base, varied = load("imdb"), load(set_name)
    rows = []
    for s in varied:
        if s not in base:
            continue
        b = base[s].copy()
        b["source"] = b.index
        v = varied[s].copy()
        v["source"] = [i.split("|")[0] for i in v.index]
        sources = sorted(set(b["source"]) & set(v["source"]))
        idx = resamples(len(sources), seed=3)
        ok_base = (b.set_index("source").loc[sources, "prediction"]
                   == b.set_index("source").loc[sources, "label"]).to_numpy(float)
        for condition, g in v.groupby("condition"):
            g = g.set_index("source").loc[sources]
            ok = (g["prediction"] == g["label"]).to_numpy(float)
            pb = b.set_index("source").loc[sources, "prediction"].to_numpy()
            same = (g["prediction"].to_numpy() == pb).astype(float)
            change = summary(ok[idx].mean(1) - ok_base[idx].mean(1), ok.mean() - ok_base.mean())
            flips = summary(1 - same[idx].mean(1), 1 - same.mean())
            rows.append({"set": set_name, "condition": condition, "system": s, "n": len(sources),
                         "acc_original": 100 * ok_base.mean(), "acc_varied": 100 * ok.mean(),
                         "change": change["est"], "change_lo": change["lo"], "change_hi": change["hi"],
                         "p_worse": change["p_down"], "p_tie": change["p_tie"],
                         "flip_rate": flips["est"], "flip_lo": flips["lo"], "flip_hi": flips["hi"],
                         "right_to_wrong": 100 * float(((ok_base == 1) & (ok == 0)).mean()),
                         "wrong_to_right": 100 * float(((ok_base == 0) & (ok == 1)).mean())})
    return pd.DataFrame(rows)


WORD = re.compile(r"[a-z0-9']+")


def paraphrase_quality():
    """How different are the paraphrases? Surface change (so the test is not trivial) and length (so content
    was not dropped). Whether the sentiment survived needs reading: paraphrase_check.csv."""
    path = DATA / "paraphrase.jsonl"
    if not path.exists():
        return None
    rows = []
    for r in read_jsonl(path):
        a, b = WORD.findall(r["original_text"].lower()), WORD.findall(r["text"].lower())
        bigrams = lambda w: set(zip(w, w[1:]))  # noqa: E731
        rows.append({"id": r["id"], "label": r["label"], "words_original": len(a), "words_paraphrase": len(b),
                     "length_ratio": len(b) / max(len(a), 1),
                     "new_words": 1 - len(set(b) & set(a)) / max(len(set(b)), 1),
                     "new_bigrams": 1 - len(bigrams(b) & bigrams(a)) / max(len(bigrams(b)), 1)})
    q = pd.DataFrame(rows)
    sample = pd.DataFrame(read_jsonl(path)).sample(40, random_state=0)
    sheet = sample[["id", "label", "original_text", "text"]].rename(columns={"text": "paraphrase"})
    sheet["same_sentiment (y/n)"], sheet["meaning_kept (y/partly/n)"], sheet["notes"] = "", "", ""
    sheet.to_csv(RESULTS / "paraphrase_check.csv", index=False)
    return q


# ---------------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------------

def style(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelcolor=INK)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_domain_shift(shift, path):
    order = ["in-domain\n(IMDb, fold 0)", "Amazon\nproducts", "Rotten Tomatoes\none-sentence critics"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for s, g in shift.groupby("system", sort=False):
        g = g.set_index("set")
        ys = [g["in_domain_fold0"].iloc[0], g["accuracy"].get("ood_amazon", np.nan),
              g["accuracy"].get("ood_rotten_tomatoes", np.nan)]
        color, marker, line = STYLE[s]
        ax.plot(range(3), ys, color=color, marker=marker, linestyle=line, linewidth=2, markersize=8,
                markeredgecolor="white")
        for x, name in ((1, "ood_amazon"), (2, "ood_rotten_tomatoes")):
            if name in g.index:
                ax.plot([x, x], [g.loc[name, "acc_lo"], g.loc[name, "acc_hi"]], color=color, linewidth=1, alpha=0.6)
        ax.annotate(LABEL[s], (2, ys[2]), xytext=(10, 0), textcoords="offset points", va="center", fontsize=9,
                    color=INK)
    ax.set_xticks(range(3), order)
    ax.set_xlim(-0.2, 2.6)
    ax.set_ylabel("Accuracy (%), 95% bootstrap interval", color=INK)
    style(ax)
    fig.suptitle("Domain shift: how much accuracy each system keeps off IMDb", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_stress(df, title, path):
    conditions = list(dict.fromkeys(df["condition"]))
    systems = [s for s in SYSTEMS if s in set(df["system"])]
    fig, axes = plt.subplots(1, len(conditions), figsize=(3.6 * len(conditions) + 1.5, 3.8), sharey=True, sharex=True,
                             squeeze=False)
    for ax, condition in zip(axes[0], conditions):
        g = df[df["condition"] == condition].set_index("system")
        ax.axvspan(-100 * ROPE, 100 * ROPE, color=GRID, zorder=0)
        ax.axvline(0, color=INK_2, linewidth=0.8)
        for y, s in enumerate(systems[::-1]):
            color, marker, _ = STYLE[s]
            r = g.loc[s]
            ax.plot([r["change_lo"], r["change_hi"]], [y, y], color=color, linewidth=2)
            ax.plot(r["change"], y, marker=marker, color=color, markersize=8, markeredgecolor="white")
        ax.set_title(CONDITION_TITLE.get(condition, condition), fontsize=10, color=INK)
        ax.set_yticks(range(len(systems)), [LABEL[s] for s in systems[::-1]])
        style(ax, grid="x")
    axes[0][len(conditions) // 2].set_xlabel("Change in accuracy vs the unchanged reviews (points), 95% interval",
                                             color=INK)
    fig.suptitle(title, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------

def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200, "display.max_columns", 30)

    shift, shift_vs_p1 = domain_shift(in_domain_fold0())
    if len(shift):
        shift.to_csv(RESULTS / "domain_shift.csv", index=False)
        shift_vs_p1.to_csv(RESULTS / "domain_shift_vs_part1.csv", index=False)
        plot_domain_shift(shift, FIGURES / "domain_shift.png")
        print(shift.round(2).to_string(index=False), "\n", shift_vs_p1.round(3).to_string(index=False), "\n")

    for set_name, title in (("paraphrase", "Paraphrases: does the prediction survive a rewording?"),
                            ("distractors", "Distractors: off-topic sentiment appended to the review")):
        df = stress(set_name)
        if len(df):
            df.to_csv(RESULTS / f"{set_name}.csv", index=False)
            plot_stress(df, title, FIGURES / f"{set_name}.png")
            print(df.drop(columns=["set"]).round(2).to_string(index=False), "\n")

    q = paraphrase_quality()
    if q is not None:
        q.to_csv(RESULTS / "paraphrase_quality.csv", index=False)
        print(q.describe().round(3).to_string())


if __name__ == "__main__":
    main()
