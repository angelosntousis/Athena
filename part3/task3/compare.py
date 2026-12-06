"""Task 3: compare the LLM approaches with each other and with Parts 1 and 2.

Everything here is read from results the team already produced; nothing is retrained.

    Part 1   per-review out-of-fold predictions   results/final_predictions/*.npz          split seeds 0 and 3
    Part 2   per-review out-of-fold predictions   part2/predictions/all_configurations_oof  split seed 3
    Part 3   per-fold scores                      part3/results/*.csv, task2 folds.csv       split seed 0

Part 3 and Part 1 seed 0 use the same five folds (checked here against the course's split for Parts 1-2; Task 2's
audit checks Part 3's), so they are compared fold by fold. Part 2 used split seed 3;
Part 1 was also run on seed 3, so Part 1 serves as the common reference ("bridge") between the two splits.

Uncertainty: the Bayesian correlated t-test (Benavoli et al., 2017), the same test as Parts 1-2 and Task 1.
Its posterior for the mean accuracy difference is a Student t with the Nadeau-Bengio variance correction for
overlapping training sets (rho = 1/k). We report the probability that each system is better by more than the
ROPE (region of practical equivalence, +-0.5 points, as in Task 1) and the probability of a practical tie.

Usage (from the repository root):
    python part3/task3/compare.py

Outputs in part3/results/task3/: systems.csv, comparisons.csv, resources.csv and the figures/ folder.
"""

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
P3 = ROOT / "part3" / "results"
OUT = P3 / "task3"
FIGURES = OUT / "figures"

FOLDS = 5
ROPE = 0.005  # +-0.5 accuracy points, as in Task 1
DRAWS = 200_000  # Monte Carlo draws for the bridged (Part 2 vs Part 3) comparisons

# Three families -> the first three categorical slots of the reference palette (validated all-pairs, light mode).
# Marker shape repeats the family, so identity never depends on colour alone.
FAMILY = {
    "Parts 1-2 (trained from scratch)": ("#257de0", "s"),
    "Part 3 prompting": ("#f47230", "o"),
    "Part 3 LoRA": ("#00b894", "D"),
}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


# ---------------------------------------------------------------------------------------------------------------------
# Systems: one accuracy per outer fold
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class System:
    key: str
    label: str
    family: str
    split_seed: int
    scorer: str
    folds: np.ndarray = field(repr=False)

    @property
    def mean(self):
        return float(self.folds.mean())

    @property
    def sd(self):
        return float(self.folds.std(ddof=1))


def tutorial_folds(seed, n=25_000):
    """The course's split (part1/experiment.py, part3/utils/prompt_grid.py): review ids of each fold."""
    random.seed(seed)
    ids = list(range(n))
    random.shuffle(ids)
    return [set(part.tolist()) for part in np.array_split(np.array(ids), FOLDS)]


def check_folds(fold, row_id, seed, source):
    expected = tutorial_folds(seed)
    for f in range(FOLDS):
        assert set(row_id[fold == f].tolist()) == expected[f], f"{source}: fold {f} differs from split seed {seed}"


def part1(file, seed):
    d = np.load(ROOT / "results" / "final_predictions" / f"{file}_seed-{seed}.npz")
    check_folds(d["fold"], d["row_id"], seed, file)
    correct = d["prediction"] == d["label"]
    return np.array([correct[d["fold"] == f].mean() for f in range(FOLDS)])


def part2(run_id):
    cols = ["row_id", "fold", "true_label", f"{run_id}_prediction"]
    d = pd.read_csv(ROOT / "part2" / "predictions" / "all_configurations_oof.csv.gz", usecols=cols)
    check_folds(d["fold"].to_numpy(), d["row_id"].to_numpy(), 3, run_id)
    correct = d[f"{run_id}_prediction"] == d["true_label"]
    return np.array([correct[d["fold"] == f].mean() for f in range(FOLDS)])


def prompt_grid(kind, model, config, column="accuracy"):
    d = pd.read_csv(P3 / f"{kind}_{model}_folds.csv")
    d = d[d["config"] == config].sort_values("fold")
    assert list(d["fold"]) == list(range(FOLDS)) and (d["n"] == 5000).all(), (kind, model, config)
    return d[column].to_numpy()


def task2(model, column):
    d = pd.read_csv(P3 / "task2" / "retry-a100-v4" / "main" / "report" / "folds.csv")
    d = d[d["model"] == model].sort_values("fold")
    assert list(d["fold"]) == list(range(FOLDS)) and (d["outer_n"] == 5000).all(), model
    return d[column].to_numpy()


BEST_PROMPT = "mcq_role-none_quotes-triple"  # Task 1's selected prompt, inherited by Task 2
BEST_FEW_SHOT = "direct_k-2_order-random_sel-hard"  # Task 1's best few-shot configuration
OLD, PROMPT, LORA = FAMILY

SYSTEMS = [
    System("p1_bow", "LR, bag of words (P1)", OLD, 0, "classifier", part1("lr_bow", 0)),
    System("p1_nb", "LR, tf-idf bigrams + NB (P1)", OLD, 0, "classifier", part1("lr_tf-idf-bigrams-nb", 0)),
    System("zs08", "0.8B zero-shot", PROMPT, 0, "generated answer",
           prompt_grid("zero-shot", "qwen3.5-0.8b", BEST_PROMPT)),
    System("fs08", "0.8B few-shot (2 per class)", PROMPT, 0, "generated answer",
           prompt_grid("few-shot", "qwen3.5-0.8b", BEST_FEW_SHOT)),
    System("zs2", "2B zero-shot", PROMPT, 0, "generated answer (explains first)",
           prompt_grid("zero-shot", "qwen3.5-2b", BEST_PROMPT)),
    System("zs08_ab", "0.8B zero-shot, A/B scoring", PROMPT, 0, "A/B first-token probability",
           task2("0.8b", "baseline_accuracy")),
    System("zs2_ab", "2B zero-shot, A/B scoring", PROMPT, 0, "A/B first-token probability",
           task2("2b", "baseline_accuracy")),
    System("lora08", "0.8B LoRA", LORA, 0, "A/B first-token probability", task2("0.8b", "adapted_accuracy")),
    System("lora2", "2B LoRA", LORA, 0, "A/B first-token probability", task2("2b", "adapted_accuracy")),
    # split seed 3: Part 2, with Part 1 on the same folds as the bridge
    System("p1_nb_s3", "LR, tf-idf bigrams + NB (P1, seed 3)", OLD, 3, "classifier",
           part1("lr_tf-idf-bigrams-nb", 3)),
    System("p1_mlp_s3", "MLP, tf-idf bigrams + NB (P1, seed 3)", OLD, 3, "classifier",
           part1("mlp-1x128_tf-idf-bigrams-nb", 3)),
    System("p2_pool", "Embed-and-pool, tuned fastText (P2, seed 3)", OLD, 3, "classifier", part2("zr17jbgj")),
    System("p2_lstm", "LSTM, frozen fastText (P2, seed 3)", OLD, 3, "classifier", part2("ego2tslr")),
]
BY_KEY = {s.key: s for s in SYSTEMS}


# ---------------------------------------------------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------------------------------------------------

def correlated_t(a, b):
    """Posterior of mean(b - a) over folds: Student t (df = k-1) with the Nadeau-Bengio correction.

    Identical to baycomp.CorrelatedTTest(a, b, runs=1): var(diff) * (1/k + 1/(k-1)), i.e. rho = 1/k.
    """
    diff = b - a
    k = len(diff)
    scale = np.sqrt(diff.var(ddof=1) * (1 / k + 1 / (k - 1)))
    return stats.t(df=k - 1, loc=diff.mean(), scale=scale)


def summarise(draws_or_dist, a, b, question, group, note=""):
    if isinstance(draws_or_dist, np.ndarray):  # Monte Carlo draws (bridged comparisons)
        x = draws_or_dist
        mean, lo, hi = x.mean(), *np.quantile(x, [0.025, 0.975])
        p_b, p_a = (x > ROPE).mean(), (x < -ROPE).mean()
    else:
        t = draws_or_dist
        mean, (lo, hi) = t.mean(), t.interval(0.95)
        p_b, p_a = t.sf(ROPE), t.cdf(-ROPE)
    return {
        "group": group, "question": question, "a": a, "b": b,
        "label_a": BY_KEY[a].label, "label_b": BY_KEY[b].label,
        "diff_pp": 100 * mean, "ci95_low_pp": 100 * lo, "ci95_high_pp": 100 * hi,
        "p_b_better": p_b, "p_rope": 1 - p_a - p_b, "p_a_better": p_a, "note": note,
    }


# (a, b, question, note): the posterior is for b - a
PAIRED = {
    "Between LLM approaches": [
        ("zs08", "fs08", "Few-shot beats zero-shot (0.8B)?", ""),
        ("zs08", "zs2", "2B beats 0.8B (zero-shot)?", ""),
        ("zs08_ab", "lora08", "LoRA beats zero-shot (0.8B, A/B scoring)?", ""),
        ("zs2_ab", "lora2", "LoRA beats zero-shot (2B, A/B scoring)?", "2B's A/B baseline is weak"),
        ("zs2", "lora2", "2B LoRA beats 2B zero-shot (generated answer)? *", "different scorers"),
        ("lora08", "lora2", "2B LoRA beats 0.8B LoRA?", ""),
        ("zs2", "lora08", "0.8B LoRA beats 2B zero-shot? *", "different scorers"),
        ("zs2_ab", "zs2", "2B zero-shot: generating beats A/B scoring?", "same model and prompt"),
    ],
    "LLMs vs Part 1": [
        ("p1_nb", "zs08", "0.8B zero-shot beats Part 1 LR?", ""),
        ("p1_nb", "fs08", "0.8B few-shot beats Part 1 LR?", ""),
        ("p1_nb", "zs2", "2B zero-shot beats Part 1 LR?", ""),
        ("p1_nb", "lora08", "0.8B LoRA beats Part 1 LR?", ""),
        ("p1_nb", "lora2", "2B LoRA beats Part 1 LR?", ""),
    ],
    "Part 1 vs Part 2 (seed 3)": [
        ("p2_pool", "p1_nb_s3", "Part 1 LR beats Part 2 pooling?", ""),
        ("p2_lstm", "p1_nb_s3", "Part 1 LR beats Part 2 LSTM?", ""),
        ("p2_lstm", "p1_mlp_s3", "Part 1 MLP beats Part 2 LSTM?", ""),
    ],
}
# Part 2 and Part 3 never share folds: (b - P1 on seed 0) + (P1 on seed 3 - Part 2), with independent posteriors.
BRIDGED = [("p2_lstm", b) for b in ("zs08", "zs2", "lora08", "lora2")]


def compare():
    rows = []
    for group, pairs in PAIRED.items():
        for a, b, question, note in pairs:
            rows.append(summarise(correlated_t(BY_KEY[a].folds, BY_KEY[b].folds), a, b, question, group, note))
    rng = np.random.default_rng(0)
    p1_vs_p2 = correlated_t(BY_KEY["p2_lstm"].folds, BY_KEY["p1_nb_s3"].folds)
    for a, b in BRIDGED:
        llm_vs_p1 = correlated_t(BY_KEY["p1_nb"].folds, BY_KEY[b].folds)
        draws = llm_vs_p1.rvs(DRAWS, random_state=rng) + p1_vs_p2.rvs(DRAWS, random_state=rng)
        rows.append(summarise(draws, a, b, f"{BY_KEY[b].label} beats Part 2 LSTM?", "LLMs vs Part 2 (bridged)",
                              "different splits: bridged through Part 1 LR"))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Resources: measured where the team logged it, otherwise an order-of-magnitude estimate (marked as such)
# ---------------------------------------------------------------------------------------------------------------------

# Task 2 metadata: trainable LoRA parameters and their share of the loaded model -> total parameter counts
LORA_TRAINABLE = {"0.8b": 5_411_328, "2b": 8_409_600}
LORA_SHARE = {"0.8b": 0.00714, "2b": 0.00445}
LLM_PARAMS = {m: LORA_TRAINABLE[m] / LORA_SHARE[m] for m in LORA_TRAINABLE}
LORA_TRAIN = {"0.8b": (343.6, 1.93), "2b": (340.3, 4.33)}  # mean A100 seconds per fold, peak GiB (Task 2)
MAX_TOKENS, TRUNCATED = 1024, 0.02032  # Task 2: 2.032% of reviews exceed 1,024 prompt tokens
TEMPLATE_TOKENS = 60  # chat template, instruction, options and answer: an estimate
FEW_SHOT_PROMPT_TOKENS = "mean_prompt_tokens"  # logged by few_shot_grid.py

# Part 2 architectures (part2/project.py, TASK4.md): 300-d fastText, classifier 2 x 50 hidden units
EMB, HEAD_HIDDEN = 300, 50
LSTM_HIDDEN, LSTM_LAYERS = 32, 2


def head_params(n_in):
    return (n_in * HEAD_HIDDEN + HEAD_HIDDEN) + (HEAD_HIDDEN * HEAD_HIDDEN + HEAD_HIDDEN) + (HEAD_HIDDEN * 2 + 2)


def lstm_params():
    total, n_in = 0, EMB
    for _ in range(LSTM_LAYERS):  # PyTorch LSTM: 4 gates, input and recurrent weights, two bias vectors
        total += 4 * (LSTM_HIDDEN * (n_in + LSTM_HIDDEN) + 2 * LSTM_HIDDEN)
        n_in = LSTM_HIDDEN
    return total + head_params(LSTM_HIDDEN)


def review_lengths():
    """Mean characters and word-level tokens per review, and characters per Qwen token.

    Characters per token is calibrated on Task 2's measured truncation: the review length at which 2.032% of
    reviews exceed 1,024 tokens must correspond to 1,024 tokens minus the prompt template.
    """
    from datasets import load_dataset

    texts = load_dataset("stanfordnlp/imdb", split="train")["text"]
    chars = np.array([len(t) for t in texts])
    tokens = [re.findall(r"\w+|[^\w\s]", t.lower()) for t in texts]
    words = np.array([len(t) for t in tokens])
    distinct = np.array([len(set(t)) for t in tokens])  # ~ nonzero columns of a unigram bag of words
    chars_per_token = np.quantile(chars, 1 - TRUNCATED) / (MAX_TOKENS - TEMPLATE_TOKENS)
    return chars.mean(), words.mean(), distinct.mean(), chars_per_token


def resources():
    mean_chars, mean_words, mean_distinct, cpt = review_lengths()
    qwen_tokens = mean_chars / cpt + TEMPLATE_TOKENS
    few_shot = pd.read_csv(P3 / "few-shot_qwen3.5-0.8b_summary.csv").set_index("config")
    fs_tokens = few_shot.loc[BEST_FEW_SHOT, f"{FEW_SHOT_PROMPT_TOKENS}_mean"]

    timing_file = OUT / "part1_cpu_timing.json"
    timing = json.loads(timing_file.read_text()) if timing_file.exists() else {}

    def cpu(name, key):
        records = timing.get(name, [])
        return float(np.mean([r[key] for r in records])) if records else np.nan

    nb_features = timing["lr_bigrams_nb"][0]["num_features"] if timing else np.nan
    bow_features = timing["lr_bow"][0]["num_features"] if timing else np.nan
    active = 315  # Part 1 features.md: a typical review activates ~315 bigram-space columns
    lstm_flops_per_token = 2 * (lstm_params() - head_params(LSTM_HIDDEN))

    def llm(model, tokens):
        return 2 * LLM_PARAMS[model] * tokens  # one forward pass ~ 2 FLOPs per parameter per token

    rows = [
        ("p1_bow", bow_features + 1, bow_features + 1, "CPU", cpu("lr_bow", "train_time"), np.nan,
         2 * mean_distinct, "measured on a laptop CPU"),
        ("p1_nb", nb_features + 1, nb_features + 1, "CPU", cpu("lr_bigrams_nb", "train_time"), np.nan,
         2 * active, "measured on a laptop CPU"),
        ("p2_pool", np.nan, head_params(EMB), "GPU", np.nan, np.nan,
         mean_words * EMB + 2 * head_params(EMB), "embeddings also trained; time not logged"),
        ("p2_lstm", lstm_params(), lstm_params(), "GPU", np.nan, np.nan,
         mean_words * lstm_flops_per_token + 2 * head_params(LSTM_HIDDEN), "plus frozen 300-d embeddings; time not logged"),
        ("zs08", LLM_PARAMS["0.8b"], 0, "none", 0, np.nan, llm("0.8b", qwen_tokens), "prompt only"),
        ("fs08", LLM_PARAMS["0.8b"], 0, "none", 0, np.nan, llm("0.8b", fs_tokens), "4 demonstrations in every prompt"),
        ("zs2", LLM_PARAMS["2b"], 0, "none", 0, np.nan, llm("2b", qwen_tokens),
         "lower bound: plus up to 256 generated tokens (Task 1: ~13x the 0.8B inference time)"),
        ("lora08", LLM_PARAMS["0.8b"], LORA_TRAINABLE["0.8b"], "A100", *LORA_TRAIN["0.8b"],
         llm("0.8b", qwen_tokens), "adapters can be merged: inference costs as the base model"),
        ("lora2", LLM_PARAMS["2b"], LORA_TRAINABLE["2b"], "A100", *LORA_TRAIN["2b"],
         llm("2b", qwen_tokens), "adapters can be merged: inference costs as the base model"),
    ]
    cols = ["key", "params_at_inference", "trainable_params", "training_hardware", "train_seconds_per_fold",
            "train_peak_gib", "inference_flops_per_review_est", "note"]
    df = pd.DataFrame(rows, columns=cols)
    df.insert(1, "label", df["key"].map(lambda k: BY_KEY[k].label))
    df.insert(2, "accuracy", df["key"].map(lambda k: BY_KEY[k].mean))
    # Whole-experiment compute (0.8B): what did the prompt search cost compared with LoRA?
    reviews = 25_000
    zs_grid = len(pd.read_csv(P3 / "zero-shot_qwen3.5-0.8b_summary.csv")) * reviews * llm("0.8b", qwen_tokens)
    fs_grid = sum(reviews * llm("0.8b", t) for t in few_shot[f"{FEW_SHOT_PROMPT_TOKENS}_mean"])
    lora_updates = 100 * 16  # Task 2: 100 updates x effective batch 16
    estimates = {
        "mean_review_chars": mean_chars, "mean_word_tokens": mean_words,
        "mean_distinct_word_tokens": mean_distinct, "chars_per_qwen_token": cpt,
        "mean_zero_shot_prompt_tokens_est": qwen_tokens, "mean_few_shot_prompt_tokens": fs_tokens,
        "flops_0.8b_zero_shot_grid_all_configs": zs_grid,
        "flops_0.8b_few_shot_grid_all_configs": fs_grid,
        # forward + backward ~ 3 forward passes per training example
        "flops_0.8b_lora_training_per_fold": 3 * lora_updates * llm("0.8b", qwen_tokens),
        "flops_0.8b_predict_one_fold": 5_000 * llm("0.8b", qwen_tokens),
    }
    return df, estimates


# ---------------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------------

def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelcolor=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def legend(ax, **kw):
    handles = [plt.Line2D([], [], marker=m, color=c, linestyle="", markersize=8, label=f)
               for f, (c, m) in FAMILY.items()]
    ax.legend(handles=handles, frameon=False, labelcolor=INK, **kw)


def plot_accuracy(path):
    systems = sorted(SYSTEMS, key=lambda s: s.mean)
    fig, ax = plt.subplots(figsize=(9, 6.2))
    for y, s in enumerate(systems):
        color, marker = FAMILY[s.family]
        ax.plot([100 * (s.mean - s.sd), 100 * (s.mean + s.sd)], [y, y], color=color, linewidth=2, alpha=0.6)
        ax.plot(100 * s.folds, [y] * FOLDS, linestyle="", marker="|", markersize=11, color=color)
        ax.plot(100 * s.mean, y, marker=marker, markersize=8, color=color, markeredgecolor="white")
        ax.text(100 * (s.folds.max()) + 0.25, y, f"{100 * s.mean:.1f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(systems)), [s.label for s in systems], fontsize=9)
    ax.set_xlabel("Accuracy (%) - marker: mean over 5 folds, bar: ±1 fold SD, ticks: individual folds", color=INK)
    style(ax)
    legend(ax, loc="lower right", fontsize=9)
    ax.set_title("IMDb accuracy, 5-fold cross-validation on the 25,000 training reviews", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_comparisons(comparisons, path):
    from matplotlib.transforms import blended_transform_factory

    df = comparisons.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.axvspan(-100 * ROPE, 100 * ROPE, color=GRID, zorder=0)
    ax.axvline(0, color=INK_2, linewidth=0.8)
    right = blended_transform_factory(ax.transAxes, ax.transData)
    for y, r in df.iterrows():
        color, marker = FAMILY[BY_KEY[r["b"]].family]
        ax.plot([r["ci95_low_pp"], r["ci95_high_pp"]], [y, y], color=color, linewidth=2)
        ax.plot(r["diff_pp"], y, marker=marker, color=color, markersize=7, markeredgecolor="white")
        ax.text(1.02, y, f"{r['p_b_better']:.2f}     {r['p_rope']:.2f}     {r['p_a_better']:.2f}",
                transform=right, va="center", fontsize=8.5, color=INK, family="monospace")
    ax.text(1.02, len(df) - 0.4, "P(yes)  P(tie)  P(no)", transform=right, fontsize=8.5, color=INK_2,
            family="monospace")
    ax.set_yticks(range(len(df)), df["question"], fontsize=8.5)
    groups = df["group"].to_numpy()
    for edge in np.flatnonzero(groups[1:] != groups[:-1]):
        ax.axhline(edge + 0.5, color=INK_2, linewidth=0.5, linestyle=":")
    for g in pd.unique(groups):
        top = np.flatnonzero(groups == g).max()
        ax.text(0.99, top + 0.42, g, transform=right, ha="right", va="top", fontsize=8, color=INK_2,
                style="italic")
    ax.set_ylim(-0.6, len(df) - 0.1)
    ax.set_xlabel("Accuracy difference (points): posterior mean and 95% interval. Grey band: ROPE ±0.5 points.\n"
                  "* compares different scorers (generated answer vs A/B probability).", color=INK, fontsize=9)
    style(ax)
    fig.suptitle("Which differences are real? Bayesian correlated t-test over the 5 folds",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.subplots_adjust(right=0.80)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_cost(res, path):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for _, r in res.iterrows():
        color, marker = FAMILY[BY_KEY[r["key"]].family]
        x, y = r["inference_flops_per_review_est"], 100 * r["accuracy"]
        ax.plot(x, y, marker=marker, color=color, markersize=9, markeredgecolor="white", linestyle="")
        label = BY_KEY[r["key"]].label
        if r["key"] == "zs2":  # a lower bound: the generated explanation is not counted
            ax.annotate("", xy=(x * 8, y), xytext=(x * 1.3, y), annotation_clip=False,
                        arrowprops=dict(arrowstyle="->", color=color, linewidth=1.2))
            label += " (+ generation)"
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8, color=INK)
    frontier = res.sort_values("inference_flops_per_review_est")
    best, xs, ys = -1, [], []
    for _, r in frontier.iterrows():
        if r["accuracy"] > best:
            best = r["accuracy"]
            xs.append(r["inference_flops_per_review_est"])
            ys.append(100 * best)
    ax.step(xs, ys, where="post", color=INK_2, linewidth=1, linestyle="--", zorder=0, label="best accuracy so far")
    ax.set_xscale("log")
    ax.set_xlim(right=res["inference_flops_per_review_est"].max() * 20)
    ax.set_xlabel("Inference compute per review (FLOPs, order-of-magnitude estimate, log scale)", color=INK)
    ax.set_ylabel("Accuracy (%)", color=INK)
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    legend(ax, loc="lower right", fontsize=9)
    fig.suptitle("Beating Part 1 costs about nine orders of magnitude more compute per review",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_sensitivity(path):
    """How much accuracy moves with the prompt or the demonstrations, against how much it moves across folds."""
    zs = pd.read_csv(P3 / "zero-shot_qwen3.5-0.8b_summary.csv")
    fs = pd.read_csv(P3 / "few-shot_qwen3.5-0.8b_summary.csv")
    fs_folds = pd.read_csv(P3 / "few-shot_qwen3.5-0.8b_folds.csv")
    rows = [
        ("Folds, best zero-shot prompt", 100 * BY_KEY["zs08"].folds),
        ("Folds, best few-shot setup", 100 * BY_KEY["fs08"].folds),
        (f"{len(zs)} zero-shot prompts (fold means)", 100 * zs["accuracy_mean"].to_numpy()),
        (f"{len(fs)} few-shot setups (fold means)", 100 * fs["accuracy_mean"].to_numpy()),
        ("Few-shot: every setup × fold (demos differ per fold)", 100 * fs_folds["accuracy"].to_numpy()),
    ]
    color, marker = FAMILY[PROMPT]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for y, (label, values) in enumerate(rows[::-1]):
        jitter = np.random.default_rng(y).uniform(-0.12, 0.12, len(values))
        ax.plot(values, y + jitter, linestyle="", marker=marker, markersize=5, color=color, alpha=0.7,
                markeredgecolor="white", markeredgewidth=0.5)
        ax.text(values.max() + 0.4, y, f"range {values.max() - values.min():.1f} pts", va="center",
                fontsize=8.5, color=INK_2)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]], fontsize=9)
    ax.set_xlabel("Accuracy (%), Qwen3.5-0.8B", color=INK)
    style(ax)
    fig.suptitle("Prompt choice moves accuracy far more than the data split does", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------

def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    systems = pd.DataFrame([{
        "key": s.key, "label": s.label, "family": s.family, "split_seed": s.split_seed, "scorer": s.scorer,
        **{f"fold_{f}": s.folds[f] for f in range(FOLDS)}, "mean": s.mean, "fold_sd": s.sd,
    } for s in SYSTEMS])
    systems.to_csv(OUT / "systems.csv", index=False)

    comparisons = compare()
    comparisons.to_csv(OUT / "comparisons.csv", index=False)

    res, estimates = resources()
    res.to_csv(OUT / "resources.csv", index=False)
    (OUT / "estimates.json").write_text(json.dumps(estimates, indent=2))

    plot_accuracy(FIGURES / "accuracy_by_system.png")
    plot_comparisons(comparisons, FIGURES / "comparisons.png")
    plot_cost(res, FIGURES / "accuracy_vs_inference_cost.png")
    plot_sensitivity(FIGURES / "prompt_sensitivity.png")

    pd.set_option("display.width", 200, "display.max_columns", 20, "display.max_colwidth", 48)
    print(systems[["label", "split_seed", "mean", "fold_sd"]].round(4).to_string(index=False), "\n")
    print(comparisons[["question", "diff_pp", "ci95_low_pp", "ci95_high_pp", "p_b_better", "p_rope",
                       "p_a_better"]].round(3).to_string(index=False), "\n")
    print(res.drop(columns="note").to_string(index=False), "\n")
    print(json.dumps(estimates, indent=2))


if __name__ == "__main__":
    main()
