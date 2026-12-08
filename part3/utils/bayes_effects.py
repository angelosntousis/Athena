"""Bayesian estimate of how much each prompt / decoding parameter changes accuracy, one model size at a time.

All per-fold accuracies of one model (zero-shot and few-shot CSVs in part3/results) go into one linear model:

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
ROPE as the correlated t-tests (0.5 points). Written to part3/results/bayes_effects_<model>.csv.

usage: python part3/utils/bayes_effects.py --model_name qwen3.5-0.8b [--draws 2000]
"""
import argparse
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm

RESULTS = Path(__file__).resolve().parents[1] / "results"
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


def load(model):
    zs = pd.read_csv(RESULTS / f"zero-shot_{model}_folds.csv")
    zs["k"], zs["order"], zs["selection"] = 0, "", ""
    zs["group"] = np.where(zs.sampling == "greedy", "zero-shot greedy", "zero-shot sampled")
    frames = [zs]
    fs_path = RESULTS / f"few-shot_{model}_folds.csv"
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = load(args.model_name)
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
    path = RESULTS / f"bayes_effects_{args.model_name}.csv"
    out.to_csv(path, index=False)
    pd.set_option("display.width", 200)
    print(out.drop(columns="model").round(3).to_string(index=False))
    print(f"baseline (reference prompt, mean over folds): {idata.posterior['alpha'].mean().item():.4f}")
    sd = 100 * idata.posterior["sigma"].mean(("chain", "draw")).to_series()
    print("noise SD per configuration (points): min", round(sd.min(), 2), sd.idxmin(), "max", round(sd.max(), 2), sd.idxmax())
    print("wrote", path)


if __name__ == "__main__":
    main()
