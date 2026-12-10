"""Build the README figures from the saved result tables.

Usage (from the repository root):  python .github/assets/make_figures.py

Every number is read from results/; nothing is typed in by hand except the
labels. Each figure is written twice, as *-light.svg and *-dark.svg, so the
README can pick the variant matching the reader's GitHub theme. The SVGs carry
small CSS animations that are switched off under prefers-reduced-motion.
"""
import csv
import gzip
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parent

FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
THEMES = {
    "light": dict(ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  card="#ffffff", border="rgba(11,11,11,0.12)", muted="#9c9c9c",
                  series=["#257de0", "#f47230", "#00b894", "#f2a600"], neg="#ec4647"),
    "dark": dict(ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 card="#191919", border="rgba(255,255,255,0.12)", muted="#6b6b6b",
                 series=["#338ced", "#e76624", "#00a888", "#d28e05"], neg="#eb6263"),
}
EASE = "cubic-bezier(.2,.8,.2,1)"
MOTION_OFF = "@media (prefers-reduced-motion: reduce){*{animation:none!important}}"


# --------------------------------------------------------------------- data
def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as handle:
        return list(csv.DictReader(handle))


def by_key(path, key):
    return {row[key]: row for row in rows(path)}


def headline():
    """Best result per study, as (family, label, accuracy %)."""
    sparse = {(r["model"], r["representation"], r["split_seed"]): float(r["accuracy"])
              for r in rows(RESULTS / "baselines/index.csv")}
    encoders = rows(RESULTS / "encoders/configurations.csv")
    pool = next(r for r in encoders if r["run_name"] == "embed-and-pool-fasttext-fine-tuned")
    lstm = max((r for r in encoders if r["encoder"] == "lstm" and r["split_seed"] == "3"
                and r["fit_fraction"] == "1"), key=lambda r: float(r["accuracy"]))
    z08 = by_key(RESULTS / "prompting/zero-shot_qwen3.5-0.8b_summary.csv", "config")
    z2 = by_key(RESULTS / "prompting/zero-shot_qwen3.5-2b_summary.csv", "config")
    lora = rows(RESULTS / "lora/folds.csv")

    def lora_mean(model):
        return 100 * statistics.mean(float(r["adapted_accuracy"]) for r in lora if r["model"] == model)

    tfidf_nb = "tf-idf + bigrams + NB"
    return [
        ("Sparse features", "Logistic regression · TF-IDF bigrams + NB",
         100 * sparse[("Logistic regression", tfidf_nb, "3")]),
        ("Sparse features", "MLP 2×256 · TF-IDF bigrams + NB",
         100 * sparse[("MLP 2x256", tfidf_nb, "3")]),
        ("Word-embedding encoders", "Mean pooling · trainable fastText", 100 * float(pool["accuracy"])),
        ("Word-embedding encoders", "Tuned 2-layer LSTM · frozen fastText", 100 * float(lstm["accuracy"])),
        ("Prompted LLMs (zero-shot)", "Qwen3.5-0.8B",
         100 * float(z08["mcq_role-none_quotes-triple"]["accuracy_mean"])),
        ("Prompted LLMs (zero-shot)", "Qwen3.5-2B · one-letter instruction",
         100 * float(z2["mcq_role-none_quotes-triple_instr-letter"]["accuracy_mean"])),
        ("LoRA fine-tuning", "Qwen3.5-0.8B", lora_mean("0.8b")),
        ("LoRA fine-tuning", "Qwen3.5-2B", lora_mean("2b")),
    ]


# ------------------------------------------------------------------ helpers
def svg(width, height, theme, body, extra_css="", title=""):
    t = THEMES[theme]
    css = f"""
text{{font-family:{FONT};fill:{t['ink']}}}
.ink2{{fill:{t['ink2']}}} .b{{font-weight:600}}
.grid{{stroke:{t['grid']};stroke-width:1}} .axis{{stroke:{t['axis']};stroke-width:1}}
@keyframes slide{{from{{transform:translateX(var(--dx));opacity:0}}to{{transform:none;opacity:1}}}}
@keyframes fade{{from{{opacity:0}}to{{opacity:1}}}}
@keyframes draw{{from{{stroke-dashoffset:1}}to{{stroke-dashoffset:0}}}}
.slide{{animation:slide 1.1s {EASE} var(--t,0s) both}}
.fade{{animation:fade .6s ease-out var(--t,0s) both}}
.draw{{stroke-dasharray:1;animation:draw 1s {EASE} var(--t,0s) both}}
{extra_css}
{MOTION_OFF}"""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-label="{title}">\n'
            f"<title>{title}</title>\n<style>{css}</style>\n{body}\n</svg>\n")


def scale(lo, hi, x0, x1):
    return lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)


def x_axis(xs, ticks, y_top, y_bottom, fmt="{:g}%"):
    out = []
    for v in ticks:
        x = xs(v)
        out.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{y_top}" y2="{y_bottom}"/>')
        out.append(f'<text class="ink2" x="{x:.1f}" y="{y_bottom + 18}" font-size="12" '
                   f'text-anchor="middle">{fmt.format(v)}</text>')
    return out


def write(name, build):
    for theme in THEMES:
        (OUT / f"{name}-{theme}.svg").write_text(build(theme))


# ------------------------------------------------------------------ figures
def banner(theme):
    t = THEMES[theme]
    reviews = [
        ("“The plot meanders, but the final act", "is genuinely moving.”", "Positive", t["series"][0]),
        ("“Not even this cast could save", "such a lifeless script.”", "Negative", t["neg"]),
        ("“I wanted to love it.", "I really, really didn’t.”", "Negative", t["neg"]),
    ]
    cards = []
    for i, (line1, line2, label, colour) in enumerate(reviews):
        cards.append(f"""<g class="rev r{i}">
  <text x="474" y="96" font-size="14.5">{line1}</text>
  <text x="474" y="118" font-size="14.5">{line2}</text>
  <rect x="474" y="138" width="{86 if label == 'Positive' else 90}" height="26" rx="13" fill="{colour}"/>
  <text x="{517 if label == 'Positive' else 519}" y="156" font-size="13" font-weight="600" text-anchor="middle" style="fill:#fff">{label}</text>
</g>""")
    chips = ["Sparse features", "Word embeddings", "LSTMs", "Prompted LLMs", "LoRA"]
    chip_svg, x = [], 32
    for i, chip in enumerate(chips):
        w = 13 + 7.1 * len(chip)
        chip_svg.append(f'<g class="fade" style="--t:{0.25 + 0.15 * i:.2f}s">'
                        f'<rect x="{x:.0f}" y="186" width="{w:.0f}" height="26" rx="13" fill="none" '
                        f'stroke="{t["border"]}"/><text class="ink2" x="{x + w / 2:.0f}" y="203.5" '
                        f'font-size="12.5" text-anchor="middle">{chip}</text></g>')
        x += w + 8
    css = """
.rev{opacity:0;animation:cycle 12s linear infinite}
.r0{opacity:1;animation-delay:0s}.r1{animation-delay:4s}.r2{animation-delay:8s}
@keyframes cycle{0%{opacity:0}3%{opacity:1}30%{opacity:1}33.3%{opacity:0}100%{opacity:0}}
@keyframes blink{50%{opacity:0}}
.caret{animation:blink 1s steps(1) infinite}
@media (prefers-reduced-motion: reduce){.r1,.r2{opacity:0}.r0{opacity:1}}"""
    body = f"""<rect x="0.5" y="0.5" width="759" height="237" rx="16" fill="{t['card']}" stroke="{t['border']}"/>
<text x="32" y="78" font-size="46" font-weight="700" letter-spacing="-1">Athena</text>
<text class="ink2" x="32" y="110" font-size="16">Sentiment analysis on 25,000 IMDb reviews,</text>
<text class="ink2" x="32" y="132" font-size="16">from bag-of-words to fine-tuned LLMs.</text>
{''.join(chip_svg)}
<line x1="444" x2="444" y1="36" y2="164" stroke="{t['border']}"/>
<text class="ink2" x="474" y="56" font-size="11.5" letter-spacing="1.2">REVIEW  →  PREDICTION</text>
{''.join(cards)}"""
    return svg(760, 238, theme, body, css, "Athena: sentiment analysis on IMDb reviews")


def results_figure(theme):
    t = THEMES[theme]
    data = headline()
    families = list(dict.fromkeys(f for f, _, _ in data))
    colour = {f: t["series"][i] for i, f in enumerate(families)}
    xs = scale(88, 96, 330, 700)
    body, y, k = [], 92, 0
    plot_top = y - 8
    rows_svg = []
    for family in families:
        rows_svg.append(f'<circle cx="22" cy="{y - 4}" r="5" fill="{colour[family]}"/>'
                        f'<text class="b" x="34" y="{y}" font-size="13.5">{family}</text>')
        y += 24
        for fam, label, acc in data:
            if fam != family:
                continue
            x = xs(acc)
            rows_svg.append(f'<text class="ink2" x="34" y="{y + 4}" font-size="13">{label}</text>')
            rows_svg.append(f'<line class="grid" x1="{xs(88)}" x2="{xs(96)}" y1="{y}" y2="{y}" stroke-dasharray="2 4"/>')
            rows_svg.append(
                f'<g class="slide" style="--dx:{xs(88) - x:.0f}px;--t:{0.15 + 0.12 * k:.2f}s">'
                f'<circle cx="{x:.1f}" cy="{y}" r="7" fill="{colour[family]}" stroke="{t["card"]}" stroke-width="2"/>'
                f'<text class="b" x="{x + 13:.1f}" y="{y + 4.5}" font-size="13">{acc:.2f}%</text></g>')
            y += 26
            k += 1
        y += 12
    plot_bottom = y - 18
    body += x_axis(xs, range(88, 97, 2), plot_top, plot_bottom)
    body += rows_svg
    height = plot_bottom + 62
    body.insert(0, f'<text class="b" x="16" y="30" font-size="17">Best accuracy reached by each approach</text>'
                   f'<text class="ink2" x="16" y="52" font-size="13">Five-fold cross-validation on the 25,000 IMDb '
                   f'training reviews. Studies differ in split seed and answer scoring,</text>'
                   f'<text class="ink2" x="16" y="69" font-size="13">so read this as a map of the project, '
                   f'not one matched leaderboard.</text>')
    body.append(f'<text class="ink2" x="{xs(92):.0f}" y="{plot_bottom + 40}" font-size="12" '
                f'text-anchor="middle">accuracy (axis starts at 88%)</text>')
    return svg(760, height, theme, "\n".join(body), title="Best accuracy reached by each approach")


def lora_figure(theme):
    t = THEMES[theme]
    folds = rows(RESULTS / "lora/folds.csv")
    z2 = by_key(RESULTS / "prompting/zero-shot_qwen3.5-2b_summary.csv", "config")
    prompted_2b = 100 * float(z2["mcq_role-none_quotes-triple_instr-letter"]["accuracy_mean"])
    xs = scale(84, 96, 150, 700)
    blue = t["series"][0]
    body = [f'<text class="b" x="16" y="30" font-size="17">LoRA fine-tuning: same prompt, same scorer, before and after</text>',
            f'<text class="ink2" x="16" y="52" font-size="13">100 optimizer updates (1,600 training reviews) per fold. '
            f'Small dots are the five individual folds.</text>']
    # legend
    body.append(f'<circle cx="22" cy="78" r="6" fill="{t["card"]}" stroke="{t["muted"]}" stroke-width="2.5"/>'
                f'<text class="ink2" x="34" y="82.5" font-size="12.5">Base model</text>'
                f'<circle cx="124" cy="78" r="6" fill="{blue}"/>'
                f'<text class="ink2" x="136" y="82.5" font-size="12.5">After LoRA</text>'
                f'<line x1="232" x2="232" y1="70" y2="86" stroke="{t["ink2"]}" stroke-width="1.5" stroke-dasharray="3 3"/>'
                f'<text class="ink2" x="242" y="82.5" font-size="12.5">2B prompted, scored on its generated answer '
                f'({prompted_2b:.2f}%)</text>')
    top, gap = 120, 70
    body += x_axis(xs, range(84, 97, 2), top - 26, top + gap + 26)
    for i, (model, name) in enumerate([("0.8b", "Qwen3.5-0.8B"), ("2b", "Qwen3.5-2B")]):
        y = top + i * gap
        sub = [r for r in folds if r["model"] == model]
        base = [100 * float(r["baseline_accuracy"]) for r in sub]
        lora = [100 * float(r["adapted_accuracy"]) for r in sub]
        b, a = statistics.mean(base), statistics.mean(lora)
        delay = 0.3 + 0.5 * i
        body.append(f'<text class="b" x="16" y="{y + 5}" font-size="14">{name}</text>')
        for v in base:
            body.append(f'<circle cx="{xs(v):.1f}" cy="{y}" r="3" fill="{t["muted"]}" opacity=".55"/>')
        for v in lora:
            body.append(f'<circle class="fade" style="--t:{delay + 0.8:.2f}s" cx="{xs(v):.1f}" cy="{y}" r="3" fill="{blue}" opacity=".5"/>')
        body.append(f'<line class="draw" style="--t:{delay:.2f}s" pathLength="1" x1="{xs(b) + 8:.1f}" x2="{xs(a) - 8:.1f}" '
                    f'y1="{y}" y2="{y}" stroke="{blue}" stroke-width="2.5" stroke-linecap="round"/>')
        body.append(f'<circle cx="{xs(b):.1f}" cy="{y}" r="7" fill="{t["card"]}" stroke="{t["muted"]}" stroke-width="2.5"/>'
                    f'<text class="ink2" x="{xs(b):.1f}" y="{y + 26}" font-size="12.5" text-anchor="middle">{b:.2f}%</text>')
        body.append(f'<g class="fade" style="--t:{delay + 0.8:.2f}s"><circle cx="{xs(a):.1f}" cy="{y}" r="7.5" fill="{blue}" '
                    f'stroke="{t["card"]}" stroke-width="2"/><text class="b" x="{xs(a):.1f}" y="{y + 26}" font-size="12.5" '
                    f'text-anchor="middle">{a:.2f}%</text>'
                    f'<text class="b" x="{(xs(a) + xs(b)) / 2:.1f}" y="{y - 13}" font-size="13" text-anchor="middle">'
                    f'+{a - b:.2f} pp</text></g>')
    y2 = top + gap
    xp = xs(prompted_2b)
    body.append(f'<line x1="{xp:.1f}" x2="{xp:.1f}" y1="{y2 - 22}" y2="{y2 + 12}" stroke="{t["ink2"]}" '
                f'stroke-width="1.5" stroke-dasharray="3 3"/>')
    return svg(760, top + gap + 80, theme, "\n".join(body), title="LoRA accuracy before and after fine-tuning")


def decoding_figure(theme):
    t = THEMES[theme]
    base = "mcq_role-none_quotes-triple"
    settings = [("Greedy (default)", ""), ("top-p 0.5", "_sample-t1-p0.5-k0"), ("top-p 0.8", "_sample-t1-p0.8-k0"),
                ("top-p 0.95", "_sample-t1-p0.95-k0"), ("top-k 50", "_sample-t1-p1-k50"),
                ("top-k 20", "_sample-t1-p1-k20"), ("top-k 5", "_sample-t1-p1-k5")]
    models = [("Qwen3.5-0.8B", by_key(RESULTS / "prompting/zero-shot_qwen3.5-0.8b_summary.csv", "config"), t["series"][0]),
              ("Qwen3.5-2B", by_key(RESULTS / "prompting/zero-shot_qwen3.5-2b_summary.csv", "config"), t["series"][1])]
    xs = scale(78, 94, 200, 700)
    body = [f'<text class="b" x="16" y="30" font-size="17">Sampling makes the same prompt less accurate</text>',
            f'<text class="ink2" x="16" y="52" font-size="13">Zero-shot, same prompt. Every sampled run uses '
            f'temperature 1. Five folds each, except where marked.</text>']
    lx = 16
    for name, _, c in models:
        body.append(f'<circle cx="{lx + 6}" cy="78" r="6" fill="{c}"/><text class="ink2" x="{lx + 17}" y="82.5" font-size="12.5">{name}</text>')
        lx += 120
    top = 116
    body += x_axis(xs, range(78, 95, 4), top - 16, top + 26 * (len(settings) - 1) + 14)
    for i, (label, suffix) in enumerate(settings):
        y = top + 26 * i
        partial = [n for n, table, _ in models if table[base + suffix]["folds"] != "5"]
        note = f" *" if partial else ""
        body.append(f'<text class="{"b" if i == 0 else "ink2"}" x="16" y="{y + 4.5}" font-size="13">{label}{note}</text>')
        vals = [100 * float(table[base + suffix]["accuracy_mean"]) for _, table, _ in models]
        body.append(f'<line class="grid" x1="{xs(min(vals)):.1f}" x2="{xs(max(vals)):.1f}" y1="{y}" y2="{y}" stroke-width="2"/>')
        for j, ((name, table, c), v) in enumerate(zip(models, vals)):
            body.append(f'<g class="slide" style="--dx:{xs(94) - xs(v):.0f}px;--t:{0.1 + 0.1 * i:.2f}s">'
                        f'<circle cx="{xs(v):.1f}" cy="{y}" r="6.5" fill="{c}" stroke="{t["card"]}" stroke-width="2"/></g>')
            if i in (0, len(settings) - 1):
                anchor, dx = ("end", -12) if j == 0 else ("start", 12)
                body.append(f'<text class="fade" style="--t:1.1s" x="{xs(v) + dx:.1f}" y="{y + 4.5}" font-size="12.5" '
                            f'text-anchor="{anchor}">{v:.1f}%</text>')
    bottom = top + 26 * (len(settings) - 1) + 14
    body.append(f'<text class="ink2" x="16" y="{bottom + 44}" font-size="12">* 2B top-k 50 finished 3 of 5 folds. '
                f'Some sampled answers ran out of tokens before naming a label.</text>')
    return svg(760, bottom + 58, theme, "\n".join(body), title="Accuracy under greedy decoding and sampling")


if __name__ == "__main__":
    write("banner", banner)
    write("results", results_figure)
    write("lora", lora_figure)
    write("decoding", decoding_figure)
    print("wrote", sorted(p.name for p in OUT.glob("*.svg")))
