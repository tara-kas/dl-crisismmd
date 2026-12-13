"""Part C (C2: generalisation to a new disaster) figures.

Reads the outputs of partC/evaluate_c2.py (experiments/comparison/) and partC/ablation.py
(experiments/comparison_ablation/), each run's history.csv, the audited splits in partC/splits/,
and Part A's results_summary.csv for the in-domain reference. Writes PNGs to partC/figures/.

    .venv/bin/python partC/reporting/figures.py

Train: Harvey, Irma, Maria, Iraq-Iran, Sri Lanka. Validate: California. Test: Mexico.
Every run was trained on the same machine (Apple M5). Confusion matrices use each model's
median-validation-macro-F1 run, chosen before test evaluation.
"""
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PARTC = ROOT / "partC"
EXP = PARTC / "experiments"
SPLITS = PARTC / "splits"
FIG = PARTC / "figures"
FIG.mkdir(exist_ok=True)
sys.path[:0] = [str(PARTC), str(ROOT / "partA")]

# ---- style (matches partA/reporting/figures.py) ----
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.unicode_minus": False,
                     "savefig.facecolor": "white", "figure.facecolor": "white",
                     "text.color": "#162C43", "axes.edgecolor": "#D5DFE4",
                     "axes.labelcolor": "#4B6072", "xtick.color": "#4B6072", "ytick.color": "#4B6072",
                     "axes.spines.top": False, "axes.spines.right": False})
INK, SUB, RULE = "#152C43", "#4B6072", "#D5DFE4"
TEAL, RUST = "#007562", "#AC4B28"

MAIN = ["textcnn", "bilstm", "image", "fusion_textcnn", "fusion_bilstm",
        "fusion_textcnn_balanced", "fusion_bilstm_balanced"]
ABL = ["fusion_textcnn_balanced_no_text", "fusion_textcnn_balanced_no_image",
       "fusion_bilstm_balanced_no_text", "fusion_bilstm_balanced_no_image"]
ALL = MAIN + ABL
NAME = {"textcnn": "TextCNN", "bilstm": "BiLSTM", "image": "Image",
        "fusion_textcnn": "Fusion (TextCNN)", "fusion_bilstm": "Fusion (BiLSTM)",
        "fusion_textcnn_balanced": "Fusion (TextCNN) + balanced",
        "fusion_bilstm_balanced": "Fusion (BiLSTM) + balanced",
        "fusion_textcnn_balanced_no_text": "Balanced TextCNN fusion, text removed",
        "fusion_textcnn_balanced_no_image": "Balanced TextCNN fusion, image removed",
        "fusion_bilstm_balanced_no_text": "Balanced BiLSTM fusion, text removed",
        "fusion_bilstm_balanced_no_image": "Balanced BiLSTM fusion, image removed"}
SHORT = {**NAME, "fusion_textcnn_balanced": "Fusion\nTextCNN\n+ balanced",
         "fusion_bilstm_balanced": "Fusion\nBiLSTM\n+ balanced",
         "fusion_textcnn": "Fusion\nTextCNN", "fusion_bilstm": "Fusion\nBiLSTM",
         "fusion_textcnn_balanced_no_text": "TextCNN bal.\nno text", "fusion_textcnn_balanced_no_image": "TextCNN bal.\nno image",
         "fusion_bilstm_balanced_no_text": "BiLSTM bal.\nno text", "fusion_bilstm_balanced_no_image": "BiLSTM bal.\nno image"}
COLOR = {"textcnn": "#7E90A6", "bilstm": "#506E89", "image": "#2E61A9",
         "fusion_textcnn": "#007562", "fusion_bilstm": "#4FA38F",
         "fusion_textcnn_balanced": "#AC4B28", "fusion_bilstm_balanced": "#D08159",
         "fusion_textcnn_balanced_no_text": "#6E5AA8", "fusion_bilstm_balanced_no_text": "#A193CF",
         "fusion_textcnn_balanced_no_image": "#8C8C3A", "fusion_bilstm_balanced_no_image": "#BDBD72"}
# condition colours for the hypothesis / ablation figure
COND = {"baseline": TEAL, "balanced": RUST, "no_text": "#6E5AA8", "no_image": "#8C8C3A"}

runs = pd.concat([pd.read_csv(EXP / "comparison" / "results_per_run.csv"),
                  pd.read_csv(EXP / "comparison_ablation" / "results_per_run.csv")], ignore_index=True)
runs["seed"] = runs.seed.astype(int)
summary = pd.concat([pd.read_csv(EXP / "comparison" / "results_summary.csv", index_col=0),
                     pd.read_csv(EXP / "comparison_ablation" / "results_summary.csv", index_col=0)])
part_a = pd.read_csv(ROOT / "partA" / "experiments" / "comparison" / "results_summary.csv", index_col=0)
assert set(runs.model) == set(ALL) and (runs.groupby("model").seed.apply(sorted).map(tuple) == (0, 1, 2)).all()
median = runs[runs.median_validation_run].set_index("model")


def header(fig, title, desc):
    fig.text(.03, .975, title, fontsize=20, fontweight="bold", color=INK, va="top")
    fig.text(.03, .925, desc, fontsize=12.5, color=SUB, va="top")


def save(fig, name, note=None):
    if note:
        fig.text(.03, .012, note, fontsize=11, color=SUB, va="bottom")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


def style(ax, axis="y"):
    ax.grid(axis=axis, color=RULE, lw=.8)
    ax.set_axisbelow(True)


# ============================================================
# C1. Data: event composition and what the event-balanced sampler does
# ============================================================
def data_and_sampler():
    ev = pd.read_csv(SPLITS / "event_counts.csv").pivot_table(index=["split", "event_c2"], columns="label", values="n").reset_index()
    ev[["informative", "not_informative"]] = ev[["informative", "not_informative"]].astype(int)
    ev["total"] = ev.informative + ev.not_informative
    order = {"train": 0, "dev": 1, "test": 2}
    ev = ev.sort_values(["split", "total"], key=lambda s: s.map(order) if s.name == "split" else -s).reset_index(drop=True)
    pretty = {"harvey": "Harvey", "irma": "Irma", "maria": "Maria", "iraq_iran": "Iraq-Iran",
              "sri_lanka": "Sri Lanka", "california": "California", "mexico": "Mexico"}
    role = {"train": "train", "dev": "validation", "test": "test (held out)"}

    fig, axes = plt.subplots(1, 2, figsize=(18, 7.2), gridspec_kw={"width_ratios": [1.5, 1]})
    fig.subplots_adjust(left=.14, right=.98, top=.8, bottom=.13, wspace=.25)
    header(fig, "Seven events, three roles, and very different label mixes",
           "Left: pairs per event, split into informative and not informative. "
           "Right: how often each training example is drawn per epoch, with and without event balancing.")
    ax = axes[0]
    y = np.arange(len(ev))[::-1]
    ax.barh(y, ev.informative, color=TEAL, label="Informative")
    ax.barh(y, ev.not_informative, left=ev.informative, color="#C9D6DE", label="Not informative")
    for yi, r in zip(y, ev.itertuples()):
        ax.text(r.total + 40, yi, f"{r.total:,}  ({r.informative / r.total:.0%} informative)", va="center", fontsize=11, color=INK)
    ax.set_yticks(y, [f"{pretty[e]}  ·  {role[s]}" for s, e in zip(ev.split, ev.event_c2)])
    ax.set_xlim(0, ev.total.max() * 1.45)
    ax.set_xlabel("Image-tweet pairs")
    ax.legend(frameon=False, loc="lower right")
    style(ax, "x")

    ax = axes[1]
    tr = ev[ev.split == "train"]
    n = int(tr.total.sum())
    draws = (n / len(tr)) / tr.total.values  # expected draws per example per epoch with equal event weight
    yy = np.arange(len(tr))[::-1]
    ax.barh(yy + .2, np.ones(len(tr)), .38, color=TEAL, label="Shuffle (baseline): each example once")
    ax.barh(yy - .2, draws, .38, color=RUST, label="Event-balanced sampler (expected)")
    for yi, d in zip(yy, draws):
        ax.text(d + .05, yi - .2, f"{d:.2f}×", va="center", fontsize=11, color=RUST, fontweight="bold")
    ax.set_yticks(yy, [pretty[e] for e in tr.event_c2])
    ax.set_xlabel("Draws per example per epoch")
    ax.legend(frameon=False, loc="upper right", fontsize=10.5)
    ax.set_xlim(0, draws.max() * 1.3)
    ax.set_ylim(-.7, len(tr) + .6)
    style(ax, "x")
    save(fig, "C1_data_and_sampler",
         f"Balancing gives each of the 5 training events 20% of the {n:,} draws per epoch (sampling with replacement). "
         "Overlap audit: no tweet_id or image_id is shared between any two splits.")


# ============================================================
# C2. Main results on Mexico
# ============================================================
def main_results():
    fig, axes = plt.subplots(1, 2, figsize=(18, 7.2))
    fig.subplots_adjust(left=.05, right=.98, top=.78, bottom=.22, wspace=.15)
    header(fig, "Results on the unseen disaster (Mexico earthquake, 1,114 pairs)",
           "Mean over seeds 0, 1 and 2; error bars show ± one standard deviation. Models were selected on California only.")
    x = np.arange(len(MAIN))
    for ax, metric, title in [(axes[0], "test_macro_f1", "Macro-F1"), (axes[1], "test_accuracy", "Accuracy")]:
        m = summary.loc[MAIN, f"{metric}_mean"].values
        s = summary.loc[MAIN, f"{metric}_std"].values
        ax.bar(x, m, yerr=s, width=.7, capsize=5, color=[COLOR[k] for k in MAIN], error_kw={"ecolor": INK, "lw": 1.2})
        for i, (v, e) in enumerate(zip(m, s)):
            ax.text(i, v + e + .01, f"{v:.3f}", ha="center", fontsize=11.5, color=INK)
        ax.set_xticks(x, [SHORT[k] for k in MAIN], fontsize=10.5)
        ax.set_ylim(.5, .9)
        ax.set_title(title, fontsize=15, fontweight="bold", loc="left", color=INK)
        style(ax)
    save(fig, "C2_main_results",
         "Y-axis starts at 0.5. Single modalities (grey/blue), simple fusion (green) and fusion with event-balanced sampling (brown).")


# ============================================================
# C3. Hypothesis and ablation: baseline vs balanced vs modality-ablated balanced
# ============================================================
def hypothesis_ablation():
    conds = [("baseline", "Base", ""), ("balanced", "Bal.", "_balanced"),
             ("no_text", "−text", "_balanced_no_text"), ("no_image", "−image", "_balanced_no_image")]
    legend = [Patch(color=COND["baseline"], alpha=.6, label="Baseline: simple fusion"),
              Patch(color=COND["balanced"], alpha=.6, label="Improved: + event-balanced sampling"),
              Patch(color=COND["no_text"], alpha=.6, label="Ablation: balanced, text branch removed"),
              Patch(color=COND["no_image"], alpha=.6, label="Ablation: balanced, image branch removed")]
    fig, axes = plt.subplots(1, 2, figsize=(18, 7.6), sharey=False)
    fig.subplots_adjust(left=.05, right=.98, top=.74, bottom=.17, wspace=.15)
    header(fig, "Hypothesis: event-balanced sampling improves transfer to a new disaster",
           "Baseline vs improved model (event balancing) vs ablation (the balanced model retrained with one modality zeroed). "
           "Dots are seeds, bars are means.")
    for ax, (metric, title) in zip(axes, [("val_macro_f1", "Validation: California (used for selection)"),
                                         ("test_macro_f1", "Test: Mexico (never used for selection)")]):
        for g, enc in enumerate(["textcnn", "bilstm"]):
            for c, (cond, _, suffix) in enumerate(conds):
                model = f"fusion_{enc}{suffix}"
                v = runs[runs.model == model].sort_values("seed")[metric].values
                xpos = g * 5 + c
                ax.bar(xpos, v.mean(), .75, color=COND[cond], alpha=.3)
                ax.scatter(xpos + np.array([-.18, 0, .18]), v, color=COND[cond], s=45, zorder=3)
                ax.text(xpos, v.max() + .008, f"{v.mean():.3f}", ha="center", fontsize=10.5, color=INK)
        ticks = [g * 5 + c for g in range(2) for c in range(4)]
        ax.set_xticks(ticks, [lab for _ in range(2) for _, lab, _ in conds], fontsize=11)
        for g, enc in enumerate(["TextCNN encoder", "BiLSTM encoder"]):
            ax.text(g * 5 + 1.5, -.13, enc, transform=ax.get_xaxis_transform(), ha="center",
                    fontsize=13, fontweight="bold", color=INK)
        ax.set_ylim(.5, .85)
        ax.set_title(title, fontsize=14, fontweight="bold", loc="left", color=INK)
        style(ax)
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, .875), ncol=4, frameon=False, fontsize=11.5)
    save(fig, "C3_hypothesis_and_ablation",
         "Same architecture, optimiser, 20-epoch cap, patience 3 and seeds throughout. "
         "Ablated runs zero one branch's features inside the fusion model during training and testing.")


# ============================================================
# C4. Generalisation gap: Part A (events seen in training) vs Mexico (unseen)
# ============================================================
def generalisation_gap():
    shared = ["textcnn", "bilstm", "image", "fusion_textcnn", "fusion_bilstm"]
    fig, ax = plt.subplots(figsize=(14, 7))
    fig.subplots_adjust(left=.2, right=.95, top=.78, bottom=.14)
    header(fig, "Text models lose far more than the image model on a new disaster",
           "Test macro-F1 (mean of 3 seeds). Part A: official random split. Part C: trained without Mexico, tested on Mexico.")
    y = np.arange(len(shared))[::-1]
    for yi, m in zip(y, shared):
        a, c = part_a.loc[m, "test_macro_f1_mean"], summary.loc[m, "test_macro_f1_mean"]
        ax.plot([c, a], [yi, yi], color=RULE, lw=4, zorder=1)
        ax.scatter(a, yi, s=140, color="white", edgecolor=COLOR[m], lw=2.5, zorder=2)
        ax.scatter(c, yi, s=140, color=COLOR[m], zorder=3)
        ax.text(c - .006, yi + .22, f"{c:.3f}", ha="right", fontsize=11, color=COLOR[m])
        ax.text(a + .006, yi + .22, f"{a:.3f}", ha="left", fontsize=11, color=SUB)
        ax.text(.885, yi, f"−{a - c:.3f}", va="center", fontsize=12, fontweight="bold", color=RUST)
    ax.set_yticks(y, [NAME[m] for m in shared])
    ax.set_xlim(.57, .9)
    ax.set_xlabel("Test macro-F1")
    ax.text(.885, y.max() + .6, "Drop", fontsize=12, fontweight="bold", color=RUST)
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", mfc="white", mec=SUB, ms=11, label="Part A (seen events)"),
                       plt.Line2D([], [], marker="o", ls="", color=SUB, ms=11, label="Part C (Mexico, unseen)")],
              frameon=False, loc="lower left")
    style(ax, "x")
    save(fig, "C4_generalisation_gap",
         "Not identical test sets: Part A's test set is a random sample of all events (including Mexico), so this shows the "
         "cost of an unseen event, not a paired comparison.")


# ============================================================
# C5. Is California a good proxy for Mexico? (validation vs test, every run)
# ============================================================
def val_vs_test():
    fig, ax = plt.subplots(figsize=(13, 9))
    fig.subplots_adjust(left=.09, right=.7, top=.84, bottom=.1)
    header(fig, "Does validation on California predict performance on Mexico?",
           "One dot per run (11 configurations × 3 seeds). Points above the dashed line did better on Mexico than on California.")
    for m in ALL:
        d = runs[runs.model == m]
        ax.scatter(d.val_macro_f1, d.test_macro_f1, s=70, color=COLOR[m], edgecolor="white",
                   marker="o" if m in MAIN else "D", label=NAME[m])
    lo, hi = .5, .82
    ax.plot([lo, hi], [lo, hi], ls="--", color=SUB, lw=1)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Validation macro-F1 (California)")
    ax.set_ylabel("Test macro-F1 (Mexico)")
    r = np.corrcoef(runs.val_macro_f1, runs.test_macro_f1)[0, 1]
    fused = runs[runs.model.str.startswith("fusion") & ~runs.model.str.endswith("no_image")]
    rf = np.corrcoef(fused.val_macro_f1, fused.test_macro_f1)[0, 1]
    ax.text(.515, .8, f"Pearson r, all runs: {r:.2f}\nPearson r, image-using fusion runs only: {rf:.2f}",
            fontsize=11.5, color=INK, va="top")
    ax.legend(frameon=False, fontsize=10.5, loc="upper left", bbox_to_anchor=(1.02, 1))
    style(ax, "both")
    save(fig, "C5_validation_vs_test",
         "Across models, California ranks configurations well; within the strong image-using models, it barely separates them.")


# ============================================================
# C6. Learning curves (main models and ablation)
# ============================================================
def learning_curves(models, name, title):
    n = len(models)
    fig, axes = plt.subplots(2, n, figsize=(3.9 * n + 1, 8.2), sharex=True)
    fig.subplots_adjust(left=.05 if n > 4 else .08, right=.985, top=.8, bottom=.11, hspace=.28, wspace=.3)
    header(fig, title, "Top: validation (California) macro-F1. Bottom: training cross-entropy (dashed) and validation "
                       "cross-entropy (solid). One line per seed; the dot marks the epoch kept by early stopping.")
    shades = [1.0, .65, .38]
    for c, m in enumerate(models):
        for _, r in runs[runs.model == m].sort_values("seed").iterrows():
            h = pd.read_csv(EXP / r.run_dir / "history.csv")
            a = shades[r.seed]
            axes[0, c].plot(h.epoch, h.val_macro_f1, color=COLOR[m], alpha=a, lw=2, label=f"seed {r.seed}")
            b = h[h.epoch == r.best_epoch]
            axes[0, c].plot(b.epoch, b.val_macro_f1, "o", color=COLOR[m], alpha=a, ms=8, mec="white")
            axes[1, c].plot(h.epoch, h.val_loss, color=COLOR[m], alpha=a, lw=2)
            axes[1, c].plot(h.epoch, h.train_ce, color=COLOR[m], alpha=a, lw=1.5, ls="--")
        axes[0, c].set_title(SHORT[m].replace("\n", " "), fontsize=12.5, fontweight="bold", color=COLOR[m], loc="left")
        axes[1, c].set_xlabel("Epoch")
        for ax in axes[:, c]:
            style(ax)
    axes[0, 0].set_ylabel("Val macro-F1")
    axes[1, 0].set_ylabel("Cross-entropy")
    axes[0, 0].legend(frameon=False, fontsize=9.5, loc="lower right")
    save(fig, name, "Patience 3 on validation macro-F1, at most 20 epochs. Many runs peak in the first 1-3 epochs: "
                    "validation on a different event stops improving long before training loss does.")


# ============================================================
# C7. Confusion matrices on Mexico (median-validation run of each configuration)
# ============================================================
def confusion_matrices():
    fig, axes = plt.subplots(3, 4, figsize=(19, 14.5))
    fig.subplots_adjust(left=.08, right=.98, top=.88, bottom=.06, hspace=.5, wspace=.55)
    header(fig, "Where each configuration makes its mistakes on Mexico (1,114 pairs)",
           "Rows are the true class, columns the prediction. Count and percentage of the row. "
           "Each panel uses the median-validation seed.")
    cmap = LinearSegmentedColormap.from_list("inkblue", ["#F3F7F9", "#BFDAE5", "#75A8C0", "#28698B", "#123F5C"])
    labels = ["Not inf.", "Informative"]
    slots = list(axes[0]) + list(axes[1, :3]) + list(axes[2])  # row 3 holds only the ablation
    axes[1, 3].set_visible(False)
    for ax, m in zip(slots, ALL):
        folder = "comparison" if m in MAIN else "comparison_ablation"
        cm = pd.read_csv(EXP / folder / "confusion_matrices" / f"{m}.csv", index_col=0).values
        ratio = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(ratio, vmin=0, vmax=1, cmap=cmap)
        for (i, j), v in np.ndenumerate(cm):
            col = "white" if ratio[i, j] > .56 else INK
            ax.text(j, i - .1, f"{v}", ha="center", va="center", color=col, fontsize=15, fontweight="bold")
            ax.text(j, i + .22, f"{ratio[i, j]:.1%}", ha="center", va="center", color=col, fontsize=10)
        ax.set_xticks([0, 1], labels, fontsize=10.5)
        ax.set_yticks([0, 1], labels, fontsize=10.5)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{SHORT[m].replace(chr(10), ' ')}  ·  s{median.loc[m, 'seed']}", fontsize=11.5,
                     fontweight="bold", color=COLOR[m], loc="left")
    save(fig, "C7_confusion_matrices", "Rows 1-2: single modalities, simple fusion and event balancing. "
                                       "Row 3: modality ablation of the balanced fusion models.")


# ============================================================
# C8. Vocabulary shift: is the text drop explained by unseen words?
# ============================================================
def vocab_shift():
    from data import build_vocab, load_split, tokenise
    from data_c2 import load_c2_split

    def oov(df, vocab):
        toks = [t for s in df.tweet_text for t in tokenise(s)]
        unseen = Counter(t for t in toks if t not in vocab)
        return sum(unseen.values()) / len(toks), unseen

    v_c = build_vocab(load_c2_split("train").tweet_text)      # source-only vocabulary (5 events)
    v_a = build_vocab(load_split("train").tweet_text)         # Part A official-train vocabulary
    rates = {"Part A test\n(Part A vocab)": oov(load_split("test"), v_a)[0],
             "California\n(validation)": oov(load_c2_split("dev"), v_c)[0]}
    r_mx, unseen_mx = oov(load_c2_split("test"), v_c)
    rates["Mexico\n(test)"] = r_mx

    fig, axes = plt.subplots(1, 2, figsize=(17, 7.4), gridspec_kw={"width_ratios": [1, 1.3]})
    fig.subplots_adjust(left=.06, right=.98, top=.78, bottom=.17, wspace=.3)
    header(fig, "Unseen words do not explain the text models' drop on Mexico",
           "Left: share of tokens missing from the training vocabulary (min frequency 2). "
           "Right: the most frequent Mexico tokens the source-only vocabulary has never seen.")
    ax = axes[0]
    cols = [SUB, "#75A8C0", RUST]
    ax.bar(range(3), [r * 100 for r in rates.values()], color=cols, width=.6)
    for i, r in enumerate(rates.values()):
        ax.text(i, r * 100 + .2, f"{r:.1%}", ha="center", fontsize=13, fontweight="bold", color=INK)
    ax.set_xticks(range(3), list(rates.keys()))
    ax.set_ylabel("Out-of-vocabulary tokens (%)")
    ax.set_ylim(0, 14)
    style(ax)

    ax = axes[1]
    top = unseen_mx.most_common(15)[::-1]
    ax.barh(range(len(top)), [c for _, c in top], color=RUST, alpha=.85)
    ax.set_yticks(range(len(top)), [w for w, _ in top], fontsize=11.5)
    for i, (_, c) in enumerate(top):
        ax.text(c + 1.5, i, str(c), va="center", fontsize=10.5, color=INK)
    ax.set_xlabel("Occurrences in Mexico tweets")
    style(ax, "x")
    save(fig, "C8_vocabulary_shift",
         "Mexico has about as many unseen tokens as Part A's own test set, which suggests the drop comes from which known words signal\n"
         "informativeness, not how many words are unknown. Unseen words are event-specific (hashtags, places, Spanish).")


if __name__ == "__main__":
    data_and_sampler()
    main_results()
    hypothesis_ablation()
    generalisation_gap()
    val_vs_test()
    learning_curves(MAIN, "C6a_learning_curves_main", "Learning curves: single modalities, fusion and event balancing")
    learning_curves(ABL, "C6b_learning_curves_ablation", "Learning curves: modality ablation of the balanced fusion models")
    confusion_matrices()
    vocab_shift()
