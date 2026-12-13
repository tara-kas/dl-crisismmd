"""Part A figures (binary informativeness).

Reads the outputs of eval_comparison.py and each run's history.csv / test_predictions.csv,
and writes PNGs to partA/figures/.

    .venv/bin/python partA/reporting/figures.py

Every figure uses the 15 final runs listed in partA/experiments/comparison/results_per_run.csv
(5 models x seeds 0-2) plus the majority baseline. Confusion matrices and examples use the
median-validation-macro-F1 run of each model, as the brief requires.
Training time is only compared between runs trained on the same machine.
"""
import re
import textwrap
import unicodedata
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "partA" / "experiments"
CMP = EXP / "comparison"
IMAGES = ROOT / "data" / "images_extract" / "CrisisMMD_v2.0"
SPLITS = ROOT / "data" / "splits" / "crisismmd_datasplit_agreed_label"
FIG = ROOT / "partA" / "figures"
FIG.mkdir(exist_ok=True)

# ---- style (matches partB/reporting/figures.py) ----
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.unicode_minus": False,
                     "savefig.facecolor": "white", "figure.facecolor": "white",
                     "text.color": "#162C43", "axes.edgecolor": "#D5DFE4",
                     "axes.labelcolor": "#4B6072", "xtick.color": "#4B6072", "ytick.color": "#4B6072",
                     "axes.spines.top": False, "axes.spines.right": False})
INK, SUB, RULE = "#152C43", "#4B6072", "#D5DFE4"
TEAL, RUST = "#007562", "#AC4B28"

MODELS = ["majority", "textcnn", "bilstm", "image", "fusion_textcnn", "fusion_bilstm"]
LEARNED = MODELS[1:]
NAME = {"majority": "Majority", "textcnn": "TextCNN", "bilstm": "BiLSTM", "image": "Image",
        "fusion_textcnn": "Fusion (TextCNN)", "fusion_bilstm": "Fusion (BiLSTM)"}
COLOR = {"majority": "#A9B4BF", "textcnn": "#7E90A6", "bilstm": "#506E89", "image": "#2E61A9",
         "fusion_textcnn": "#007562", "fusion_bilstm": "#4FA38F"}
# runs are stored per person; each person trained on a different machine
MACHINE = {"tara": "Apple M1", "Artemis": "Apple M5"}

summary = pd.read_csv(CMP / "results_summary.csv").set_index("model")
runs = pd.read_csv(CMP / "results_per_run.csv")
learned = runs[runs.model.isin(LEARNED)].copy()
learned["seed"] = learned.seed.astype(int)
learned["owner"] = learned.run_dir.str.extract(r"experiments/(\w+)/")[0]
learned["machine"] = learned.owner.map(MACHINE)
median = learned[learned.median_validation_run].set_index("model")


def run_path(rel):
    return ROOT / rel


def header(fig, title, desc):
    fig.text(.03, .975, title, fontsize=20, fontweight="bold", color=INK, va="top")
    fig.text(.03, .925, desc, fontsize=12.5, color=SUB, va="top")


def save(fig, name, note=None):
    if note:
        fig.text(.03, .012, note, fontsize=11, color=SUB, va="bottom")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


# ============================================================
# 1. Learning curves
# ============================================================
def learning_curves():
    fig, axes = plt.subplots(2, 5, figsize=(20, 8.2), sharex=True)
    fig.subplots_adjust(left=.05, right=.985, top=.80, bottom=.11, hspace=.28, wspace=.28)
    header(fig, "Learning curves for the five learned models",
           "Top: validation macro-F1 per epoch. Bottom: training objective, CE + L1 (dashed), and validation cross-entropy (solid). "
           "One line per seed; the dot marks the epoch kept by early stopping.")
    shades = [1.0, .65, .38]
    for c, m in enumerate(LEARNED):
        for _, r in learned[learned.model == m].sort_values("seed").iterrows():
            h = pd.read_csv(run_path(r.run_dir) / "history.csv")
            a = shades[r.seed]
            axes[0, c].plot(h.epoch, h.val_macro_f1, color=COLOR[m], alpha=a, lw=2, label=f"seed {r.seed}")
            b = h[h.epoch == r.best_epoch]
            axes[0, c].plot(b.epoch, b.val_macro_f1, "o", color=COLOR[m], alpha=a, ms=8, mec="white")
            axes[1, c].plot(h.epoch, h.val_loss, color=COLOR[m], alpha=a, lw=2)
            # Artemis's runs log only the full objective as train_loss (= CE + L1), same as train_total
            train = h["train_total"] if "train_total" in h else h["train_loss"]
            axes[1, c].plot(h.epoch, train, color=COLOR[m], alpha=a, lw=1.5, ls="--")
            axes[1, c].axvline(r.best_epoch, color=COLOR[m], alpha=a * .35, lw=1)
        axes[0, c].set_title(NAME[m], fontsize=14, fontweight="bold", color=COLOR[m], loc="left")
        axes[1, c].set_xlabel("Epoch")
        for ax in axes[:, c]:
            ax.grid(axis="y", color=RULE, lw=.8)
    axes[0, 0].set_ylabel("Validation macro-F1")
    axes[1, 0].set_ylabel("Loss")
    axes[0, 0].legend(frameon=False, fontsize=10, loc="lower right")
    save(fig, "A1_learning_curves",
         "Early stopping: patience 3 on validation macro-F1, at most 20 epochs. "
         "Training loss includes the L1 penalty (lambda 1e-6), so it sits above the validation loss; read its trend, not its level.")


# ============================================================
# 2. Confusion matrices
# ============================================================
def confusion_matrices():
    fig, axes = plt.subplots(2, 3, figsize=(15, 10.2))
    fig.subplots_adjust(left=.13, right=.97, top=.84, bottom=.08, hspace=.42, wspace=.55)
    header(fig, "Where each model makes its mistakes (test set, 1,534 pairs)",
           "Rows are the true class, columns the prediction. Each cell shows the count and the percentage of its row.")
    cmap = LinearSegmentedColormap.from_list("inkblue", ["#F3F7F9", "#BFDAE5", "#75A8C0", "#28698B", "#123F5C"])
    labels = ["Not informative", "Informative"]
    for ax, m in zip(axes.flat, MODELS):
        cm = pd.read_csv(CMP / "confusion_matrices" / f"{m}.csv", index_col=0).values
        ratio = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(ratio, vmin=0, vmax=1, cmap=cmap)
        for (i, j), v in np.ndenumerate(cm):
            col = "white" if ratio[i, j] > .56 else INK
            ax.text(j, i - .1, f"{v}", ha="center", va="center", color=col, fontsize=17, fontweight="bold")
            ax.text(j, i + .2, f"{ratio[i, j]:.1%}", ha="center", va="center", color=col, fontsize=11)
        ax.set_xticks([0, 1], labels)
        ax.set_yticks([0, 1], labels)
        ax.set_xlabel("Predicted")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        seed = "" if m == "majority" else f"   seed {median.loc[m, 'seed']}"
        ax.set_title(NAME[m] + seed, fontsize=14, fontweight="bold", color=COLOR[m], loc="left")
    axes[0, 0].set_ylabel("True")
    axes[1, 0].set_ylabel("True")
    save(fig, "A2_confusion_matrices",
         "Each panel uses the seed with the median validation macro-F1 for that model, chosen before looking at test results.")


# ============================================================
# 3. Main comparison: macro-F1 and accuracy
# ============================================================
def main_comparison():
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.8))
    fig.subplots_adjust(left=.06, right=.98, top=.78, bottom=.2, wspace=.18)
    header(fig, "Fusion beats either modality alone",
           "Test-set mean over seeds 0, 1 and 2; error bars show ± one standard deviation. Majority is a single deterministic run.")
    x = np.arange(len(MODELS))
    for ax, metric, title in [(axes[0], "test_macro_f1", "Macro-F1"), (axes[1], "test_accuracy", "Accuracy")]:
        mean = summary.loc[MODELS, f"{metric}_mean"].values
        std = summary.loc[MODELS, f"{metric}_std"].fillna(0).values
        ax.bar(x, mean, yerr=std, color=[COLOR[m] for m in MODELS], capsize=5, width=.7,
               error_kw={"ecolor": INK, "lw": 1.2})
        for i, (v, s) in enumerate(zip(mean, std)):
            ax.text(i, v + s + .012, f"{v:.3f}", ha="center", fontsize=11.5, color=INK)
        ax.set_xticks(x, [NAME[m] for m in MODELS], rotation=25, ha="right")
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=15, fontweight="bold", loc="left", color=INK)
        ax.grid(axis="y", color=RULE, lw=.8)
        ax.set_axisbelow(True)
    save(fig, "A3_main_comparison",
         "Majority always predicts 'informative': high accuracy (67%) but macro-F1 of only 0.40, because it never predicts the other class.")


# ============================================================
# 4. Informative-class precision vs recall
# ============================================================
def precision_recall():
    fig, ax = plt.subplots(figsize=(11, 7.6))
    fig.subplots_adjust(left=.1, right=.96, top=.82, bottom=.12)
    header(fig, "Informative class: precision vs recall",
           "Mean over seeds; crosshairs show ± one standard deviation. Up and right is better.")
    for m in MODELS:
        p, r = summary.loc[m, "informative_precision_mean"], summary.loc[m, "informative_recall_mean"]
        ps = summary.loc[m, "informative_precision_std"] if m != "majority" else 0
        rs = summary.loc[m, "informative_recall_std"] if m != "majority" else 0
        ax.errorbar(r, p, xerr=rs, yerr=ps, fmt="o", ms=11, color=COLOR[m], mec="white", capsize=4, lw=1.4)
        ax.annotate(NAME[m], (r, p), xytext=(9, -14 if m in ("bilstm", "fusion_bilstm") else 7),
                    textcoords="offset points", fontsize=12, color=COLOR[m], fontweight="bold")
    ax.set_xlabel("Recall (share of truly informative tweets that are caught)")
    ax.set_ylabel("Precision (share of 'informative' predictions that are right)")
    ax.set_xlim(.8, 1.02)
    ax.set_ylim(.64, .95)
    ax.grid(color=RULE, lw=.8)
    save(fig, "A4_precision_recall",
         "Majority reaches recall 1.0 only by labelling everything informative; its precision equals the class share (0.67).")


# ============================================================
# 5. Architecture swap: fusion TextCNN vs fusion BiLSTM
# ============================================================
def architecture_swap():
    pair = ["fusion_textcnn", "fusion_bilstm"]
    metrics = [("test_macro_f1", "Test macro-F1"), ("test_accuracy", "Test accuracy"),
               ("val_macro_f1", "Validation macro-F1"), ("trainable_parameters", "Trainable parameters")]
    fig, axes = plt.subplots(1, 4, figsize=(18, 6.4))
    fig.subplots_adjust(left=.05, right=.98, top=.76, bottom=.14, wspace=.38)
    header(fig, "Swapping the fusion model's text encoder: TextCNN → BiLSTM",
           "Image branch, classifier, optimiser and budget are fixed; only the text encoder changes. "
           "Dots are seeds, bars are means.")
    for ax, (col, title) in zip(axes, metrics):
        for i, m in enumerate(pair):
            v = learned[learned.model == m].sort_values("seed")[col].values
            ax.bar(i, v.mean(), color=COLOR[m], alpha=.25, width=.6)
            ax.scatter(np.full(len(v), i) + np.array([-.12, 0, .12])[:len(v)], v, color=COLOR[m], s=55, zorder=3)
            lab = f"{v.mean() / 1e6:.2f}M" if col == "trainable_parameters" else f"{v.mean():.3f}\n±{v.std(ddof=1):.3f}"
            pad = 6e4 if col == "trainable_parameters" else .002
            ax.text(i, v.max() + pad, lab, ha="center", va="bottom", fontsize=11, color=INK)
        ax.set_xticks([0, 1], ["TextCNN", "BiLSTM"])
        ax.set_title(title, fontsize=14, fontweight="bold", loc="left", color=INK)
        if col != "trainable_parameters":
            lo = learned[learned.model.isin(pair)][col].min()
            ax.set_ylim(lo - .03, lo + .06)
        else:
            ax.set_ylim(0, 2.3e6)
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:.1f}M"))
        ax.grid(axis="y", color=RULE, lw=.8)
        ax.set_axisbelow(True)
    save(fig, "A5_architecture_swap",
         "Training time is not compared here: the TextCNN runs were trained on an Apple M1 and the BiLSTM runs on an Apple M5.")


# ============================================================
# 6. Cost vs performance (time compared within each machine only)
# ============================================================
def cost_vs_performance():
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.8), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    fig.subplots_adjust(left=.05, right=.98, top=.76, bottom=.14, wspace=.28)
    header(fig, "What each model costs compared with what it achieves",
           "One dot per run (seeds 0-2). Parameters are comparable across all models; "
           "training time is only compared between runs on the same machine.")

    ax = axes[0]
    for m in LEARNED:
        d = learned[learned.model == m]
        ax.scatter(d.trainable_parameters, d.test_macro_f1, color=COLOR[m], s=70, label=NAME[m], edgecolor="white")
    ax.set_xscale("log")
    ax.set_xlabel("Trainable parameters (log scale)")
    ax.set_ylabel("Test macro-F1")
    ax.set_title("Size (all models)", fontsize=14, fontweight="bold", loc="left", color=INK)
    ax.legend(frameon=False, fontsize=10.5, loc="lower right")
    ax.grid(color=RULE, lw=.8)

    for ax, owner in zip(axes[1:], ["tara", "Artemis"]):
        d = learned[learned.owner == owner]
        for m in [m for m in LEARNED if m in set(d.model)]:
            e = d[d.model == m]
            ax.scatter(e.training_time_s, e.test_macro_f1, color=COLOR[m], s=70, label=NAME[m], edgecolor="white")
            ax.annotate(f"{e.energy_kwh.mean() * 1000:.2f} Wh", (e.training_time_s.mean(), e.test_macro_f1.max()),
                        xytext=(0, 10), textcoords="offset points", ha="center", fontsize=10, color=COLOR[m])
        ax.set_xlabel("Training time (s)")
        ax.set_title(f"Time on {MACHINE[owner]}", fontsize=14, fontweight="bold", loc="left", color=INK)
        ax.legend(frameon=False, fontsize=10.5, loc="lower right")
        ax.grid(color=RULE, lw=.8)
        ax.set_xlim(left=0)
    lo, hi = learned.test_macro_f1.min() - .02, learned.test_macro_f1.max() + .025
    for ax in axes:
        ax.set_ylim(lo, hi)
    save(fig, "A6_cost_vs_performance",
         "Labels give mean CodeCarbon energy per training run in watt-hours. Training time excludes the one-off ResNet18 feature caching.")


# ============================================================
# 7. Six examples where fusion helps or fails
# ============================================================
def pick_examples(k=3):
    """Median-validation runs of textcnn, image and fusion_textcnn, joined on tweet_id/image_id.
    helps = fusion right and BOTH single-modality models wrong; fails = fusion wrong and BOTH right.
    Falls back to 'at least one single model' if a strict group has fewer than k cases.
    Within a group, take the most confident fusion predictions, alternating true classes."""
    keys = ["tweet_id", "image_id"]
    preds = {}
    for m in ["textcnn", "image", "fusion_textcnn"]:
        p = pd.read_csv(run_path(median.loc[m, "run_dir"]) / "test_predictions.csv", dtype={"tweet_id": str, "image_id": str})
        p["conf"] = p[["prob_not_informative", "prob_informative"]].max(axis=1)
        preds[m] = p.set_index(keys)
    j = preds["fusion_textcnn"][["tweet_text", "true_class", "predicted_class", "conf", "correct"]].join(
        preds["textcnn"][["predicted_class", "conf", "correct"]].add_prefix("text_")).join(
        preds["image"][["predicted_class", "conf", "correct"]].add_prefix("image_")).reset_index()

    counts = {"helps (both single wrong)": int((j.correct & ~j.text_correct & ~j.image_correct).sum()),
              "fails (both single right)": int((~j.correct & j.text_correct & j.image_correct).sum())}
    print("example pool sizes:", counts)

    def choose(strict, loose):
        pool = j[strict] if strict.sum() >= k else j[loose]
        pool = pool.sort_values("conf", ascending=False)
        out, classes = [], list(pool.true_class.unique())
        while len(out) < k and len(pool):
            for c in classes:
                rows = pool[pool.true_class == c]
                if len(rows) and len(out) < k:
                    out.append(rows.iloc[0])
                    pool = pool.drop(rows.index[0])
        return out

    helps = choose(j.correct & ~j.text_correct & ~j.image_correct, j.correct & ~(j.text_correct & j.image_correct))
    fails = choose(~j.correct & j.text_correct & j.image_correct, ~j.correct & (j.text_correct | j.image_correct))
    return helps, fails


def clean(text):
    """Undo UTF-8-read-as-cp1252 mojibake in the TSVs, drop URLs and glyphs the font cannot draw."""
    raw = bytearray()
    for ch in text:  # byte by byte: some mojibake bytes (e.g. 0x9d) are undefined in cp1252
        try:
            raw += ch.encode("cp1252")
        except UnicodeEncodeError:
            raw += bytes([ord(ch)]) if ord(ch) < 256 else ch.encode("utf-8")
    text = raw.decode("utf-8", "ignore")
    text = re.sub(r"https?://\S+", "", text)
    text = "".join(ch for ch in text if ord(ch) < 0x10000 and unicodedata.category(ch) not in ("So", "Cc", "Cf", "Co", "Cn"))
    return " ".join(text.split())


def examples():
    helps, fails = pick_examples()
    paths = pd.read_csv(SPLITS / "task_informative_text_img_agreed_lab_test.tsv", sep="\t",
                        dtype={"tweet_id": str, "image_id": str}).set_index("image_id")["image"]
    seeds = ", ".join(f"{NAME[m]} seed {median.loc[m, 'seed']}" for m in ["textcnn", "image", "fusion_textcnn"])
    fig = plt.figure(figsize=(18, 10.5))
    header(fig, "Six test examples where fusion helps or fails",
           f"Median-validation runs: {seeds}. Green = correct, brown = wrong; percentages are the model's confidence in its prediction.")
    short = {"informative": "Informative", "not_informative": "Not informative"}
    for row, (group, cases) in enumerate([("Fusion helps", helps), ("Fusion fails", fails)]):
        y0 = .875 - row * .43
        fig.text(.03, y0, group, fontsize=16, fontweight="bold", color=TEAL if row == 0 else RUST, va="top")
        for col, r in enumerate(cases):
            x = .03 + col * .325
            ax = fig.add_axes([x, y0 - .37, .12, .32])
            img = IMAGES / paths[r.image_id]
            ax.imshow(plt.imread(img))
            ax.set_anchor("N")
            ax.set_axis_off()
            tx = x + .13
            text = textwrap.fill(clean(r.tweet_text), 30)
            text = "\n".join(text.split("\n")[:6])
            fig.text(tx, y0 - .03, text, fontsize=10, color=SUB, va="top", style="italic")
            fig.text(tx, y0 - .215, f"True: {short[r.true_class]}", fontsize=11, color=INK, fontweight="bold", va="top")
            for i, (lab, pre) in enumerate([("Text", "text_"), ("Image", "image_"), ("Fusion", "")]):
                ok = r[f"{pre}correct"]
                fig.text(tx, y0 - .255 - i * .036,
                         f"{lab}: {short[r[f'{pre}predicted_class']]} ({r[f'{pre}conf']:.0%})",
                         fontsize=11, color=TEAL if ok else RUST, fontweight="bold" if lab == "Fusion" else "normal", va="top")
    save(fig, "A7_fusion_examples",
         "Helps: fusion correct while both text-only and image-only are wrong. Fails: fusion wrong while both are correct. "
         "Images: QCRI CrisisMMD v2.0.")


# ============================================================
# 8. Published baseline (Ofli et al., 2020) - accuracy only
# ============================================================
def published():
    ours = [("textcnn", "Text CNN"), ("image", "Image"), ("fusion_textcnn", "Text + image fusion")]
    paper = [80.8, 83.3, 84.4]
    fig, ax = plt.subplots(figsize=(13, 7))
    fig.subplots_adjust(left=.08, right=.97, top=.78, bottom=.16)
    header(fig, "Our test accuracy alongside Ofli et al. (2020)",
           "Literature values are copied from the brief and are not our runs. Ours: mean ± std over seeds 0-2.")
    x = np.arange(3)
    w = .36
    ax.bar(x - w / 2, paper, w, color="white", edgecolor=SUB, hatch="//", label="Ofli et al. 2020 (literature)")
    m = [summary.loc[k, "test_accuracy_mean"] * 100 for k, _ in ours]
    s = [summary.loc[k, "test_accuracy_std"] * 100 for k, _ in ours]
    ax.bar(x + w / 2, m, w, yerr=s, color=[COLOR[k] for k, _ in ours], capsize=5, label="Ours", error_kw={"ecolor": INK})
    for i in range(3):
        ax.text(x[i] - w / 2, paper[i] + .4, f"{paper[i]:.1f}%", ha="center", fontsize=11.5, color=SUB)
        ax.text(x[i] + w / 2, m[i] + s[i] + .4, f"{m[i]:.1f}%", ha="center", fontsize=11.5, color=INK, fontweight="bold")
    ax.set_xticks(x, [n for _, n in ours])
    ax.set_ylim(70, 92)
    ax.set_ylabel("Test accuracy (%)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", color=RULE, lw=.8)
    ax.set_axisbelow(True)
    save(fig, "A8_published_baseline",
         "Setups differ: they use pretrained word vectors and a VGG16 image model; we learn 128-d embeddings from scratch\n"
         "and use frozen ResNet18 features. Y-axis starts at 70%.")


if __name__ == "__main__":
    learning_curves()
    confusion_matrices()
    main_comparison()
    precision_recall()
    architecture_swap()
    cost_vs_performance()
    examples()
    published()
