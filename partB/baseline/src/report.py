"""Export scientific figures, per-run/per-class tables, paired cases and a video card."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from cases import pairs
from energy import Run, dump, load
from model import MODELS
from prepare import LABELS, RESULTS, ROOT

NAMES = {"text": "Text only", "image": "Image only", "fusion": "Fusion", "weighted": "Weighted fusion"}
COLORS = ["#64748b", "#00758f", "#4258a3", "#17734c"]
CLASS_NAMES = [
    "Affected people",
    "Infrastructure",
    "Rescue / donation",
    "Other relevant",
    "Non-humanitarian",
]
CLASS_WRAP = [
    "Affected\npeople",
    "Infra-\nstructure",
    "Rescue /\ndonation",
    "Other\nrelevant",
    "Non-\nhumanitarian",
]
FIG = RESULTS / "figures"
TAB = RESULTS / "tables"
VIDEO = RESULTS / "video"
NOTES = Path(__file__).resolve().parents[1] / "case_notes.json"


def style():
    plt.rcParams.update(
        {
            "font.size": 11,
            "figure.dpi": 120,
            "savefig.dpi": 165,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "font.family": "DejaVu Sans",
        }
    )


def write_table(name, rows):
    pd.DataFrame(rows).to_csv(TAB / name, index=False)


def collect():
    summary = []
    classes = []
    curves = []
    confusion = []
    for m in MODELS:
        for s in (0, 1, 2):
            d = RESULTS / "runs" / f"{m}-s{s}"
            a = load(d / "metrics.json")
            b = load(d / "test.json")
            summary.append(
                dict(
                    model=m,
                    seed=s,
                    training_run_id=a["run_id"],
                    evaluation_run_id=b["run_id"],
                    validation_macro_f1=a["best_val_macro_f1"],
                    selected_epoch=a["best_epoch"],
                    epochs=a["epochs"],
                    trainable_parameters=a["trainable_parameters"],
                    training_s=a["runtime_s"],
                    training_kwh=a["energy_kwh"],
                    accuracy=b["accuracy"],
                    macro_f1=b["macro_f1"],
                    weighted_f1=b["weighted_f1"],
                    rare_tp=b["rare_tp"],
                    rare_fp=b["rare_fp"],
                    rare_n=b["rare_n"],
                    rare_f1=b["per_class"][LABELS[0]]["f1-score"],
                )
            )
            for c, v in b["per_class"].items():
                classes.append(
                    dict(
                        model=m,
                        seed=s,
                        label=c,
                        precision=v["precision"],
                        recall=v["recall"],
                        f1=v["f1-score"],
                        support=int(v["support"]),
                    )
                )
            for row in a["history"]:
                curves.append(dict(model=m, seed=s, **row))
            for i, r in enumerate(b["confusion_counts"]):
                for j, val in enumerate(r):
                    confusion.append(
                        dict(model=m, seed=s, true=LABELS[i], predicted=LABELS[j], count=val)
                    )
    return tuple(pd.DataFrame(rows) for rows in [summary, classes, curves, confusion])


def summary_tables(runs, classes, curves, cm, sel):
    for df, n in [
        (runs, "runs"),
        (classes, "per_class"),
        (curves, "learning_curves"),
        (cm, "confusion_counts"),
    ]:
        df.to_csv(TAB / f"{n}.csv", index=False)
    bars = []
    for m in MODELS:
        sub = runs[runs.model == m]
        rec = {"model": m, "seeds": 3}
        for k in (
            "validation_macro_f1",
            "macro_f1",
            "weighted_f1",
            "accuracy",
            "training_s",
            "training_kwh",
        ):
            rec[k + "_mean"] = sub[k].mean()
            rec[k + "_sd"] = sub[k].std(ddof=1)
        bars.append(rec)
    stat = pd.DataFrame(bars).set_index("model")
    stat.to_csv(TAB / "model_summary.csv")
    per = classes.groupby(["model", "label"], sort=False).agg(
        precision_mean=("precision", "mean"),
        precision_sd=("precision", "std"),
        recall_mean=("recall", "mean"),
        recall_sd=("recall", "std"),
        f1_mean=("f1", "mean"),
        f1_sd=("f1", "std"),
        support=("support", "first"),
    )
    per.to_csv(TAB / "per_class_summary.csv")
    ordinary = runs[runs.model == "fusion"].set_index("seed")
    weighted = runs[runs.model == "weighted"].set_index("seed")
    rare = []
    for s in (0, 1, 2):
        b, w = ordinary.loc[s], weighted.loc[s]
        rare.append(
            dict(
                seed=s,
                support=9,
                plain_tp=int(b.rare_tp),
                weighted_tp=int(w.rare_tp),
                delta_tp=int(w.rare_tp - b.rare_tp),
                plain_false_positives=int(b.rare_fp),
                weighted_false_positives=int(w.rare_fp),
                delta_fp=int(w.rare_fp - b.rare_fp),
                plain_f1=b.rare_f1,
                weighted_f1=w.rare_f1,
            )
        )
    write_table("paired_affected.csv", rare)
    refs = {"text": 0.704, "image": 0.768, "fusion": 0.784}
    write_table(
        "literature_accuracy.csv",
        [
            dict(
                model=m,
                published_accuracy=v,
                our_accuracy=stat.loc[m, "accuracy_mean"],
                difference_percentage_points=100 * (stat.loc[m, "accuracy_mean"] - v),
            )
            for m, v in refs.items()
        ],
    )
    return stat, per, rare


def plot_cm(cm, sel):
    for m in MODELS:
        seed = sel["median_validation_seeds"][m]
        sub = (
            cm[(cm.model == m) & (cm.seed == seed)]
            .pivot(index="true", columns="predicted", values="count")
            .reindex(index=LABELS, columns=LABELS)
            .values
        )
        frac = sub / sub.sum(1, keepdims=True)
        fig, ax = plt.subplots(figsize=(6.8, 5.8), layout="constrained")
        ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(
                    j,
                    i,
                    f"{sub[i, j]}\n{frac[i, j]:.0%}",
                    ha="center",
                    va="center",
                    color="white" if frac[i, j] > 0.53 else "#152536",
                    fontsize=10,
                )
        ax.set_xticks(range(5), CLASS_WRAP, fontsize=9)
        ax.set_yticks(range(5), CLASS_NAMES, fontsize=10)
        ax.set(xlabel="Predicted class", ylabel="True class", title=f"{NAMES[m]}  ·  seed {seed}")
        fig.savefig(FIG / f"confusion_{m}.png")
        plt.close(fig)


def plot_curves(curves, runs):
    for field, ylabel, out in [
        ("validation_macro_f1", "Validation macro-F1", "validation_curves"),
        ("train_loss", "Training cross-entropy", "training_loss"),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), layout="constrained", sharex=True, sharey=True)
        for ax, m in zip(axes.flat, MODELS):
            for s, c in enumerate(["#16758a", "#c05c29", "#5559a8"]):
                h = curves[(curves.model == m) & (curves.seed == s)]
                best = int(runs[(runs.model == m) & (runs.seed == s)].selected_epoch.iloc[0])
                ax.plot(h.epoch, h[field], "-o", color=c, markersize=2.5, label=f"Seed {s}")
                ax.scatter(best, h[h.epoch == best][field].iloc[0], marker="D", s=30, color=c)
            ax.set_title(NAMES[m])
            ax.grid(alpha=0.2)
        axes[0, 0].legend(fontsize=8)
        fig.supxlabel(
            "Completed epoch  ·  diamond marks the validation-selected checkpoint", fontsize=10
        )
        fig.supylabel(ylabel, fontsize=10)
        fig.savefig(FIG / f"{out}.png")
        plt.close(fig)


def video_table(stat, rare):
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    ax.axis("off")
    ax.text(
        0.015,
        0.95,
        "Does adding the image help?",
        transform=ax.transAxes,
        fontsize=24,
        weight="bold",
        va="top",
        color="#133041",
    )
    ax.text(
        0.015,
        0.84,
        "955 held-out posts  ·  mean ± sample SD across three seeds",
        transform=ax.transAxes,
        fontsize=14,
        color="#4e6270",
    )
    cols = ["Model", "Macro-F1", "Weighted-F1", "Accuracy"]
    rows = [
        [
            NAMES[m],
            *[
                f"{stat.loc[m, k + '_mean']:.3f} ± {stat.loc[m, k + '_sd']:.3f}"
                for k in ("macro_f1", "weighted_f1", "accuracy")
            ],
        ]
        for m in MODELS
    ]
    table = ax.table(
        cellText=rows,
        colLabels=cols,
        colWidths=[0.27, 0.24, 0.25, 0.24],
        bbox=[0.015, 0.31, 0.97, 0.43],
        cellLoc="left",
        colLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(15)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(
            "#143a4b" if i == 0 else "#e5f2ec" if i == 4 else "#eef3f5" if i % 2 else "white"
        )
        if i == 0:
            cell.set_text_props(color="white", weight="bold")
    ax.text(
        0.015,
        0.19,
        "Affected people correctly identified (out of 9), seeds 0 / 1 / 2",
        fontsize=14,
        weight="bold",
        transform=ax.transAxes,
    )
    t = lambda k: " / ".join(str(x[k]) for x in rare)
    ax.text(
        0.015,
        0.105,
        f"Fusion   {t('plain_tp')}       Weighted fusion   {t('weighted_tp')}",
        fontsize=16,
        transform=ax.transAxes,
    )
    ax.text(
        0.015,
        0.035,
        f"False alarms:   {t('plain_false_positives')}  →  {t('weighted_false_positives')}",
        fontsize=14,
        transform=ax.transAxes,
        color="#405663",
    )
    fig.savefig(VIDEO / "results_table.png")
    plt.close(fig)


def case_outputs():
    seed, pool = pairs()
    notes = load(NOTES)
    records = []
    for note in notes:
        ident = note["image_id"]
        row = pool[ident].copy()
        expected = note["reviewed_predictions"]
        if seed != note["reviewed_seed"] or any(
            row["models"][m]["pred"] != c for m, c in expected.items()
        ):
            raise ValueError(
                f"Different predictions for reviewed case {ident}; regenerate numeric outputs with --metrics-only and review new cases"
            )
        row.update(note)
        row["seed"] = seed
        row["source_image"] = (
            "https://huggingface.co/datasets/QCRI/CrisisMMD/blob/10a5626ba112ab9c50369c473a2062bcf205d708/"
            + row["image"]
        )
        for m, d in row["models"].items():
            row["models"][m] = dict(pred=d["pred"], probabilities=dict(zip(LABELS, d["probs"])))
        records.append(row)
    dump(RESULTS / "error_cases.json", records)
    return records


def summarize(stat, per, runs, records, sel):
    lines = [
        "# CrisisMMD Part B · Five-class humanitarian classification",
        "",
        "On the official 955-pair test set, simple fusion outperformed both single modalities. Class-weighted fusion achieved the highest three-seed mean macro-F1. Its largest class-level gain was for affected individuals.",
        "",
        "## Test performance",
        "",
        "Each cell gives the mean ± sample standard deviation across seeds 0, 1 and 2. Higher is better.",
        "",
        "| Model | Macro-F1 | Weighted-F1 | Accuracy |",
        "|---|---:|---:|---:|",
    ]
    for m in MODELS:
        disp = [
            f"{stat.loc[m, k + '_mean']:.4f} ± {stat.loc[m, k + '_sd']:.4f}"
            for k in ("macro_f1", "weighted_f1", "accuracy")
        ]
        lines.append("| " + " | ".join([NAMES[m]] + disp) + " |")
    dif = stat.loc["fusion", "macro_f1_mean"] - max(
        stat.loc["text", "macro_f1_mean"], stat.loc["image", "macro_f1_mean"]
    )
    lines += [
        "",
        f"Adding text to the stronger single modality (image) raised macro-F1 by {dif:.4f}. The shared image IDs, five-way task and 955-row denominator were identical. The text-only model saw one training example per image–tweet pair, including repeated tweet text when one tweet had multiple images.",
        "",
        "## What changed with weighting",
        "",
        "| Class | Plain fusion F1 | Weighted fusion F1 | Change | Test support |",
        "|---|---:|---:|---:|---:|",
    ]
    for c, display in zip(LABELS, CLASS_NAMES):
        a, b = per.loc[("fusion", c)], per.loc[("weighted", c)]
        lines.append(
            f"| {display} | {a.f1_mean:.4f} | {b.f1_mean:.4f} | {b.f1_mean - a.f1_mean:+.4f} | {int(a.support)} |"
        )
    lines += [
        "",
        "For affected individuals, each cell gives **correct out of nine · F1 · false positives**. A false positive is another class incorrectly labelled as affected people.",
        "",
        "| Model | Seed 0 | Seed 1 | Seed 2 |",
        "|---|---:|---:|---:|",
    ]
    for model in MODELS:
        sub = runs[runs.model == model].sort_values("seed")
        cells = [f"{int(r.rare_tp)}/9 · {r.rare_f1:.3f} · {int(r.rare_fp)}" for r in sub.itertuples()]
        lines.append("| " + " | ".join([NAMES[model]] + cells) + " |")
    lines += [
        "",
        "The weighted model recovered one extra affected-person post in seed 1 and the same number in seeds 0 and 2. False alarms fell in every seed. Infrastructure F1 fell, while rescue/donation F1 rose. A single correct affected-person prediction changes recall by 11.1 percentage points. The three seeds reuse the same nine examples.",
        "",
        "## Four paired errors",
        "",
        f"All comparisons below use seed {sel['paired_error_analysis_seed']}, fixed as the ordinary fusion seed with median validation macro-F1. The scores are model softmax outputs. Full five-class probabilities for all four architectures are in [the case records](error_cases.json).",
        "",
    ]
    for i, r in enumerate(records, 1):
        vals = []
        for m in ["fusion", "weighted"]:
            v = r["models"][m]
            k = v["pred"]
            vals.append(f"{CLASS_NAMES[LABELS.index(k)]} ({v['probabilities'][k]:.3f})")
        lines += [
            f"### {i}. {r['title']}",
            "",
            f"Image ID `{r['image_id']}`. Gold label **{CLASS_NAMES[LABELS.index(r['label'])]}**. Ordinary fusion predicted {vals[0]}. Weighted fusion predicted {vals[1]}.",
            "",
            r["text_cue"] + " " + r["image_cue"],
            "",
            r["reading"] + " [Source image](" + r["source_image"] + ")",
            "",
        ]
    lines += [
        "## Comparison with published accuracy",
        "",
        "| Model | Our test accuracy | Ofli et al. | Difference (percentage points) |",
        "|---|---:|---:|---:|",
    ]
    for m, v in dict(text=0.704, image=0.768, fusion=0.784).items():
        a = stat.loc[m, "accuracy_mean"]
        lines.append(f"| {NAMES[m]} | {a:.2%} | {v:.1%} | {(a - v) * 100:+.2f} |")
    lines += [
        "",
        "The paper used pretrained 300-dimensional word vectors and VGG16. We learned 128-dimensional embeddings from Part B and kept ResNet18 frozen. Its text training column counts 5,263 distinct tweets. This coursework keeps all 6,126 paired training rows for every architecture. These differences limit attribution of accuracy differences to any one component. [Ofli et al., Tables 1 and 3](https://arxiv.org/abs/2004.11838)",
        "",
        "## Checkpoint and supporting evidence",
        "",
        f"Configuration selection used mean validation macro-F1. The selected checkpoint is **{NAMES[sel['winner']]}, seed {sel['selected_seed']}**. Confusion matrices use the median validation seed for each configuration. All seeds contributed to reported test means. [Validation selection](selection.json) · [Per-class precision, recall, F1 and support](tables/per_class.csv) · [Individual test and training runs](tables/runs.csv) · [Environmental impact](ENVIRONMENT.md).",
    ]
    lines.extend(
        [
            "",
            "Confusion matrices with counts and row percentages. "
            + " · ".join(
                f"[{NAMES[m]}, seed {sel['median_validation_seeds'][m]}](figures/confusion_{m}.png)"
                for m in MODELS
            )
            + ".",
        ]
    )
    (RESULTS / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def video_case(r):
    with Image.open(ROOT / r["image"]) as photo:
        fig = plt.figure(figsize=(12.8, 7.2))
        fig.text(
            0.055,
            0.92,
            "One affected-person post recovered",
            fontsize=24,
            weight="bold",
            color="#173c49",
        )
        ax = fig.add_axes([0.045, 0.19, 0.40, 0.64])
        ax.imshow(photo.convert("RGB"))
        ax.axis("off")
        fig.text(0.46, 0.78, "Hurricane Harvey  ·  seed 1", fontsize=15, color="#50646c")
        fig.text(
            0.46,
            0.68,
            "The post describes the rescue of a family\nand its ten-day-old baby.",
            fontsize=18,
            va="top",
        )
        f = r["models"]["fusion"]
        w = r["models"]["weighted"]
        fig.text(0.46, 0.46, "Ordinary fusion", fontsize=14, color="#4c6271")
        fig.text(
            0.46,
            0.39,
            f"{CLASS_NAMES[LABELS.index(f['pred'])]}  ({f['probabilities'][f['pred']]:.3f})",
            fontsize=18,
        )
        fig.text(0.46, 0.27, "Weighted fusion", fontsize=14, color="#4c6271")
        fig.text(
            0.46,
            0.20,
            f"{CLASS_NAMES[LABELS.index(w['pred'])]}  ({w['probabilities'][w['pred']]:.3f})",
            fontsize=18,
            weight="bold",
            color="#176749",
        )
        fig.text(
            0.055,
            0.055,
            "CrisisMMD 2.0  ·  image "
            + r["image_id"]
            + "  ·  photo credited in the source post to Noelle Mills",
            fontsize=10,
            color="#43565f",
        )
        fig.savefig(VIDEO / "paired_example.png")
        plt.close(fig)


def main(metrics_only=False):
    for d in (FIG, TAB, VIDEO):
        d.mkdir(parents=True, exist_ok=True)
    with Run(
        RESULTS,
        "artefacts",
        "final",
        "figures-and-case-report",
        model="all",
        examples=955,
        fraction=1,
        cache_used=True,
    ):
        style()
        sel = load(RESULTS / "selection.json")
        runs, classes, curves, cm = collect()
        stat, per, rare = summary_tables(runs, classes, curves, cm, sel)
        plot_cm(cm, sel)
        plot_curves(curves, runs)
        video_table(stat, rare)
        if metrics_only:
            return
        records = case_outputs()
        summarize(stat, per, runs, records, sel)
        video_case(records[0])
        (VIDEO / "narration.md").write_text(
            """# Part B video notes

**Slide 1 · Results table, approximately 30 seconds**

We assigned each disaster post to one of five humanitarian categories. To isolate each input, we compared the same training and test pairs with text alone, image alone and both together. Across three seeds, image-only macro-F1 was 0.595. Simple fusion raised that to 0.714. With the same architecture, class-weighted loss raised it again to 0.739. The largest improvement was for affected people. Infrastructure F1 fell slightly.

**Slide 2 · Paired example, approximately 25 seconds**

There were only nine affected-person examples in the test set. At seed one, weighting raised the number correctly identified from four to five and reduced false alarms from nine to four. Here the caption describes a ten-day-old baby whose family was rescued after Harvey. Ordinary fusion labelled the post non-humanitarian. Weighted fusion recovered its affected-person label. One post moves recall by eleven percentage points, so we show the counts for every seed.

**Visuals** Use `results_table.png` followed by `paired_example.png`. The individual example uses seed 1 for both fusion models. The submitted checkpoint uses seed 2, selected on validation data. Credit the dataset and the photographer as printed on the slide.
""",
            encoding="utf-8",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--metrics-only",
        action="store_true",
        help="Recreate numeric results without original photographs or reviewed case notes",
    )
    main(parser.parse_args().metrics_only)
