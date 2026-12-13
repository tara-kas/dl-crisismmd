import argparse
import json

import numpy as np
import pandas as pd
import torch

from data import ROOT, load_split
from features import load_features
from train import forward_batch

from evaluate import (
    load_checkpoint,
    make_test_loader,
    compute_metrics,
    print_metrics
)


# ============================================================
# Configuration
# ============================================================

EXPERIMENT_DIRS = [
    ROOT / "partA" / "experiments" / "Artemis",
    ROOT / "partA" / "experiments" / "tara"
]

OUTPUT_DIR = ROOT / "partA" / "experiments" / "comparison"

MODELS = [
    "textcnn",
    "bilstm",
    "image",
    "fusion_textcnn",
    "fusion_bilstm"
]

SEEDS = [0, 1, 2]

CLASS_NAMES = {
    0: "not_informative",
    1: "informative"
}


# ============================================================
# 1. Find all completed final training runs
# ============================================================

def find_runs(overrides=None):

    overrides = overrides or {}
    candidates = {}

    for experiment_dir in EXPERIMENT_DIRS:

        log_path = experiment_dir / "experiment_log.csv"

        if not log_path.exists():
            raise FileNotFoundError(log_path)

        log = pd.read_csv(log_path)

        # Exclude debugging, exploratory and failed runs
        log = log[
            (log["run_type"] == "final") &
            (log["stage"] == "final_training") &
            (log["status"] == "completed")
        ]

        for _, row in log.iterrows():

            model = row["model"]
            seed = int(row["seed"])

            if model not in MODELS or seed not in SEEDS:
                continue

            run_dir = experiment_dir / str(row["exp_id"])

            if not (run_dir / "best.pt").exists():
                print(f"Missing checkpoint: {run_dir}")
                continue

            key = (model, seed)

            candidates.setdefault(key, []).append({
                "model": model,
                "seed": seed,
                "run_dir": run_dir,
                "log": row.to_dict()
            })

    selected_runs = []

    for model in MODELS:
        for seed in SEEDS:

            key = (model, seed)
            runs = candidates.get(key, [])

            # Allow manual selection if explicitly provided
            if key in overrides:
                runs = [
                    r for r in runs
                    if r["run_dir"].name == overrides[key]
                ]

            if len(runs) == 0:
                raise RuntimeError(
                    f"No final run found for {model}, seed {seed}"
                )

            # For TextCNN, automatically select the latest run
            if model == "textcnn" and len(runs) > 1:

                runs.sort(
                    key=lambda r: r["run_dir"].name,
                    reverse=True
                )

                print(f"\nMultiple TextCNN runs for seed {seed}")
                print(f"  Selected: {runs[0]['run_dir'].name}")

                for old_run in runs[1:]:
                    print(f"  Ignored:  {old_run['run_dir'].name}")

                runs = [runs[0]]

            # For other models, unexpected duplicates raise an error
            if len(runs) > 1:

                print(f"\nMultiple final runs: {model}, seed {seed}")

                for r in runs:
                    print(f"  {r['run_dir'].name}")

                raise RuntimeError(
                    "Choose the intended run using --select "
                    "before evaluating the test set."
                )

            selected_runs.append(runs[0])

    return selected_runs


# ============================================================
# 2. Read training metadata
# ============================================================

def read_training_summary(run_dir):

    summary_path = run_dir / "summary.csv"

    if not summary_path.exists():
        raise FileNotFoundError(summary_path)

    summary = pd.read_csv(summary_path)

    return summary.iloc[0].to_dict()


# ============================================================
# 3. Choose median validation runs
# ============================================================

def select_median_runs(runs):

    selected = {}

    for model in MODELS:

        model_runs = [
            r for r in runs
            if r["model"] == model
        ]

        # Sort using validation performance only
        model_runs.sort(
            key=lambda r: (
                r["training_summary"]["val_macro_f1"],
                r["seed"]
            )
        )

        median_run = model_runs[len(model_runs) // 2]

        selected[model] = median_run["run_dir"].name

    return selected


# ============================================================
# 4. Generate predictions and probabilities
# ============================================================

@torch.no_grad()
def predict_with_probabilities(
    model,
    loader,
    modality,
    device
):

    model.eval()

    y_true = []
    y_pred = []
    probabilities = []

    for text, images, labels in loader:

        logits = forward_batch(
            model,
            text,
            images,
            modality,
            device
        )

        probs = torch.softmax(logits, dim=1)

        predictions = probs.argmax(dim=1)

        y_true.extend(labels.cpu().tolist())
        y_pred.extend(predictions.cpu().tolist())

        probabilities.extend(
            probs.cpu().numpy()
        )

    return (
        np.array(y_true),
        np.array(y_pred),
        np.array(probabilities)
    )


# ============================================================
# 5. Save per-example predictions
# ============================================================

def save_predictions(
    df,
    y_true,
    y_pred,
    probabilities,
    output_path
):

    predictions = df[
        ["tweet_id", "image_id", "tweet_text"]
    ].copy()

    predictions["true_label"] = y_true
    predictions["predicted_label"] = y_pred

    predictions["true_class"] = (
        predictions["true_label"].map(CLASS_NAMES)
    )

    predictions["predicted_class"] = (
        predictions["predicted_label"].map(CLASS_NAMES)
    )

    predictions["prob_not_informative"] = (
        probabilities[:, 0]
    )

    predictions["prob_informative"] = (
        probabilities[:, 1]
    )

    predictions["correct"] = y_true == y_pred

    predictions.to_csv(output_path, index=False)


# ============================================================
# 6. Convert evaluation metrics into one CSV row
# ============================================================

def flatten_metrics(metrics):

    informative = metrics["per_class"]["informative"]

    not_informative = (
        metrics["per_class"]["not_informative"]
    )

    cm = metrics["confusion_matrix"]

    return {
        "n_test_examples": metrics["n_examples"],

        "test_macro_f1": metrics["test_macro_f1"],
        "test_accuracy": metrics["test_accuracy"],

        "informative_precision": informative["precision"],
        "informative_recall": informative["recall"],
        "informative_f1": informative["f1"],

        "not_informative_precision": (
            not_informative["precision"]
        ),
        "not_informative_recall": (
            not_informative["recall"]
        ),
        "not_informative_f1": not_informative["f1"],

        "tn": cm[0][0],
        "fp": cm[0][1],
        "fn": cm[1][0],
        "tp": cm[1][1]
    }


# ============================================================
# 7. Evaluate an individual trained model
# ============================================================

def evaluate_model(run, feats, device, median_runs):

    run_dir = run["run_dir"]
    training = run["training_summary"]
    log = run["log"]

    print(f"\nEvaluating {run_dir.name}")

    model, ckpt = load_checkpoint(
        run_dir / "best.pt",
        device
    )

    # Verify that the checkpoint matches the experiment log
    if ckpt["model_name"] != run["model"]:
        raise ValueError(f"Model mismatch: {run_dir}")

    if int(ckpt["seed"]) != run["seed"]:
        raise ValueError(f"Seed mismatch: {run_dir}")

    if not np.isclose(
        ckpt["val_macro_f1"],
        training["val_macro_f1"]
    ):
        raise ValueError(
            f"Validation score mismatch: {run_dir}"
        )

    loader, df = make_test_loader(
        ckpt["vocab"],
        feats
    )

    if len(df) == 0:
        raise ValueError("Test dataset is empty")

    y_true, y_pred, probabilities = (
        predict_with_probabilities(
            model,
            loader,
            ckpt["modality"],
            device
        )
    )

    metrics = compute_metrics(y_true, y_pred)

    metrics.update({
        "model": ckpt["model_name"],
        "seed": int(ckpt["seed"]),
        "best_epoch": int(ckpt["best_epoch"]),
        "val_macro_f1": float(ckpt["val_macro_f1"]),
        "run_dir": run_dir.name
    })

    # Save the original evaluation metrics
    with open(run_dir / "test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Save predictions for error analysis
    save_predictions(
        df,
        y_true,
        y_pred,
        probabilities,
        run_dir / "test_predictions.csv"
    )

    print_metrics(metrics)

    is_median = (
        median_runs[run["model"]] == run_dir.name
    )

    row = {
        "model": run["model"],
        "seed": run["seed"],
        "run_dir": str(run_dir.relative_to(ROOT)),
        "best_epoch": ckpt["best_epoch"],
        "epochs_completed": training["epochs_completed"],
        "val_macro_f1": ckpt["val_macro_f1"],

        "trainable_parameters": (
            training["trainable_parameters"]
        ),

        "training_time_s": training["training_time_s"],

        "energy_kwh": log.get("energy_kwh", np.nan),

        "emissions_kg": log.get("emissions_kg", np.nan),

        "runtime_s": log.get("runtime_s", np.nan),

        "training_device": training.get(
            "device", log.get("device", "")
        ),

        "median_validation_run": is_median
    }

    row.update(flatten_metrics(metrics))

    return row


# ============================================================
# 8. Majority-class baseline
# ============================================================

def evaluate_majority_baseline(feats):

    train_df = load_split("train")
    test_df = load_split("test")

    # Same filtering rule as the learned models
    train_df = train_df[
        train_df.image_id.isin(feats)
    ].reset_index(drop=True)

    test_df = test_df[
        test_df.image_id.isin(feats)
    ].reset_index(drop=True)

    if train_df.empty or test_df.empty:
        raise ValueError("Empty train or test split")

    # Determine majority class from training data only
    majority_class = int(
        train_df["y"].mode().iloc[0]
    )

    y_true = test_df["y"].to_numpy(dtype=int)

    y_pred = np.full(
        len(y_true),
        majority_class,
        dtype=int
    )

    # Deterministic one-hot baseline predictions
    probabilities = np.zeros((len(y_true), 2))
    probabilities[:, majority_class] = 1.0

    metrics = compute_metrics(y_true, y_pred)

    metrics["majority_class"] = (
        CLASS_NAMES[majority_class]
    )

    print("\nMajority-class baseline:")
    print(f"Predicting: {CLASS_NAMES[majority_class]}")
    print(f"Macro-F1: {metrics['test_macro_f1']:.4f}")
    print(f"Accuracy: {metrics['test_accuracy']:.4f}")

    with open(
        OUTPUT_DIR / "majority_metrics.json", "w"
    ) as f:
        json.dump(metrics, f, indent=2)

    save_predictions(
        test_df,
        y_true,
        y_pred,
        probabilities,
        OUTPUT_DIR / "majority_predictions.csv"
    )

    row = {
        "model": "majority",
        "seed": np.nan,
        "run_dir": "majority",
        "best_epoch": np.nan,
        "epochs_completed": 0,
        "val_macro_f1": np.nan,
        "trainable_parameters": 0,
        "training_time_s": 0.0,
        "energy_kwh": np.nan,
        "emissions_kg": np.nan,
        "runtime_s": np.nan,
        "training_device": "n/a",
        "median_validation_run": True
    }

    row.update(flatten_metrics(metrics))

    return row


# ============================================================
# 9. Aggregate results across seeds
# ============================================================

def aggregate_results(df):

    columns = [
        "test_macro_f1",
        "test_accuracy",
        "informative_precision",
        "informative_recall",
        "informative_f1",
        "not_informative_precision",
        "not_informative_recall",
        "not_informative_f1",
        "val_macro_f1",
        "best_epoch",
        "trainable_parameters",
        "training_time_s",
        "energy_kwh",
        "emissions_kg",
        "runtime_s"
    ]

    rows = []

    for model in ["majority"] + MODELS:

        group = df[df["model"] == model]

        row = {
            "model": model,
            "n_seeds": group["seed"].nunique(),
            "n_runs": len(group),
            "n_test_examples": group[
                "n_test_examples"
            ].iloc[0]
        }

        for col in columns:

            values = pd.to_numeric(
                group[col],
                errors="coerce"
            )

            row[f"{col}_mean"] = values.mean()

            # Sample standard deviation across seeds
            row[f"{col}_std"] = values.std(ddof=1)

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# 10. Save representative confusion matrices
# ============================================================

def save_confusion_matrices(df):

    matrix_dir = OUTPUT_DIR / "confusion_matrices"
    matrix_dir.mkdir(exist_ok=True)

    selected = df[df["median_validation_run"]]

    for _, row in selected.iterrows():

        matrix = pd.DataFrame(
            [
                [row["tn"], row["fp"]],
                [row["fn"], row["tp"]]
            ],
            index=[
                "true_not_informative",
                "true_informative"
            ],
            columns=[
                "pred_not_informative",
                "pred_informative"
            ]
        ).astype(int)

        matrix.to_csv(
            matrix_dir / f"{row['model']}.csv"
        )


# ============================================================
# 11. Generate a written summary
# ============================================================

def write_summary(summary, individual):

    lines = [
        "PART A: BINARY CLASSIFICATION COMPARISON",
        "=" * 65,
        "",
        "Evaluation methodology",
        "-" * 65,
        "All learned models were evaluated using their best",
        "validation macro-F1 checkpoints.",
        "Results are reported across seeds 0, 1 and 2.",
        "Standard deviations are sample standard deviations.",
        "The majority baseline is deterministic and has no",
        "seed-based standard deviation.",
        "Confusion matrices use the median validation run.",
        "",
        "MODEL RESULTS",
        "=" * 65
    ]

    def format_metric(row, metric):

        mean = row[f"{metric}_mean"]
        std = row[f"{metric}_std"]

        if pd.isna(mean):
            return "Unavailable"

        if pd.isna(std):
            return f"{mean:.4f}"

        return f"{mean:.4f} +/- {std:.4f}"

    for _, row in summary.iterrows():

        lines.extend([
            "",
            row["model"].upper(),
            "-" * 65,

            f"Number of runs: {row['n_runs']}",

            f"Test examples: {row['n_test_examples']}",

            "Test macro-F1: "
            + format_metric(row, "test_macro_f1"),

            "Test accuracy: "
            + format_metric(row, "test_accuracy"),

            "Informative precision: "
            + format_metric(row, "informative_precision"),

            "Informative recall: "
            + format_metric(row, "informative_recall"),

            "Informative F1: "
            + format_metric(row, "informative_f1"),

            "Validation macro-F1: "
            + format_metric(row, "val_macro_f1"),

            "Selected epoch: "
            + format_metric(row, "best_epoch"),

            "Trainable parameters: "
            f"{row['trainable_parameters_mean']:,.0f}",

            "Training time (seconds): "
            + format_metric(row, "training_time_s"),

            "Training energy (kWh): "
            + format_metric(row, "energy_kwh"),

            "Training emissions (kgCO2e): "
            + format_metric(row, "emissions_kg")
        ])

    indexed = summary.set_index("model")

    learned = summary[
        summary["model"] != "majority"
    ]

    best_f1 = learned.loc[
        learned["test_macro_f1_mean"].idxmax()
    ]

    best_accuracy = learned.loc[
        learned["test_accuracy_mean"].idxmax()
    ]

    best_single = indexed.loc[
        ["textcnn", "bilstm", "image"],
        "test_macro_f1_mean"
    ].idxmax()

    best_fusion = indexed.loc[
        ["fusion_textcnn", "fusion_bilstm"],
        "test_macro_f1_mean"
    ].idxmax()

    cnn_fusion_change = (
        indexed.loc["fusion_textcnn", "test_macro_f1_mean"]
        - indexed.loc["textcnn", "test_macro_f1_mean"]
    )

    lstm_fusion_change = (
        indexed.loc["fusion_bilstm", "test_macro_f1_mean"]
        - indexed.loc["bilstm", "test_macro_f1_mean"]
    )

    architecture_change = (
        indexed.loc["fusion_bilstm", "test_macro_f1_mean"]
        - indexed.loc["fusion_textcnn", "test_macro_f1_mean"]
    )

    fusion_vs_single = (
        indexed.loc[best_fusion, "test_macro_f1_mean"]
        - indexed.loc[best_single, "test_macro_f1_mean"]
    )

    baseline_change = (
        best_f1["test_macro_f1_mean"]
        - indexed.loc["majority", "test_macro_f1_mean"]
    )

    lines.extend([
        "",
        "COMPARATIVE ANALYSIS",
        "=" * 65,
        "",
        f"Highest mean test macro-F1: {best_f1['model']} "
        f"({best_f1['test_macro_f1_mean']:.4f}).",

        f"Highest mean test accuracy: {best_accuracy['model']} "
        f"({best_accuracy['test_accuracy_mean']:.4f}).",

        f"Best single-modality model: {best_single}.",

        f"Best fusion model: {best_fusion}.",

        "",
        "Macro-F1 differences (percentage points):",

        f"TextCNN fusion vs TextCNN: "
        f"{100 * cnn_fusion_change:+.2f} pp",

        f"BiLSTM fusion vs BiLSTM: "
        f"{100 * lstm_fusion_change:+.2f} pp",

        f"BiLSTM fusion vs TextCNN fusion: "
        f"{100 * architecture_change:+.2f} pp",

        f"Best fusion vs best single modality: "
        f"{100 * fusion_vs_single:+.2f} pp",

        f"Best learned model vs majority baseline: "
        f"{100 * baseline_change:+.2f} pp",

        "",
        "MEDIAN VALIDATION RUNS",
        "=" * 65
    ])

    median = individual[
        individual["median_validation_run"] &
        (individual["model"] != "majority")
    ]

    for _, row in median.iterrows():

        lines.extend([
            "",
            f"{row['model']}: seed {int(row['seed'])}",
            f"Run: {row['run_dir']}",
            f"Validation macro-F1: {row['val_macro_f1']:.4f}",
            "Confusion matrix (rows=true, columns=predicted):",
            f"[[{int(row['tn'])}, {int(row['fp'])}],",
            f" [{int(row['fn'])}, {int(row['tp'])}]]"
        ])

    lines.extend([
        "",
        "LIMITATIONS",
        "=" * 65,
        "Differences are descriptive, not evidence of",
        "statistical significance.",
        "Test results are for reporting, not model selection.",
        "Energy comparisons depend on hardware and tracking",
        "methods used during training.",
        "Qualitative error analysis must be performed",
        "using the saved per-example predictions."
    ])

    text = "\n".join(lines)

    (OUTPUT_DIR / "written_summary.txt").write_text(
        text,
        encoding="utf-8"
    )

    print("\n" + text)


# ============================================================
# 12. Run the complete comparison
# ============================================================

def run_comparison(runs, median_runs, device):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading cached ResNet18 features...")

    # Load once and reuse for all evaluations
    feats = load_features()

    results = []

    for run in runs:

        row = evaluate_model(
            run,
            feats,
            device,
            median_runs
        )

        results.append(row)

    # Evaluate deterministic baseline
    results.append(
        evaluate_majority_baseline(feats)
    )

    individual = pd.DataFrame(results)

    # Check all models used the same test-set size
    if individual["n_test_examples"].nunique() != 1:
        raise RuntimeError(
            "Models evaluated on different test-set sizes"
        )

    individual.to_csv(
        OUTPUT_DIR / "results_per_run.csv",
        index=False
    )

    summary = aggregate_results(individual)

    summary.to_csv(
        OUTPUT_DIR / "results_summary.csv",
        index=False
    )

    save_confusion_matrices(individual)

    write_summary(summary, individual)

    print("\nResults saved to:")
    print(OUTPUT_DIR)

    return individual, summary


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "mps"],
        default="cpu"
    )

    parser.add_argument(
        "--no-track",
        action="store_true",
        help="Disable evaluation energy tracking for debugging"
    )

    parser.add_argument(
        "--select",
        action="append",
        default=[],
        help="Choose duplicate run: model:seed=exp_id"
    )

    args = parser.parse_args()

    device = torch.device(args.device)

    overrides = {}

    for selection in args.select:

        key, exp_id = selection.split("=", 1)
        model, seed = key.split(":", 1)

        overrides[(model, int(seed))] = exp_id

    # Discover all runs before accessing the test dataset
    runs = find_runs(overrides)

    print("\nSelected training runs:")

    for run in runs:

        run["training_summary"] = read_training_summary(
            run["run_dir"]
        )

        print(
            run["model"],
            run["seed"],
            run["run_dir"].name
        )

    # Select confusion matrices BEFORE test evaluation
    median_runs = select_median_runs(runs)

    print("\nMedian validation runs:")

    for model, run_name in median_runs.items():
        print(f"{model}: {run_name}")

    if args.no_track:

        run_comparison(runs, median_runs, device)

    else:

        from tracking import track_run

        with track_run(
            "eval-comparison",
            part="A",
            task="informativeness",
            stage="evaluation",
            run_type="final",
            model="all-models",
            seed="multiple",
            device=str(device),
            batch_size=64,
            epochs_completed=0,
            data_fraction=1.0,
            cache_used="yes",
            purpose="Final comparison across all Part A models"
        ) as tracking_run:

            individual, summary = run_comparison(
                runs,
                median_runs,
                device
            )

            tracking_run["n_examples"] = int(
                individual["n_test_examples"].sum()
            )

            tracking_run["notes"] = (
                "15 trained checkpoints and one majority baseline"
            )


if __name__ == "__main__":
    main()