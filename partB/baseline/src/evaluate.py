"""Lock all model choices with validation scores, then evaluate the fixed checkpoints."""

import argparse
import hashlib
import shutil
import statistics
from datetime import datetime, timezone

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from energy import Run, dump, load
from model import MODELS, from_checkpoint
from prepare import LABELS, RESULTS
from train import Data, predict, save_predictions, seed_all


def choose():
    selection = RESULTS / "selection.json"
    if selection.exists():
        return load(selection)
    with Run(
        RESULTS, "artefacts", "final", "validation-model-selection", model="all", cache_used=True
    ) as run:
        medians, means = {}, {}
        for model in MODELS:
            records = [load(RESULTS / "runs" / f"{model}-s{s}" / "metrics.json") for s in (0, 1, 2)]
            ordered = sorted(records, key=lambda m: (m["best_val_macro_f1"], m["seed"]))
            medians[model] = ordered[1]["seed"]
            means[model] = statistics.mean(m["best_val_macro_f1"] for m in records)
        winner = max(MODELS, key=lambda name: means[name])
        result = dict(
            locked_utc=datetime.now(timezone.utc).isoformat(),
            run_id=run.id,
            validation_mean_macro_f1=means,
            median_validation_seeds=medians,
            winner=winner,
            selected_seed=medians[winner],
            paired_error_analysis_seed=medians["fusion"],
            rule="highest mean validation macro-F1; within each configuration median validation macro-F1 seed",
        )
        output = RESULTS / "selected"
        output.mkdir(exist_ok=True)
        shutil.copyfile(
            RESULTS / "runs" / f"{winner}-s{medians[winner]}" / "model.pt", output / "model.pt"
        )
        result["checkpoint_sha256"] = hashlib.sha256((output / "model.pt").read_bytes()).hexdigest()
        dump(selection, result)
    print("Validation lock:", result["winner"], result["selected_seed"], "medians", medians, flush=True)
    return result


def evaluate(device):
    if not (RESULTS / "selection.json").is_file():
        raise RuntimeError("Lock model choices with the select command before testing")
    selected = load(RESULTS / "selection.json")
    for name in MODELS:
        for seed in (0, 1, 2):
            dest = RESULTS / "runs" / f"{name}-s{seed}"
            if (dest / "test.json").is_file():
                continue
            with Run(
                RESULTS,
                "evaluation",
                "final",
                f"evaluate-{name}-s{seed}",
                model=name,
                seed=seed,
                device=device,
                examples=955,
                fraction=1,
                batch_size=128,
                cache_used=True,
                validation_lock=selected["locked_utc"],
            ) as run:
                seed_all(seed)
                data = Data()
                model, ck = from_checkpoint(dest / "model.pt", device)
                if ck["manifest_sha256"] != data.fingerprint or ck["vocab"] != data.vocab:
                    raise ValueError("Checkpoint/data mismatch")
                rows = data.rows["test"]
                run.phase("variable")
                logits = predict(model, data.encode(rows, device))
                probs = logits.softmax(1).numpy()
                if (
                    probs.shape != (len(rows), 5)
                    or not np.isfinite(probs).all()
                    or not np.allclose(probs.sum(1), 1)
                ):
                    raise ValueError("Invalid probabilities")
                true = np.array([LABELS.index(r["label"]) for r in rows])
                pred = probs.argmax(1)
                labels = list(range(5))
                cm = confusion_matrix(true, pred, labels=labels)
                report = classification_report(
                    true, pred, labels=labels, target_names=LABELS, output_dict=True, zero_division=0
                )
                result = dict(
                    model=name,
                    seed=seed,
                    run_id=run.id,
                    accuracy=accuracy_score(true, pred),
                    macro_f1=f1_score(true, pred, labels=labels, average="macro", zero_division=0),
                    weighted_f1=f1_score(true, pred, labels=labels, average="weighted", zero_division=0),
                    per_class={c: report[c] for c in LABELS},
                    confusion_counts=cm.tolist(),
                    rare_tp=int(cm[0, 0]),
                    rare_fp=int(cm[:, 0].sum() - cm[0, 0]),
                    rare_n=int(cm[0].sum()),
                )
                run.meta.update(
                    validation_macro_f1=ck["validation_macro_f1"],
                    test_macro_f1=result["macro_f1"],
                    selected_epoch=ck["best_epoch"],
                )
                save_predictions(dest / "test_predictions.csv", rows, probs)
            dump(dest / "test.json", result)
    print("All 12 fixed checkpoints evaluated.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["select", "test"])
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()
    if args.command == "select":
        choose()
    else:
        evaluate(args.device)
