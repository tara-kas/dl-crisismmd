"""Complete the four validation comparisons after locking the lexical initialization."""

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from study import SEEDS, aggregate, atomic_csv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--lexical", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = p.parse_args()
    base, lexical, out = (v.resolve() for v in (args.base, args.lexical, args.out))
    if out.is_relative_to(base) or out.is_relative_to(lexical):
        raise ValueError("Use a separate four-model output directory")
    os.chdir(base)
    sys.path.insert(0, str(base / "src"))
    import fcntl
    import torch
    import train
    from energy import Run, dump, load
    from model import from_checkpoint
    from prepare import LABELS
    from weight_trainer import fit, scores

    chosen = load(lexical / "selection.json")
    if chosen["selected_rule"] != "training_text_svd":
        raise RuntimeError("The training-text candidate has not passed the validation gates")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        audit_path = out / "verification.json"
        if audit_path.is_file():
            print("Verified suite already available at", out)
            return
        for seed in SEEDS:
            text_run = fit(out, "text_training_text_svd", [0.0] * 5, seed, args.device,
                           lexical_init=lexical / "lexical_init.pt")
            old = load(base / "results" / "runs" / f"text-s{seed}" / "metrics.json")
            assert old["initial_state_sha256"] == text_run["random_initial_state_sha256"]
            n = min(old["epochs"], text_run["epochs"])
            assert [h["batch_order_sha256"] for h in old["history"][:n]] == [h["batch_order_sha256"] for h in text_run["history"][:n]]

        # A fresh copy of the original release contains only its chosen model.
        # Reproduce image-only controls in a separate directory when necessary.
        image_dirs = []
        for seed in SEEDS:
            image_dir = base / "results" / "runs" / f"image-s{seed}"
            if not (image_dir / "model.pt").exists():
                train.RESULTS = out / "image_reproduction"
                train.train_one("image", seed, args.device)
                image_dir = train.RESULTS / "runs" / f"image-s{seed}"
            image_dirs.append(image_dir)

        by_seed, summary, models, checked_preds = [], [], [], 0
        with Run(out, "evaluation", "verification", "four-model-validation-check", device=args.device,
                 model="four matched models", examples=998, cache_used=True) as meter:
            train.seed_all(0)
            data = train.Data()
            rows = data.rows["dev"]
            values = data.encode(rows, args.device)
            truth = values[2].cpu().numpy()
            for variant, old_name in (("B1", "text"), ("B2", "image"), ("B3", "fusion"), ("B4", "weighted")):
                stats, orig = [], []
                for seed in SEEDS:
                    run_id = f"s{seed}"
                    directory = {"B1":out / "runs" / "text_training_text_svd" / run_id,
                                 "B2":image_dirs[seed],
                                 "B3":lexical / "runs" / "plain_training_text_svd" / run_id,
                                 "B4":lexical / "runs" / "training_text_svd" / run_id}[variant]
                    ckpt = directory / "model.pt"
                    model, info = from_checkpoint(ckpt, args.device)
                    assert info["manifest_sha256"] == data.fingerprint
                    logits = train.predict(model, values)
                    result = scores(truth, logits)
                    assert math.isclose(result["macro_f1"], info["validation_macro_f1"], abs_tol=1e-12)
                    q = out / "predictions" / f"{variant}-s{seed}.csv"
                    train.save_predictions(q, rows, logits.softmax(1))
                    prior = directory / "dev_predictions.csv"
                    if prior.exists():
                        with prior.open() as source, q.open() as target:
                            for a, b in zip(csv.DictReader(source), csv.DictReader(target), strict=True):
                                assert a["image_id"] == b["image_id"] and a["predicted"] == b["predicted"]
                                assert max(abs(float(a["p_"+l])-float(b["p_"+l])) for l in LABELS) < 1e-6
                                checked_preds += 1
                    aff, infra = [result["per_class"][l] for l in LABELS[:2]]
                    item = dict(rule=variant, seed=seed, macro_f1=result["macro_f1"], affected_f1=aff["f1"],
                                infrastructure_precision=infra["precision"], weighted_f1=result["weighted_f1"],
                                accuracy=result["accuracy"], affected_tp=aff["true_positives"],
                                affected_fp=aff["false_positives"], affected_support=aff["support"])
                    stats.append(item)
                    by_seed.append(item)
                    orig.append(load(base / "results" / "runs" / f"{old_name}-s{seed}" / "metrics.json")["best_val_macro_f1"])
                    target = out / "models" / f"{variant}-s{seed}.pt"
                    target.parent.mkdir(exist_ok=True)
                    shutil.copyfile(ckpt, target)
                    models.append(dict(model=variant, seed=seed, file=target.name,
                                       sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
                average = aggregate(stats)
                average.update(original_macro_f1=sum(orig)/len(orig),
                               change_macro_f1=average["macro_f1"] - sum(orig)/len(orig))
                summary.append(average)
            meter.meta["validation_macro_f1"] = summary[-1]["macro_f1"]
        atomic_csv(out / "four_models.csv", summary)
        atomic_csv(out / "by_seed.csv", by_seed)
        atomic_csv(out / "checkpoint_hashes.csv", models)
        with Run(out, "evaluation", "verification", "released-cli-cpu-prediction", device="cpu",
                 model="selected B4", examples=1, cache_used=True):
            chosen_seed = chosen["selected_seed"]
            model_file = out / "models" / f"B4-s{chosen_seed}.pt"
            sample = rows[0]
            result = subprocess.run([sys.executable, str(base / "src" / "predict.py"),
                                     "--checkpoint", str(model_file), "--device", "cpu",
                                     "--image-id", sample["image_id"], "--text", sample["text"]],
                                    capture_output=True, text=True, check=True)
            prediction = json.loads(result.stdout)
            with (out / "predictions" / f"B4-s{chosen_seed}.csv").open() as f:
                expected = next(csv.DictReader(f))
            difference = max(abs(prediction["probabilities"][l]-float(expected["p_"+l])) for l in LABELS)
            assert expected["image_id"] == sample["image_id"] and prediction["label"] == expected["predicted"]
            assert difference < 1e-5
        dump(audit_path, dict(split="dev", rows=len(rows), seed_runs=len(models), seeds=SEEDS,
                              test_evaluation=False, original_cli_example=sample["image_id"],
                              cli_cpu_matches=True, cli_probability_max_error=difference,
                              previously_saved_distributions_checked=checked_preds,
                              selected_checkpoint_hash=chosen["checkpoint_sha256"]))
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
