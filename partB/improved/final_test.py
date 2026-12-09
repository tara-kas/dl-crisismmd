"""Freeze the complete validation-selected suite, then call the unmodified coursework evaluator."""

import argparse
import csv
import fcntl
import hashlib
import math
import os
import shutil
import statistics
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from study import SEEDS, atomic_csv

NAMES = {"B1": "text", "B2": "image", "B3": "fusion", "B4": "weighted"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--suite", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    base, suite, out = [v.resolve() for v in (args.base, args.suite, args.out)]
    if out.is_relative_to(base) or out.is_relative_to(suite):
        raise ValueError("Write the final evaluation to a separate output directory")
    os.chdir(base)
    sys.path.insert(0, str(base / "src"))
    import evaluate
    from energy import load, dump
    from prepare import LABELS

    audit = load(suite / "verification.json")
    with (suite / "checkpoint_hashes.csv").open() as f:
        inputs = {(r["model"], int(r["seed"])): r for r in csv.DictReader(f)}
    with (suite / "by_seed.csv").open() as f:
        val = {(r["rule"], int(r["seed"])): float(r["macro_f1"]) for r in csv.DictReader(f)}
    assert set(inputs) == set(val) == {(key, seed) for key in NAMES for seed in SEEDS}
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        hashes = {}
        for (key, seed), rec in inputs.items():
            source = suite / "models" / rec["file"]
            if sha(source) != rec["sha256"]:
                raise ValueError(f"Checkpoint differs from validation audit: {source}")
            target = out / "runs" / f"{NAMES[key]}-s{seed}"
            target.mkdir(parents=True, exist_ok=True)
            pt = target / "model.pt"
            if pt.exists():
                if sha(pt) != rec["sha256"]:
                    raise ValueError(f"Different checkpoint at {pt}")
            else:
                try:
                    os.link(source, pt)
                except OSError:
                    shutil.copyfile(source, pt)
            hashes[f"{key}-s{seed}"] = rec["sha256"]
            dump(target / "metrics.json", {"best_val_macro_f1": val[key, seed], "seed": seed})
        evaluate.RESULTS = out
        choice = evaluate.choose()
        if choice["checkpoint_sha256"] != audit["selected_checkpoint_hash"] or choice["winner"] != "weighted":
            raise ValueError("Final selection differs from validation-only selection")
        freeze_file = out / "locked_checkpoints.json"
        freeze = dict(locked_utc=choice["locked_utc"], checkpoints=hashes, decision_source="official validation split")
        if freeze_file.exists() and load(freeze_file) != freeze:
            raise ValueError("The final test run is already bound to different inputs")
        dump(freeze_file, freeze)
        for name in NAMES.values():
            for seed in SEEDS:
                d = out / "runs" / f"{name}-s{seed}"
                if (d / "test.json").exists() and not (d / "test_predictions.csv").is_file():
                    raise ValueError(f"Incomplete recorded evaluation at {d}")
        evaluate.evaluate(args.device)

        rows, aggregates, classes = [], [], []
        for key, name in NAMES.items():
            vals = []
            for seed in SEEDS:
                tag = f"{name}-s{seed}"
                before = load(base / "results" / "runs" / tag / "test.json")
                after = load(out / "runs" / tag / "test.json")
                r = dict(model=key, seed=seed)
                for group, record in (("original", before), ("updated", after)):
                    assert record["rare_n"] == 9 and sum(map(sum, record["confusion_counts"])) == 955
                    for metric in ("macro_f1", "weighted_f1", "accuracy", "rare_tp", "rare_fp"):
                        r[group + "_" + metric] = record[metric]
                    r[group + "_affected_f1"] = record["per_class"][LABELS[0]]["f1-score"]
                    r[group + "_infrastructure_precision"] = record["per_class"][LABELS[1]]["precision"]
                    for label in LABELS:
                        classes.append(dict(model=key, seed=seed, version=group, label=label, **record["per_class"][label]))
                vals.append(r)
                rows.append(r)
            summary = dict(model=key, seeds=len(vals))
            for metric in ("macro_f1", "affected_f1", "infrastructure_precision", "weighted_f1", "accuracy"):
                for group in ("original", "updated"):
                    values = [v[group + "_" + metric] for v in vals]
                    summary[group + "_" + metric] = statistics.mean(values)
                    summary[group + "_" + metric + "_sd"] = statistics.stdev(values)
                summary["delta_" + metric] = summary["updated_" + metric] - summary["original_" + metric]
            if key == "B2" and abs(summary["delta_macro_f1"]) > 1e-12:
                raise ValueError("Reused image-only reference differs")
            aggregates.append(summary)
        atomic_csv(out / "comparison.csv", aggregates)
        atomic_csv(out / "by_seed.csv", rows)
        atomic_csv(out / "per_class.csv", classes)
        print("Frozen official test comparison", flush=True)
        for a in aggregates:
            print(a["model"], f'{a["original_macro_f1"]:.4f} -> {a["updated_macro_f1"]:.4f}', flush=True)


if __name__ == "__main__":
    main()
