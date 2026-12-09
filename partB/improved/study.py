"""Compare class weights on the validation split, with the released Part B project as a dependency."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import shutil
import statistics
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

SEEDS = (0, 1, 2)
RULES = {
    "original": [1.0] * 5,
    "square_root": [0.5] * 5,
    "three_quarters": [0.75] * 5,
    "keep_affected": [1.0, 0.5, 0.5, 0.5, 0.5],
    "temper_infrastructure": [1.0, 0.5, 1.0, 1.0, 1.0],
}
SAMPLING_RULES = {"original": [1.0] * 5, "sample_sqrt": [0.0] * 5, "sample_balanced": [0.0] * 5}
SAMPLING_POWERS = {"sample_sqrt": 0.5, "sample_balanced": 1.0}
REFINEMENTS = {
    "standardized_image": (True, 0.0),
    "ema": (False, 0.99),
    "standardized_image_ema": (True, 0.99),
}
METRICS = ("macro_f1", "affected_f1", "infrastructure_precision", "weighted_f1", "accuracy")
PROTOCOL = {
    "fit_split": "train", "selection_split": "dev", "test_evaluation": False, "seeds": list(SEEDS),
    "loss": "(N / (5 * training_count[class])) ** powers[class]",
    "rules": RULES,
    "order": "Run original and square_root first. If square_root passes all gates, stop. Otherwise run the other three fixed rules.",
    "selection": "Require mean macro-F1 above original, mean affected F1 and infrastructure precision at least original. Among eligible rules choose highest mean macro-F1, ties by listed order. Otherwise retain original.",
    "checkpoint": "Within the selected rule take the median seed ranked by validation macro-F1, then seed number.",
}


def atomic_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    temp.replace(path)


def flatten(m):
    v = m["validation"]
    aff = v["per_class"]["affected_individuals"]
    infra = v["per_class"]["infrastructure_and_utility_damage"]
    return dict(rule=m["rule"], seed=m["seed"], macro_f1=v["macro_f1"], affected_f1=aff["f1"],
                infrastructure_precision=infra["precision"], weighted_f1=v["weighted_f1"],
                accuracy=v["accuracy"], affected_tp=aff["true_positives"],
                affected_fp=aff["false_positives"], affected_support=aff["support"],
                infra_tp=infra["true_positives"], infra_fp=infra["false_positives"],
                best_epoch=m["best_epoch"], epochs=m["epochs"], energy_kwh=m["energy_kwh"])


def aggregate(rows):
    stats = {"rule": rows[0]["rule"], "n_seeds": len(rows)}
    for key in METRICS:
        stats[key] = statistics.mean(r[key] for r in rows)
        stats[key + "_sd"] = statistics.stdev(r[key] for r in rows)
    return stats


def eligible(row, control):
    return (row["macro_f1"] > control["macro_f1"]
            and row["affected_f1"] >= control["affected_f1"]
            and row["infrastructure_precision"] >= control["infrastructure_precision"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True, help="Original CrisisMMD_PartB project")
    p.add_argument("--out", type=Path, required=True, help="Independent results directory")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--stage", choices=["weights", "sampling", "refinement", "lexical"], default="weights")
    p.add_argument("--control", type=Path, help="Completed weights-stage directory for a sampling study")
    p.add_argument("--require-replay", action="store_true", help="Require reproduction of the archived CUDA control")
    args = p.parse_args()
    base, out = args.base.resolve(), args.out.resolve()
    controls = args.control.resolve() if args.control is not None else out
    if args.stage != "weights" and (controls == out or not (controls / "original_replay.json").is_file()):
        raise ValueError("Pass the existing weights-stage directory as --control")
    if out == base or out.is_relative_to(base):
        raise ValueError("Use an independent output directory to protect the release")
    os.chdir(base)
    sys.path.insert(0, str(base / "src"))
    from energy import Run, dump, load
    from model import from_checkpoint, model_hash
    from prepare import LABELS
    from weight_trainer import fit

    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = dict(PROTOCOL, labels=LABELS, device=args.device)
        rules = RULES
        if args.stage == "sampling":
            rules = SAMPLING_RULES
            protocol.update(rules=rules, sampling_powers=SAMPLING_POWERS,
                            order="Compare both fixed sampling exponents to the original weighted-loss control.",
                            sampler="Training examples are drawn with replacement using inverse training class frequency to the specified power. Draw 6126 per epoch. Sampler candidates use ordinary cross-entropy.")
        elif args.stage == "refinement":
            rules = {rule: [1.0] * 5 for rule in ("original", *REFINEMENTS)}
            protocol.update(rules=rules, transforms={k: list(v) for k, v in REFINEMENTS.items()},
                            order="Evaluate both single changes. Evaluate their combination only if neither single change passes all three gates.",
                            features="Per-coordinate centering and scaling from the 6126 training image vectors only. Fold into the linear classifier for export.",
                            averaging="EMA of trainable parameters after each Adam step. Validation early stopping uses EMA weights when enabled.",
                            matched_plain="Rerun unweighted fusion with the selected training recipe and the same three seeds if a refinement qualifies.")
        elif args.stage == "lexical":
            rules = {"original": [1.0] * 5, "training_text_svd": [1.0] * 5}
            protocol.update(rules=rules, order="One prespecified warm start from the Part B training tweets.",
                            text="TF-IDF on unique training tweets, truncated SVD of the term-document matrix, 128-D unit vectors scaled by sqrt(128). Train all embeddings afterward.",
                            matched_plain="Run the identical warm start with ordinary cross-entropy for all three seeds.")
        filename = out / "protocol.json"
        if filename.exists() and load(filename) != protocol:
            raise RuntimeError("This output directory belongs to a different protocol")
        dump(filename, protocol)
        lexical_path = None
        if args.stage == "lexical":
            from lexical_init import build
            lexical_path = build(out)
        all_runs, flat, by_rule = {}, [], {}
        control = None
        for rule, powers in rules.items():
            if rule == "three_quarters" and eligible(by_rule["square_root"], control):
                break
            if rule == "standardized_image_ema" and any(eligible(row, control) for row in by_rule.values()):
                break
            sampling_power = SAMPLING_POWERS.get(rule, 0.0)
            standardize, ema_decay = REFINEMENTS.get(rule, (False, 0.0))
            run_root = controls if rule == "original" else out
            runs = [fit(run_root, rule, powers, seed, args.device, sampling_power, standardize, ema_decay,
                        lexical_path if rule == "training_text_svd" else None)
                    for seed in SEEDS]
            all_runs[rule] = runs
            rows = [flatten(m) for m in runs]
            flat += rows
            by_rule[rule] = aggregate(rows)
            if rule == "original":
                control = by_rule[rule]
                with Run(out, "evaluation", "exploratory", "check-original-replay", device=args.device,
                         model="weighted", examples=0, cache_used=True):
                    replay = []
                    for m in runs:
                        tag = f"weighted-s{m['seed']}"
                        old = base / "results" / "runs" / tag
                        ref = load(old / "metrics.json")
                        item = dict(seed=m["seed"], architecture_init=ref["initial_state_sha256"] == m["initial_state_sha256"],
                                    batches=[h["batch_order_sha256"] for h in ref["history"]] == [h["batch_order_sha256"] for h in m["history"]],
                                    best_epoch=ref["best_epoch"] == m["best_epoch"],
                                    best_f1=math.isclose(ref["best_val_macro_f1"], m["validation"]["macro_f1"], abs_tol=1e-12),
                                    same_manifest=ref["manifest_sha256"] == m["manifest_sha256"])
                        old_pt = old / "model.pt"
                        if not old_pt.is_file() and m["seed"] == 2:
                            old_pt = base / "results" / "selected" / "model.pt"
                        if old_pt.is_file():
                            original, _ = from_checkpoint(old_pt, "cpu")
                            item["checkpoint_tensor_match"] = model_hash(original) == m["best_state_sha256"]
                        replay.append(item)
                    dump(out / "original_replay.json", replay)
                    if args.require_replay and not all(
                        v is True for rec in replay for k, v in rec.items() if k != "seed"
                    ):
                        raise ValueError("Control differs from the archived original, see original_replay.json")
            else:
                for old, new in zip(all_runs["original"], runs, strict=True):
                    n = min(len(old["history"]), len(new["history"]))
                    if (old["initial_state_sha256"] != new.get("random_initial_state_sha256", new["initial_state_sha256"])
                            or old["manifest_sha256"] != new["manifest_sha256"]
                            or (not sampling_power and [h["batch_order_sha256"] for h in old["history"][:n]]
                                != [h["batch_order_sha256"] for h in new["history"][:n]])):
                        raise ValueError("Candidate did not use the paired control initialization and batches")
                    if sampling_power and not all(sum(h["drawn_class_counts"]) == new["train_pairs"] for h in new["history"]):
                        raise ValueError("Sampler epoch did not match the control draw budget")
            atomic_csv(out / "by_seed.csv", flat)
            atomic_csv(out / "comparison.csv", list(by_rule.values()))

        acceptable = [name for name, values in by_rule.items() if eligible(values, control)]
        winner = max(acceptable, key=lambda name: by_rule[name]["macro_f1"]) if acceptable else "original"
        chosen = sorted(all_runs[winner], key=lambda m: (m["validation"]["macro_f1"], m["seed"]))[1]
        if (args.stage == "refinement" and winner != "original") or args.stage == "lexical":
            paired_rule = "training_text_svd" if args.stage == "lexical" else winner
            standardize, ema_decay = REFINEMENTS.get(paired_rule, (False, 0.0))
            matched = [fit(out, "plain_" + paired_rule, [0.0] * 5, seed, args.device, 0.0, standardize, ema_decay, lexical_path)
                       for seed in SEEDS]
            for plain, weighted in zip(matched, all_runs[paired_rule], strict=True):
                n = min(len(plain["history"]), len(weighted["history"]))
                assert plain["initial_state_sha256"] == weighted["initial_state_sha256"]
                assert [e["batch_order_sha256"] for e in plain["history"][:n]] == [e["batch_order_sha256"] for e in weighted["history"][:n]]
            matched_rows = [flatten(m) for m in matched]
            atomic_csv(out / "matched_plain_by_seed.csv", matched_rows)
            atomic_csv(out / "matched_plain_comparison.csv", [aggregate(matched_rows), by_rule[paired_rule]])
        selected = out / "selected"
        selected.mkdir(exist_ok=True)
        with Run(out, "evaluation", "exploratory", "validation-selection-and-cpu-reload", device="cpu",
                 model="weighted", seed=chosen["seed"], examples=chosen["dev_pairs"], cache_used=True) as meter:
            from train import Data, predict, seed_all
            from weight_trainer import scores
            run_root = controls if winner == "original" else out
            path = run_root / "runs" / winner / f"s{chosen['seed']}" / "model.pt"
            temp = selected / "model.part"
            shutil.copyfile(path, temp)
            tmp_model, info = from_checkpoint(temp, "cpu")
            if model_hash(tmp_model) != chosen["best_state_sha256"]:
                raise ValueError("Selected model tensor mismatch")
            seed_all(chosen["seed"])
            data = Data()
            dev_rows = data.rows["dev"]
            values = data.encode(dev_rows, "cpu")
            logits = predict(tmp_model, values)
            cpu_score = scores(values[2].numpy(), logits)
            predictions = path.parent / "dev_predictions.csv"
            with predictions.open(encoding="utf-8") as stream:
                matched = sum(row["image_id"] == item["image_id"] and row["predicted"] == LABELS[idx]
                              for row, item, idx in zip(csv.DictReader(stream), dev_rows,
                                                        logits.argmax(1).tolist(), strict=True))
            temp.replace(selected / "model.pt")
            comparison = {
                "selected_rule": winner, "selected_seed": chosen["seed"], "selected_epoch": chosen["best_epoch"],
                "eligible": acceptable, "tested_rules": list(by_rule), "selection_split": "dev",
                "test_evaluation": False, "selected_validation": chosen["validation"],
                "cpu_validation": cpu_score, "cpu_predictions_matching_training_device": matched,
                "validation_pairs": len(dev_rows), "train_pairs": chosen["train_pairs"],
                "weights": info["loss_weights"], "labels": LABELS,
                "checkpoint_sha256": hashlib.sha256((selected / "model.pt").read_bytes()).hexdigest(),
                "delta_vs_original": {key: by_rule[winner][key] - control[key] for key in METRICS},
            }
            meter.meta.update(validation_macro_f1=chosen["validation"]["macro_f1"])
        dump(out / "selection.json", comparison)
        print(json.dumps({"winner": winner, "seed": chosen["seed"], "amounts": comparison["delta_vs_original"],
                          "cpu_matches": matched}, indent=2), flush=True)


if __name__ == "__main__":
    main()
