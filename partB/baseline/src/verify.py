"""Independent acceptance checks, including a CPU replay of the selected GPU checkpoint."""

import argparse
import csv
import hashlib
import statistics

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from energy import Run, dump, load
from model import MODELS, from_checkpoint
from prepare import LABELS, RESULTS, ROOT
from train import Data, predict, seed_all


def verify(verify_images):
    sel = load(RESULTS / "selection.json")
    dest = RESULTS / "verification.json"
    with Run(
        RESULTS,
        "artefacts",
        "final",
        "independent-verification",
        model=sel["winner"],
        seed=sel["selected_seed"],
        device="cpu",
        examples=955,
        fraction=1,
        cache_used=True,
        rerun_reason="Independent CPU replay of the locked checkpoint and submission validation",
    ) as run:
        seed_all(0)
        data = Data()
        audit = load(RESULTS / "data_audit.json")
        assert audit["sizes"] == {"train": 6126, "dev": 998, "test": 955}
        assert all(v == 0 for v in audit["cross_split_tweet_id_overlap"].values())
        assert audit["feature_shape"] == [8079, 512] and not audit["excluded"]
        run.phase("variable")
        image_hash_count = 0
        if verify_images:
            hashes = load(ROOT / "qcri_hashes.json")
            for rows in data.rows.values():
                for row in rows:
                    assert (
                        hashlib.sha256((ROOT / row["image"]).read_bytes()).hexdigest()
                        == hashes[row["image"]]
                    )
                    image_hash_count += 1
        truth = [r["label"] for r in data.rows["test"]]
        ids = [(r["tweet_id"], r["image_id"]) for r in data.rows["test"]]
        reference = {}
        for s in (0, 1, 2):
            a = load(RESULTS / "runs" / f"fusion-s{s}" / "metrics.json")
            b = load(RESULTS / "runs" / f"weighted-s{s}" / "metrics.json")
            assert a["initial_state_sha256"] == b["initial_state_sha256"]
            assert a["trainable_parameters"] == b["trainable_parameters"] and a["config"] == b["config"]
            assert all(
                x["batch_order_sha256"] == y["batch_order_sha256"]
                for x, y in zip(a["history"], b["history"])
            )
            expected = [6126 / (5 * b["train_class_counts"][c]) for c in LABELS]
            np.testing.assert_allclose(expected, b["loss_weights"])
            assert a["loss_weights"] == [1.0] * 5
        means = {}
        seeds = {}
        for m in MODELS:
            smoke = load(RESULTS / "smoke" / f"{m}-s0" / "metrics.json")
            assert (
                sum(smoke["train_class_counts"].values()) == 256
                and len(smoke["train_class_counts"]) == 5
            )
            assert (RESULTS / "smoke" / f"{m}-s0" / "dev_predictions.csv").is_file()
            vals = []
            for s in (0, 1, 2):
                path = RESULTS / "runs" / f"{m}-s{s}"
                metrics = load(path / "metrics.json")
                test = load(path / "test.json")
                ledger = load(RESULTS / "ledger" / (test["run_id"] + ".json"))
                assert ledger["start_utc"] >= sel["locked_utc"]
                assert metrics["best_val_macro_f1"] == max(
                    x["validation_macro_f1"] for x in metrics["history"]
                )
                vals.append((metrics["best_val_macro_f1"], s))
                with (path / "test_predictions.csv").open() as f:
                    preds = list(csv.DictReader(f))
                assert ids == [(p["tweet_id"], p["image_id"]) for p in preds] and truth == [
                    p["true"] for p in preds
                ]
                probs = np.array([[float(p["p_" + c]) for c in LABELS] for p in preds])
                assert np.isfinite(probs).all() and np.all((probs >= 0) & (probs <= 1))
                np.testing.assert_allclose(probs.sum(1), 1.0, atol=2e-6)
                y = [p["predicted"] for p in preds]
                assert y == [LABELS[i] for i in probs.argmax(1)]
                np.testing.assert_allclose(
                    [
                        accuracy_score(truth, y),
                        f1_score(truth, y, labels=LABELS, average="macro", zero_division=0),
                        f1_score(truth, y, labels=LABELS, average="weighted", zero_division=0),
                    ],
                    [test["accuracy"], test["macro_f1"], test["weighted_f1"]],
                    atol=1e-12,
                )
                cm = confusion_matrix(truth, y, labels=LABELS)
                np.testing.assert_array_equal(cm, test["confusion_counts"])
                assert (
                    int(cm[0, 0]) == test["rare_tp"]
                    and int(cm[:, 0].sum() - cm[0, 0]) == test["rare_fp"]
                    and cm[0].sum() == 9
                )
                pr, rec, f1, support = precision_recall_fscore_support(
                    truth, y, labels=LABELS, zero_division=0
                )
                for i, c in enumerate(LABELS):
                    rr = test["per_class"][c]
                    np.testing.assert_allclose(
                        [pr[i], rec[i], f1[i], support[i]],
                        [rr["precision"], rr["recall"], rr["f1-score"], rr["support"]],
                    )
                if m == sel["winner"] and s == sel["selected_seed"]:
                    reference = probs
            seeds[m] = sorted(vals)[1][1]
            means[m] = statistics.mean(v for v, s in vals)
        assert seeds == sel["median_validation_seeds"] and max(means, key=means.get) == sel["winner"]
        model, ck = from_checkpoint(RESULTS / "selected" / "model.pt", "cpu")
        assert ck["vocab"] == data.vocab and ck["manifest_sha256"] == data.fingerprint
        cp = predict(model, data.encode(data.rows["test"], "cpu")).softmax(1).numpy()
        np.testing.assert_allclose(cp, reference, rtol=1e-4, atol=5e-6)
        assert np.array_equal(cp.argmax(1), reference.argmax(1))
        assert len(load(RESULTS / "error_cases.json")) >= 4
        run.phase("fixed")
        verified = dict(
            official_images_sha256_checked=image_hash_count,
            feature_shape=audit["feature_shape"],
            official_splits=audit["sizes"],
            distinct_test_pairs=len(ids),
            formal_runs=12,
            checked_test_predictions=12 * len(ids),
            checked_probabilities=12 * len(ids) * 5,
            smoke_routes=4,
            matched_fusion_initializations_and_epoch_orders=3,
            selection_preceded_all_tests=True,
            classes_and_confusion_recomputed=True,
            selected_checkpoint_cpu_replay_examples=len(cp),
            selected_checkpoint_cpu_gpu_label_agreement=int((cp.argmax(1) == reference.argmax(1)).sum()),
            max_cpu_gpu_probability_difference=float(np.max(np.abs(cp - reference))),
            selected_checkpoint_sha256=sel["checkpoint_sha256"],
            run_id=run.id,
        )
        assert (
            hashlib.sha256((RESULTS / "selected" / "model.pt").read_bytes()).hexdigest()
            == sel["checkpoint_sha256"]
        )
    dump(dest, verified)
    print(verified, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check-source-images", action="store_true")
    verify(p.parse_args().check_source_images)
