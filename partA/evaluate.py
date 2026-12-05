# test-set evaluation for trained Part A models, plus a summary across seeds
#   python evaluate.py --run-dir partA/experiments/tara/<exp_id>     score one trained run on the test set
#   python evaluate.py --aggregate                        mean +- std over seeds, per model (needs scored runs)
import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from torch.utils.data import DataLoader

from data import ROOT, CrisisDataset, load_split
from features import load_features
from train import forward_batch
from models import BiLSTM, FusionModel, ImageClassifier, TextCNN

EXPERIMENTS = ROOT / "partA" / "experiments" / "tara"
LOG = EXPERIMENTS / "experiment_log.csv"

CLASS_NAMES = ["not_informative", "informative"]        # index = label id (see data.LABELS)


def build_model(name, vocab_size, num_classes):
    # must mirror how main.py builds each model, or the state dict won't load
    if name == "textcnn":
        return TextCNN(vocab_size, num_classes)
    if name == "bilstm":
        return BiLSTM(vocab_size, num_classes)
    if name == "image":
        return ImageClassifier()
    if name == "fusion_textcnn":
        return FusionModel(TextCNN(vocab_size, num_classes))
    if name == "fusion_bilstm":
        return FusionModel(BiLSTM(vocab_size, num_classes))
    raise ValueError(f"unknown model: {name}")


def load_checkpoint(path, device):
    """rebuild the model from a best.pt written by train.fit and load its weights"""
    ckpt = torch.load(path, map_location=device, weights_only=False)    # ckpt holds the vocab dict, not just tensors
    model = build_model(ckpt["model_name"], len(ckpt["vocab"]), ckpt["num_classes"])
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval(), ckpt


def make_test_loader(vocab, feats, batch_size=64):
    """test split encoded with the TRAINING vocab; same cached-image filter main.py applies to train/val"""
    df = load_split("test")
    df = df[df.image_id.isin(feats)].reset_index(drop=True)
    return DataLoader(CrisisDataset(df, vocab, feats), batch_size), df


@torch.no_grad()
def predict(model, loader, modality, device):
    model.eval()
    y_true, y_pred = [], []
    for text, images, labels in loader:
        logits = forward_batch(model, text, images, modality, device)
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())
        y_true.extend(labels.tolist())
    return np.array(y_true), np.array(y_pred)


def compute_metrics(y_true, y_pred):
    labels = [0, 1]
    p, r, f, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "n_examples": int(len(y_true)),
        "test_macro_f1": float(f.mean()),
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class": {CLASS_NAMES[i]: {"precision": float(p[i]), "recall": float(r[i]),
                                       "f1": float(f[i]), "support": int(support[i])} for i in labels},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),   # rows = true, cols = predicted
    }


def evaluate_run(run_dir, device, feats=None):
    """score one run on the test set and save test_metrics.json next to its best.pt"""
    run_dir = ROOT / run_dir if not str(run_dir).startswith("/") else run_dir
    model, ckpt = load_checkpoint(run_dir / "best.pt", device)
    feats = feats if feats is not None else load_features()
    loader, _ = make_test_loader(ckpt["vocab"], feats)
    y_true, y_pred = predict(model, loader, ckpt["modality"], device)
    m = compute_metrics(y_true, y_pred)
    m.update(model=ckpt["model_name"], seed=ckpt["seed"], best_epoch=ckpt["best_epoch"],
             val_macro_f1=ckpt["val_macro_f1"], run_dir=run_dir.name)
    (run_dir / "test_metrics.json").write_text(json.dumps(m, indent=2))
    return m


def print_metrics(m):
    print(f"{m['model']} seed {m['seed']}: test macro-F1 {m['test_macro_f1']:.4f} "
          f"(val {m['val_macro_f1']:.4f}), accuracy {m['test_accuracy']:.4f}, n={m['n_examples']}")
    for name, c in m["per_class"].items():
        print(f"  {name:16s} P {c['precision']:.3f}  R {c['recall']:.3f}  F1 {c['f1']:.3f}  (n={c['support']})")
    print("  confusion matrix (rows true, cols predicted):", m["confusion_matrix"])


def aggregate():
    """mean +- std over seeds per model, joined with each training run's energy from experiment_log.csv"""
    rows = [json.loads(p.read_text()) for p in sorted(EXPERIMENTS.glob("*/test_metrics.json"))]
    if not rows:
        raise SystemExit("no test_metrics.json found: score some runs with --run-dir first")
    df = pd.DataFrame(rows)
    if LOG.exists():
        log = pd.read_csv(LOG)[["exp_id", "energy_kwh", "emissions_kg", "runtime_s", "run_type"]]
        df = df.merge(log, left_on="run_dir", right_on="exp_id", how="left")
        df = df[df["run_type"] == "final"]      # only final runs count towards reported results
    else:
        for col in ("energy_kwh", "emissions_kg", "runtime_s"):
            df[col] = np.nan                    # no log: report accuracy only
    if df.empty:
        raise SystemExit("no scored runs are logged as run_type=final")
    g = df.groupby("model")
    out = g.agg(n_seeds=("seed", "nunique"),
                test_macro_f1_mean=("test_macro_f1", "mean"), test_macro_f1_std=("test_macro_f1", "std"),
                val_macro_f1_mean=("val_macro_f1", "mean"),
                energy_kwh_mean=("energy_kwh", "mean"), emissions_kg_mean=("emissions_kg", "mean"),
                runtime_s_mean=("runtime_s", "mean")).reset_index()
    out.to_csv(EXPERIMENTS / "results_summary.csv", index=False)
    print(out.to_string(index=False))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", help="partA/experiments/tara/<exp_id> folder containing best.pt")
    ap.add_argument("--aggregate", action="store_true", help="summarise all scored final runs")
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    ap.add_argument("--no-track", action="store_true", help="skip energy logging (for debugging)")
    args = ap.parse_args()
    if args.aggregate:
        return aggregate()
    if not args.run_dir:
        ap.error("give --run-dir or --aggregate")

    device = torch.device(args.device)
    if args.no_track:
        print_metrics(evaluate_run(ROOT / args.run_dir, device))
        return
    from tracking import track_run
    with track_run(f"eval-{args.run_dir.rstrip('/').split('/')[-1]}", part="A", task="informativeness",
                   stage="evaluation", run_type="final", model="n/a", seed="n/a", device=str(device),
                   batch_size=64, data_fraction=1.0, cache_used="yes", epochs_completed=0,
                   purpose="score trained model on the test split") as run:
        m = evaluate_run(ROOT / args.run_dir, device)
        run.update(model=m["model"], seed=m["seed"], n_examples=m["n_examples"],
                   val_macro_f1=round(m["val_macro_f1"], 4), test_macro_f1=round(m["test_macro_f1"], 4),
                   notes=f"scores {m['run_dir']}")
    print_metrics(m)


if __name__ == "__main__":
    main()
