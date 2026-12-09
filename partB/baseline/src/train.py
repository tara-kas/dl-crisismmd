"""Train or validate one architecture at a time. Test evaluation is a separate command."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import csv
import hashlib
import random
from collections import Counter

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch.nn import functional as F

from energy import Run, dump, load
from model import CONFIG, MODELS, Classifier, from_checkpoint, model_hash, tokens_tensor, vocabulary
from prepare import CACHE, LABELS, MANIFEST, RESULTS


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


class Data:
    def __init__(self):
        self.rows = load(MANIFEST)
        self.vocab = vocabulary(self.rows["train"])
        cache = torch.load(CACHE, map_location="cpu", weights_only=True)
        self.fingerprint = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
        if cache["manifest_sha256"] != self.fingerprint:
            raise ValueError("Manifest and feature cache disagree")
        self.lookup = {key: i for i, key in enumerate(cache["ids"])}
        self.features = cache["features"]
        if len(self.lookup) != len(self.features):
            raise ValueError("Ambiguous feature IDs")

    def encode(self, rows, device):
        words = tokens_tensor(rows, self.vocab)
        idx = [self.lookup[r["image_id"]] for r in rows]
        labels = torch.tensor([LABELS.index(r["label"]) for r in rows], dtype=torch.long)
        return words.to(device), self.features[idx].to(device), labels.to(device)


@torch.inference_mode()
def predict(model, values):
    model.eval()
    w, i, y = values
    return torch.cat([model(w[a : a + 128], i[a : a + 128]) for a in range(0, len(y), 128)]).cpu()


def atomic_save(info, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    torch.save(info, tmp)
    tmp.replace(path)


def save_predictions(path, rows, probs):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["tweet_id", "image_id", "true", "predicted"] + ["p_" + v for v in LABELS])
        for r, p in zip(rows, probs, strict=True):
            writer.writerow(
                [r["tweet_id"], r["image_id"], r["label"], LABELS[int(p.argmax())], *p.tolist()]
            )
    tmp.replace(path)


def train_one(name, seed, device, smoke=False):
    key = f"{name}-s{seed}"
    dest = RESULTS / ("smoke" if smoke else "runs") / key
    if (dest / "metrics.json").exists():
        if not (dest / "model.pt").exists():
            raise FileNotFoundError(dest / "model.pt")
        print("Already completed", dest, flush=True)
        return
    dest.mkdir(parents=True, exist_ok=True)
    purpose = ("smoke-" if smoke else "train-") + key
    previous = [r for r in (RESULTS / "ledger").glob(f"*-{purpose}-*.json")]
    n = 256 if smoke else 6126
    with Run(
        RESULTS,
        "development" if smoke else "final_training",
        "debug" if smoke else "final",
        purpose,
        model=name,
        device=device,
        seed=seed,
        examples=n,
        fraction=n / 6126,
        batch_size=CONFIG["batch"],
        cache_used=name != "text",
        rerun_reason="retry after incomplete attempt"
        if previous
        else ("planned seed replication" if seed else None),
    ) as run:
        seed_all(seed)
        data = Data()
        rows = data.rows["train"]
        if smoke:
            ids, _ = train_test_split(
                np.arange(len(rows)), train_size=n, stratify=[r["label"] for r in rows], random_state=101
            )
            rows = [rows[i] for i in sorted(ids)]
        dev_rows = data.rows["dev"] if not smoke else data.rows["dev"][:96]
        tr, dv = data.encode(rows, device), data.encode(dev_rows, device)
        model = Classifier(name, len(data.vocab)).to(device)
        initial = model_hash(model)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        sizes = Counter(r["label"] for r in rows)
        weights = [len(rows) / (len(LABELS) * sizes[c]) for c in LABELS]
        weight = (
            torch.tensor(weights, dtype=torch.float32, device=device) if name == "weighted" else None
        )
        optim = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])
        history = []
        best = -1.0
        stale = 0
        dev_y = dv[2].cpu().numpy()
        run.meta.update(trainable_parameters=params, initial_state_sha256=initial)
        for epoch in range(1, 2 if smoke else CONFIG["max_epochs"] + 1):
            run.phase("variable")
            model.train()
            order = torch.randperm(
                len(rows), generator=torch.Generator().manual_seed(seed * 10000 + epoch)
            )
            batches_sha = hashlib.sha256(order.numpy().tobytes()).hexdigest()
            total_loss = torch.zeros((), device=device)
            total_weight = torch.zeros((), device=device)
            for batch in order.split(CONFIG["batch"]):
                idx = batch.to(device)
                y = tr[2][idx]
                optim.zero_grad(set_to_none=True)
                logits = model(tr[0][idx], tr[1][idx])
                numerator = F.cross_entropy(logits, y, weight=weight, reduction="sum")
                denominator = weight[y].sum() if weight is not None else len(y)
                loss = numerator / denominator
                loss.backward()
                optim.step()
                total_loss += numerator.detach()
                total_weight += denominator
            logits = predict(model, dv)
            if not torch.isfinite(logits).all() or not torch.isfinite(total_loss):
                raise RuntimeError("Nonfinite output")
            score = float(
                f1_score(
                    dev_y, logits.argmax(1).numpy(), labels=range(5), average="macro", zero_division=0
                )
            )
            dev_loss = float(F.cross_entropy(logits, torch.tensor(dev_y)))
            history.append(
                dict(
                    epoch=epoch,
                    train_loss=float(total_loss / total_weight),
                    validation_loss=dev_loss,
                    validation_macro_f1=score,
                    batch_order_sha256=batches_sha,
                )
            )
            if score > best:
                best, best_epoch, stale = score, epoch, 0
                run.phase("fixed")
                atomic_save(
                    dict(
                        model=name,
                        seed=seed,
                        state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                        labels=LABELS,
                        config=CONFIG,
                        vocab=data.vocab,
                        best_epoch=epoch,
                        validation_macro_f1=score,
                        manifest_sha256=data.fingerprint,
                    ),
                    dest / "model.pt",
                )
            else:
                stale += 1
            run.meta.update(epochs=epoch, validation_macro_f1=best, selected_epoch=best_epoch)
            if stale >= CONFIG["patience"]:
                run.meta["status"] = "early-stopped"
                break
        run.phase("fixed")
        if smoke:
            if model_hash(model) == initial:
                raise RuntimeError("Parameters did not update")
            saved, _ = from_checkpoint(dest / "model.pt", device)
            reload_logits = predict(saved, dv)
            torch.testing.assert_close(logits, reload_logits, rtol=0, atol=0)
            save_predictions(dest / "dev_predictions.csv", dev_rows, reload_logits.softmax(1))
        result = dict(
            run_id=run.id,
            model=name,
            seed=seed,
            trainable_parameters=params,
            initial_state_sha256=initial,
            best_epoch=best_epoch,
            best_val_macro_f1=best,
            epochs=len(history),
            history=history,
            train_class_counts=dict(sizes),
            loss_weights=weights if weight is not None else [1.0] * 5,
            validation_examples=len(dev_rows),
            vocabulary_size=len(data.vocab),
            manifest_sha256=data.fingerprint,
            device=device,
            config=CONFIG,
        )
    result.update(
        runtime_s=run.meta["runtime_s"], energy_kwh=run.meta["energy_kwh"], status=run.meta["status"]
    )
    dump(dest / "metrics.json", result)
    print(
        f"{key} epochs={len(history)} best_epoch={best_epoch} val_macro_f1={best:.5f} time={run.meta['runtime_s']:.1f}s",
        flush=True,
    )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["smoke", "all", "one"])
    p.add_argument("--model", choices=MODELS, default="fusion")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    args = p.parse_args()
    if args.mode == "one":
        train_one(args.model, args.seed, args.device)
        return
    if args.mode == "all":
        for m in MODELS:
            if not (RESULTS / "smoke" / f"{m}-s0" / "metrics.json").is_file():
                raise RuntimeError("Run the four smoke checks first")
    for seed in [0] if args.mode == "smoke" else [0, 1, 2]:
        for name in MODELS:
            train_one(name, seed, args.device, args.mode == "smoke")


if __name__ == "__main__":
    main()
