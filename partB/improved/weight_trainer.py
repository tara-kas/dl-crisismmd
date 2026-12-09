"""Validation-only extension of CrisisMMD_PartB/src/train.py. Run via study.py."""

import hashlib
import math
from collections import Counter
from copy import deepcopy

import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from torch.nn import functional as F

from energy import Run, dump, load
from model import CONFIG, Classifier, from_checkpoint, model_hash
from prepare import LABELS
from train import Data, atomic_save, predict, save_predictions, seed_all


def scores(y, logits):
    picked = logits.argmax(1).numpy()
    precision, recall, f1, support = precision_recall_fscore_support(
        y, picked, labels=range(len(LABELS)), zero_division=0
    )
    return {
        "macro_f1": float(f1.mean()),
        "accuracy": float(accuracy_score(y, picked)),
        "weighted_f1": float((f1 * support).sum() / support.sum()),
        "per_class": {
            label: {
                "precision": float(precision[i]), "recall": float(recall[i]),
                "f1": float(f1[i]), "support": int(support[i]),
                "true_positives": int(((y == i) & (picked == i)).sum()),
                "false_positives": int(((y != i) & (picked == i)).sum()),
            }
            for i, label in enumerate(LABELS)
        },
    }


def fit(root, rule, powers, seed, device, sampling_power=0.0, standardize=False, ema_decay=0.0,
        lexical_init=None):
    dest = root / "runs" / rule / f"s{seed}"
    marker = dest / "metrics.json"
    if marker.exists():
        saved = load(marker)
        if (saved["powers"] != powers or saved.get("sampling_power", 0.0) != sampling_power
                or saved.get("standardize", False) != standardize or saved.get("ema_decay", 0.0) != ema_decay
                or saved.get("lexical_init", False) != bool(lexical_init)
                or saved["config"] != CONFIG or saved["seed"] != seed
                or not (dest / "model.pt").is_file() or not (dest / "dev_predictions.csv").is_file()):
            raise ValueError(f"Inconsistent saved run at {dest}")
        return saved
    dest.mkdir(parents=True, exist_ok=True)
    with Run(root, "development", "exploratory", f"weights-{rule}-s{seed}",
             model="weighted", rule=rule, seed=seed, device=device, examples=6126,
             fraction=1, batch_size=CONFIG["batch"], cache_used=True) as run:
        seed_all(seed)
        data = Data()
        train_rows, dev_rows = data.rows["train"], data.rows["dev"]
        train_values, dev_values = data.encode(train_rows, device), data.encode(dev_rows, device)
        raw_dev = dev_values
        mean = std = None
        if standardize:
            std, mean = torch.std_mean(train_values[1].cpu(), dim=0, unbiased=False)
            std = std.clamp_min(1e-5)
            mu, scale = mean.to(device), std.to(device)
            train_values = (train_values[0], (train_values[1] - mu) / scale, train_values[2])
            dev_values = (dev_values[0], (dev_values[1] - mu) / scale, dev_values[2])
        y_dev = dev_values[2].cpu().numpy()
        model_name = "text" if rule == "text_training_text_svd" else (
            "fusion" if rule.startswith("plain_") else "weighted"
        )
        model = Classifier(model_name, len(data.vocab)).to(device)
        random_initial = model_hash(model)
        if lexical_init is not None:
            vector_data = torch.load(lexical_init, map_location="cpu", weights_only=True)
            if vector_data["vocab"] != data.vocab or vector_data["manifest_sha256"] != data.fingerprint:
                raise ValueError("Initial embeddings do not match the training vocabulary and manifest")
            valid = vector_data["valid"]
            with torch.no_grad():
                model.embed.weight[valid.to(device)] = vector_data["vectors"][valid].to(device)
        averaged = deepcopy(model).requires_grad_(False) if ema_decay else None
        initial = model_hash(model)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        counts = Counter(row["label"] for row in train_rows)
        weights = [(len(train_rows) / (len(LABELS) * counts[label])) ** exponent
                   for label, exponent in zip(LABELS, powers, strict=True)]
        weight = torch.tensor(weights, dtype=torch.float32, device=device) if any(powers) else None
        train_targets = train_values[2].cpu()
        draw_weights = torch.tensor(
            [(len(train_rows) / (len(LABELS) * counts[label])) ** sampling_power for label in LABELS],
            dtype=torch.float64,
        )[train_targets]
        optim = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])
        history = []
        best, best_epoch, stale = -1.0, 0, 0
        run.meta.update(trainable_parameters=params, initial_state_sha256=initial,
                        train_class_counts=dict(counts), powers=powers, loss_weights=weights,
                        sampling_power=sampling_power, samples_drawn_per_epoch=len(train_rows),
                        standardize=standardize, ema_decay=ema_decay, lexical_init=bool(lexical_init),
                        random_initial_state_sha256=random_initial, model=model_name, cache_used=model_name != "text")
        for epoch in range(1, CONFIG["max_epochs"] + 1):
            run.phase("variable")
            model.train()
            generator = torch.Generator().manual_seed(seed * 10000 + epoch)
            if sampling_power:
                order = torch.multinomial(draw_weights, len(train_rows), replacement=True, generator=generator)
            else:
                order = torch.randperm(len(train_rows), generator=generator)
            total_loss = torch.zeros((), device=device)
            total_weight = torch.zeros((), device=device)
            for batch in order.split(CONFIG["batch"]):
                idx = batch.to(device)
                y = train_values[2][idx]
                optim.zero_grad(set_to_none=True)
                logits = model(train_values[0][idx], train_values[1][idx])
                numerator = F.cross_entropy(logits, y, weight=weight, reduction="sum")
                denominator = weight[y].sum() if weight is not None else len(y)
                (numerator / denominator).backward()
                optim.step()
                if averaged is not None:
                    with torch.no_grad():
                        for moving, current in zip(averaged.parameters(), model.parameters(), strict=True):
                            moving.lerp_(current.detach(), 1 - ema_decay)
                total_loss += numerator.detach()
                total_weight += denominator
            scoring_model = averaged if averaged is not None else model
            logits = predict(scoring_model, dev_values)
            if not torch.isfinite(logits).all() or not torch.isfinite(total_loss):
                raise RuntimeError("Non-finite output")
            val_f1 = float(f1_score(y_dev, logits.argmax(1).numpy(), labels=range(5),
                                    average="macro", zero_division=0))
            history.append(dict(epoch=epoch, train_loss=float(total_loss / total_weight),
                                validation_macro_f1=val_f1,
                                batch_order_sha256=hashlib.sha256(order.numpy().tobytes()).hexdigest()))
            if sampling_power:
                history[-1].update(drawn_class_counts=torch.bincount(train_targets[order], minlength=len(LABELS)).tolist(),
                                   distinct_pairs=int(order.unique().numel()))
            if val_f1 > best:
                best, best_epoch, stale = val_f1, epoch, 0
                run.phase("fixed")
                best_reference_logits = logits.clone()
                state = {k: v.detach().cpu().clone() for k, v in scoring_model.state_dict().items()}
                if standardize:
                    # W((z - mean) / std) + b = (W / std) z + b - (W / std) mean.
                    # Only the last 512 columns of the first linear layer see image features.
                    image_block = state["head.0.weight"][:, -len(mean):]
                    image_block.div_(std)
                    state["head.0.bias"].sub_(image_block @ mean)
                atomic_save(dict(model=model_name, seed=seed, config=dict(CONFIG),
                                 labels=LABELS, vocab=data.vocab, best_epoch=epoch,
                                 validation_macro_f1=val_f1, manifest_sha256=data.fingerprint,
                                 weight_rule=rule, weight_powers=powers, loss_weights=weights, sampling_power=sampling_power,
                                 standardize=standardize, image_scaling_folded=standardize, ema_decay=ema_decay,
                                 lexical_init=bool(lexical_init),
                                 state_dict=state),
                            dest / "model.pt")
            else:
                stale += 1
            run.meta.update(epochs=epoch, validation_macro_f1=best, selected_epoch=best_epoch)
            if stale >= CONFIG["patience"]:
                run.meta["status"] = "early-stopped"
                break
        run.phase("fixed")
        restored, _ = from_checkpoint(dest / "model.pt", device)
        logits = predict(restored, raw_dev)
        torch.testing.assert_close(logits, best_reference_logits, rtol=1e-4, atol=1e-4)
        if not torch.equal(logits.argmax(1), best_reference_logits.argmax(1)):
            raise RuntimeError("Export changed a validation decision")
        dev = scores(y_dev, logits)
        if not math.isclose(dev["macro_f1"], best, abs_tol=1e-12, rel_tol=0):
            raise RuntimeError("Reloaded validation F1 differs from the chosen epoch")
        save_predictions(dest / "dev_predictions.csv", dev_rows, logits.softmax(1))
        result = dict(rule=rule, seed=seed, powers=powers, loss_weights=weights, sampling_power=sampling_power,
                      standardize=standardize, ema_decay=ema_decay, lexical_init=bool(lexical_init),
                      random_initial_state_sha256=random_initial,
                      export_max_abs_logit_diff=float((logits - best_reference_logits).abs().max()),
                      config=dict(CONFIG), train_class_counts=dict(counts), trainable_parameters=params,
                      initial_state_sha256=initial, best_state_sha256=model_hash(restored),
                      manifest_sha256=data.fingerprint, train_pairs=len(train_rows), dev_pairs=len(dev_rows),
                      best_epoch=best_epoch, epochs=len(history), history=history, validation=dev)
    result.update(run_id=run.id, runtime_s=run.meta["runtime_s"], energy_kwh=run.meta["energy_kwh"],
                  status=run.meta["status"])
    dump(marker, result)
    aff, infra = (dev["per_class"][label] for label in LABELS[:2])
    print(f"{rule:24} seed={seed} macro={best:.4f} affected_F1={aff['f1']:.4f} "
          f"infra_precision={infra['precision']:.4f} epoch={best_epoch}/{len(history)}", flush=True)
    return result
