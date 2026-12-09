"""Build a common manifest and extract the frozen ResNet18 features once."""

import argparse
import csv
import hashlib
import os
from collections import Counter
from itertools import combinations
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18

from acquire import AUTHOR_REV, QCRI_REV, SPLITS
from energy import Run, dump

LABELS = [
    "affected_individuals",
    "infrastructure_and_utility_damage",
    "rescue_volunteering_or_donation_effort",
    "other_relevant_information",
    "not_humanitarian",
]
MERGE = {
    "injured_or_dead_people": LABELS[0],
    "missing_or_found_people": LABELS[0],
    "vehicle_damage": LABELS[1],
}
EXPECTED = {"train": 6126, "dev": 998, "test": 955}
ROOT = Path("data")
CACHE = ROOT / "resnet18_v1.pt"
MANIFEST = ROOT / "pairs.json"
RESULTS = Path(os.environ.get("PARTB_RESULTS", "results"))


def make_manifest(require_images=True):
    pairs = {}
    sources = {}
    for split in SPLITS:
        fn = ROOT / "annotations" / f"{split}.tsv"
        sources[split] = hashlib.sha256(fn.read_bytes()).hexdigest()
        with fn.open(encoding="utf-8-sig", newline="") as stream:
            rows = []
            for r in csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE):
                label = MERGE.get(r["label"], r["label"])
                if label not in LABELS:
                    raise ValueError((split, label))
                rel = r["image"].removeprefix("./")
                if Path(rel).stem != r["image_id"] or (require_images and not (ROOT / rel).is_file()):
                    raise ValueError(f"Missing or mismatched image: {rel}")
                rows.append(
                    dict(
                        tweet_id=r["tweet_id"],
                        image_id=r["image_id"],
                        text=r["tweet_text"],
                        image=rel,
                        raw_label=r["label"],
                        label=label,
                    )
                )
        if len(rows) != EXPECTED[split]:
            raise ValueError(f"Unexpected size: {split} {len(rows)}")
        pairs[split] = rows
    counts = {s: dict(Counter(r["label"] for r in rows)) for s, rows in pairs.items()}
    if [counts["train"][k] for k in LABELS] != [71, 612, 912, 1279, 3252] or counts["test"][
        LABELS[0]
    ] != 9:
        raise ValueError(f"Official counts mismatch: {counts}")
    all_ids = [r["image_id"] for rows in pairs.values() for r in rows]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Duplicated image ID")
    splits_tweets = {s: {r["tweet_id"] for r in rows} for s, rows in pairs.items()}
    overlaps = {f"{a}/{b}": len(splits_tweets[a] & splits_tweets[b]) for a, b in combinations(SPLITS, 2)}
    dump(MANIFEST, pairs)
    fingerprint = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    audit = dict(
        annotation_revision=AUTHOR_REV,
        image_revision=QCRI_REV,
        labels=LABELS,
        mapping=MERGE,
        sizes=EXPECTED,
        class_counts=counts,
        unique_tweets={s: len(t) for s, t in splits_tweets.items()},
        cross_split_tweet_id_overlap=overlaps,
        unique_images=len(set(all_ids)),
        excluded=[],
        manifest_sha256=fingerprint,
        annotation_files_sha256=sources,
    )
    dump(RESULTS / "data_audit.json", audit)
    return pairs, audit


class ImagePairs(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        try:
            with Image.open(ROOT / row["image"]) as im:
                tensor = self.transform(im.convert("RGB"))
        except Exception as exc:
            raise RuntimeError(f"Image decoding failed: {row['image_id']}, {row['image']}") from exc
        return row["image_id"], tensor


def extract(device, cached_only=False, rebuild=False):
    with Run(
        RESULTS,
        "development",
        "exploratory",
        "prepare-manifest",
        examples=sum(EXPECTED.values()),
        fraction=1,
        model="shared data preparation",
    ) as run:
        run.phase("variable")
        pairs, audit = make_manifest(require_images=not cached_only)
        if cached_only and not CACHE.is_file():
            raise FileNotFoundError(CACHE)
    with Run(
        RESULTS,
        "development",
        "exploratory",
        "resnet18-cache",
        examples=sum(EXPECTED.values()),
        batch_size=64,
        fraction=1,
        model="frozen ResNet18",
        device=device,
    ) as run:
        if CACHE.exists() and not rebuild:
            old = torch.load(CACHE, map_location="cpu", weights_only=True)
            if old["manifest_sha256"] != audit["manifest_sha256"]:
                raise ValueError("Stale feature cache")
            expected_ids = [r["image_id"] for split in SPLITS for r in pairs[split]]
            if old["ids"] != expected_ids or tuple(old["features"].shape) != (len(expected_ids), 512):
                raise ValueError("Cache IDs or geometry differ from the manifest")
            audit.update(
                feature_shape=list(old["features"].shape),
                weights=old["weights"],
                cache_sha256=hashlib.sha256(CACHE.read_bytes()).hexdigest(),
                cache_reused=True,
            )
            dump(RESULTS / "data_audit.json", audit)
            run.meta["cache_used"] = True
            return
        weights = ResNet18_Weights.IMAGENET1K_V1
        if device == "cuda":
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False
        model = resnet18(weights=weights)
        model.fc = torch.nn.Identity()
        model.requires_grad_(False).eval().to(device)
        rows = [r for split in SPLITS for r in pairs[split]]
        loader = DataLoader(
            ImagePairs(rows, weights.transforms()),
            batch_size=64,
            shuffle=False,
            num_workers=4,
            pin_memory=device == "cuda",
        )
        ids, batches = [], []
        run.phase("variable")
        with torch.inference_mode():
            for batch_ids, images in loader:
                ids.extend(batch_ids)
                batches.append(model(images.to(device)).cpu())
        features = torch.cat(batches)
        if features.shape != (len(rows), 512) or not torch.isfinite(features).all():
            raise ValueError("Invalid features")
        tmp = CACHE.with_suffix(".tmp")
        torch.save(
            dict(
                ids=ids,
                features=features,
                manifest_sha256=audit["manifest_sha256"],
                weights=str(weights),
            ),
            tmp,
        )
        tmp.replace(CACHE)
        audit.update(
            decoded_images=len(ids),
            feature_shape=list(features.shape),
            weights=str(weights),
            cache_sha256=hashlib.sha256(CACHE.read_bytes()).hexdigest(),
        )
        dump(RESULTS / "data_audit.json", audit)
        print("Cached", features.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--from-cache",
        action="store_true",
        help="Rebuild the manifest using the supplied cache and the authors' TSVs",
    )
    mode.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Extract from raw source images even when a previous cache exists",
    )
    args = p.parse_args()
    extract(args.device, args.from_cache, args.rebuild_cache)
