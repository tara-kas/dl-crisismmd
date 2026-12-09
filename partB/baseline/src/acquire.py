"""Fetch the authors' annotated pairs and QCRI's original, hash-verified images."""

import argparse
import csv
import hashlib
import json
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

AUTHOR_REV = "8862149a36f485f980cfd6ac719cba65e296647c"
QCRI_REV = "10a5626ba112ab9c50369c473a2062bcf205d708"
DATA = Path("data")
SPLITS = ("train", "dev", "test")
AUTHORS = (
    f"https://raw.githubusercontent.com/firojalam/multimodal_social_media/{AUTHOR_REV}/data/task_data"
)
QCRI = "https://huggingface.co/datasets/QCRI/CrisisMMD"


def session():
    s = requests.Session()
    retries = Retry(total=5, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
    s.mount("https://", HTTPAdapter(max_retries=retries))
    s.headers["User-Agent"] = "CrisisMMD-coursework-B/1.0"
    return s


def write_atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(content)
    os.replace(tmp, path)


def image_index(s):
    target = DATA / "qcri_hashes.json"
    if target.is_file():
        return json.loads(target.read_text())
    files = {}
    url = f"https://huggingface.co/api/datasets/QCRI/CrisisMMD/tree/{QCRI_REV}/data_image?recursive=true&limit=1000"
    while url:
        response = s.get(url, timeout=75)
        response.raise_for_status()
        for row in response.json():
            if row["type"] == "file" and row.get("lfs"):
                files[row["path"]] = row["lfs"]["oid"]
        url = response.links.get("next", {}).get("url")
    if len(files) < 8000:
        raise ValueError(f"Incomplete QCRI file index: {len(files)}")
    write_atomic(target, json.dumps(files, sort_keys=True).encode())
    return files


def annotations(s):
    images = set()
    for split in SPLITS:
        target = DATA / "annotations" / f"{split}.tsv"
        if not target.exists():
            response = s.get(f"{AUTHORS}/task_humanitarian_text_img_agreed_lab_{split}.tsv", timeout=45)
            response.raise_for_status()
            write_atomic(target, response.content)
        with target.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                rel = row["image"].removeprefix("./")
                if not rel.startswith("data_image/") or ".." in Path(rel).parts:
                    raise ValueError(f"Unexpected data path: {rel}")
                images.add(rel)
    return sorted(images)


def verified_write(rel, content, expected):
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"QCRI SHA-256 mismatch: {rel}")
    write_atomic(DATA / rel, content)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--annotations-only",
        action="store_true",
        help="Fetch the three small TSVs for cached-feature training",
    )
    ap.add_argument("--index-only", action="store_true")
    ap.add_argument(
        "--archive", help="Optional local ZIP, verified against the pinned QCRI image hashes"
    )
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    s = session()
    wanted = annotations(s)
    if args.annotations_only:
        print(f"Annotations contain {len(wanted)} unique images.")
        return
    hashes = image_index(s)
    missing = set(wanted).difference(hashes)
    if missing:
        raise ValueError(f"Files absent from official index: {sorted(missing)[:10]}")
    if args.index_only:
        print(f"Located official digests for all {len(wanted)} images.", flush=True)
        return
    todo = set(wanted)
    for rel in wanted:
        p = DATA / rel
        if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == hashes[rel]:
            todo.remove(rel)
    if args.archive:
        with zipfile.ZipFile(args.archive) as z:
            for member in z.infolist():
                pos = member.filename.find("data_image/")
                if pos < 0:
                    continue
                rel = member.filename[pos:]
                if rel in todo:
                    content = z.read(member)
                    if hashlib.sha256(content).hexdigest() == hashes[rel]:
                        verified_write(rel, content, hashes[rel])
                        todo.remove(rel)

    def fetch(rel):
        with session() as client:
            response = client.get(f"{QCRI}/resolve/{QCRI_REV}/{quote(rel)}", timeout=60)
            response.raise_for_status()
            verified_write(rel, response.content, hashes[rel])

    print(f"Already verified {len(wanted) - len(todo)}/{len(wanted)}. Fetching {len(todo)}.", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for n, _ in enumerate(pool.map(fetch, sorted(todo)), 1):
            if n % 250 == 0:
                print(f"Additional verified images: {n}", flush=True)
    print(f"Verified {len(wanted)} images against QCRI SHA-256.", flush=True)


if __name__ == "__main__":
    main()
