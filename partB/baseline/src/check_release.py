"""Exercise the cached-data CLI and the selected checkpoint from a clean temporary directory."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights
from energy import Run, dump, load
from model import from_checkpoint, tokens_tensor
from prepare import LABELS, RESULTS


def main():
    src = Path(__file__).resolve().parent
    base = Path.cwd()
    versions = load(RESULTS / "selection.json")
    rows = load("data/pairs.json")["test"]
    row = rows[0]
    with Run(
        RESULTS,
        "artefacts",
        "final",
        "clean-directory-cli-check",
        model=versions["winner"],
        seed=versions["selected_seed"],
        device="cpu",
        cache_used=True,
        examples=1,
        rerun_reason="Verify the commands supplied with the deliverable",
    ) as run:
        with tempfile.TemporaryDirectory(prefix="crisismmd-release-") as temp:
            work = Path(temp)
            (work / "data").mkdir()
            for f in ["annotations", "resnet18_v1.pt"]:
                (work / "data" / f).symlink_to(base / "data" / f)
            env = os.environ.copy()
            env.pop("PARTB_ENERGY_PROFILE", None)
            env["PARTB_RESULTS"] = str(work / "results")
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["OMP_NUM_THREADS"] = "4"

            def call(script, *args):
                return subprocess.run(
                    [sys.executable, str(src / script), *args],
                    check=True,
                    cwd=work,
                    capture_output=True,
                    text=True,
                    env=env,
                ).stdout

            call("acquire.py", "--annotations-only")
            call("prepare.py", "--from-cache", "--device", "cpu")
            original = load(RESULTS / "data_audit.json")
            reconstructed = load(work / "results" / "data_audit.json")
            assert reconstructed["manifest_sha256"] == original["manifest_sha256"]
            args = [
                "--checkpoint",
                str((RESULTS / "selected/model.pt").resolve()),
                "--text",
                row["text"],
                "--device",
                "cpu",
            ]
            cached = json.loads(call("predict.py", *args, "--image-id", row["image_id"]))
            raw = json.loads(call("predict.py", *args, "--image", str(base / "data" / row["image"])))
            assert cached["label"] == raw["label"]
            p, q = [[v["probabilities"][c] for c in LABELS] for v in (cached, raw)]
            # Each entry point is tested against its own numerical reference. The frozen GPU
            # cache was extracted with cuDNN TF32, while a new CPU photograph uses FP32.
            import csv

            with (
                RESULTS
                / "runs"
                / f"{versions['winner']}-s{versions['selected_seed']}"
                / "test_predictions.csv"
            ).open() as f:
                archived = next(csv.DictReader(f))
            assert archived["image_id"] == row["image_id"]
            np.testing.assert_allclose(
                p, [float(archived["p_" + c]) for c in LABELS], rtol=1e-4, atol=5e-6
            )
            torch.set_num_threads(4)
            encoder = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()
            encoder.fc = torch.nn.Identity()
            model, ck = from_checkpoint(RESULTS / "selected" / "model.pt", "cpu")
            with Image.open(base / "data" / row["image"]) as photo, torch.inference_mode():
                pixels = ResNet18_Weights.IMAGENET1K_V1.transforms()(photo.convert("RGB"))
                features = encoder(pixels.unsqueeze(0))
                raw_reference = model(tokens_tensor([row], ck["vocab"]), features).softmax(1)[0].tolist()
            np.testing.assert_allclose(q, raw_reference, rtol=1e-4, atol=5e-6)
            result = dict(
                manifest_sha256=reconstructed["manifest_sha256"],
                cpu_cached_label=cached["label"],
                cpu_raw_image_label=raw["label"],
                image_id=row["image_id"],
                cached_matches_gpu_reference=True,
                raw_matches_cpu_fp32_reference=True,
                max_probability_difference=float(np.max(np.abs(np.array(p) - np.array(q)))),
                run_id=run.id,
            )
    dump(RESULTS / "cli_verification.json", result)
    print(result)


if __name__ == "__main__":
    main()
