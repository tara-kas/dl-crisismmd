"""Isolate raw-image encoder precision from classification with an identical feature cache."""

from PIL import Image
import torch
from torchvision.models import ResNet18_Weights, resnet18

from energy import Run, dump, load
from model import from_checkpoint, tokens_tensor
from prepare import CACHE, MANIFEST, RESULTS, ROOT


def main():
    sel = load(RESULTS / "selection.json")
    with Run(
        RESULTS,
        "artefacts",
        "final",
        "encoder-numeric-check",
        model=sel["winner"],
        seed=sel["selected_seed"],
        device="cpu+cuda",
        examples=128,
        cache_used=True,
        rerun_reason="Diagnose cross-backend differences in raw-image CLI check",
    ) as run:
        torch.set_num_threads(4)
        rows = load(MANIFEST)
        all_rows = rows["train"] + rows["dev"] + rows["test"]
        cache = torch.load(CACHE, map_location="cpu", weights_only=True)
        selected, ck = from_checkpoint(RESULTS / "selected" / "model.pt", "cpu")
        weights = ResNet18_Weights.IMAGENET1K_V1
        net = resnet18(weights=weights).eval()
        net.fc = torch.nn.Identity()
        out = {}
        # Match the original 64-image batch containing the reported test image; also check a validation batch.
        for tag, offset in [
            ("validation", ((len(rows["train"]) + 63) // 64) * 64),
            ("reported_batch", ((len(rows["train"]) + len(rows["dev"])) // 64) * 64),
        ]:
            batch = all_rows[offset : offset + 64]
            image_tensors = []
            for row in batch:
                with Image.open(ROOT / row["image"]) as im:
                    image_tensors.append(weights.transforms()(im.convert("RGB")))
            x = torch.stack(image_tensors)
            words = tokens_tensor(batch, ck["vocab"])
            reference = cache["features"][offset : offset + len(batch)]
            details = {}
            with torch.inference_mode():
                raw_cpu = net.cpu()(x)
                base_prob = selected(words, reference).softmax(1)
                for key, tf32 in [
                    ("cuda_original_settings", True),
                    ("cuda_fp32", False),
                    ("cpu_fp32", False),
                ]:
                    torch.backends.cudnn.allow_tf32 = tf32
                    feature = raw_cpu if key == "cpu_fp32" else net.cuda()(x.cuda()).cpu()
                    probs = selected(words, feature).softmax(1)
                    z = dict(
                        max_feature_difference_from_cache=float((reference - feature).abs().max()),
                        max_feature_difference_from_cpu=float((raw_cpu - feature).abs().max()),
                        max_probability_difference_from_cache=float((base_prob - probs).abs().max()),
                        matching_labels=int((probs.argmax(1) == base_prob.argmax(1)).sum()),
                        n=len(batch),
                    )
                    if tag == "reported_batch":
                        idx = len(rows["train"]) + len(rows["dev"]) - offset
                        z["reported_post_probability_difference"] = float(
                            (base_prob[idx] - probs[idx]).abs().max()
                        )
                    details[key] = z
            out[tag] = details
        out["run_id"] = run.id
    dump(RESULTS / "encoder_precision.json", out)
    print(out, flush=True)


if __name__ == "__main__":
    main()
