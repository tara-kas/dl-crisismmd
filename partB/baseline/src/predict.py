"""Predict a five-class distribution with the submitted checkpoint on CPU or CUDA."""

import argparse
import json
import torch
from PIL import Image
from torchvision.models import resnet18, ResNet18_Weights
from model import from_checkpoint, tokens_tensor
from prepare import LABELS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="results/selected/model.pt")
    p.add_argument("--text", required=True)
    inp = p.add_mutually_exclusive_group(required=True)
    inp.add_argument("--image", help="Local image file")
    inp.add_argument("--image-id", help="Look up this image in the supplied feature cache")
    p.add_argument("--cache", default="data/resnet18_v1.pt")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = p.parse_args()
    model, ck = from_checkpoint(args.checkpoint, args.device)
    words = tokens_tensor([{"text": args.text}], ck["vocab"]).to(args.device)
    with torch.inference_mode():
        if args.image_id:
            c = torch.load(args.cache, map_location="cpu", weights_only=True)
            if c["manifest_sha256"] != ck["manifest_sha256"]:
                raise ValueError("Feature cache does not match checkpoint")
            image = c["features"][c["ids"].index(args.image_id)].reshape(1, -1).to(args.device)
        else:
            w = ResNet18_Weights.IMAGENET1K_V1
            if args.device == "cuda":
                torch.backends.cudnn.allow_tf32 = True
                torch.backends.cudnn.benchmark = False
            encoder = resnet18(weights=w)
            encoder.fc = torch.nn.Identity()
            encoder.eval().to(args.device)
            with Image.open(args.image) as im:
                image = encoder(w.transforms()(im.convert("RGB")).unsqueeze(0).to(args.device))
        if args.device == "cuda":
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
        probs = model(words, image).softmax(1)[0].cpu().tolist()
    print(
        json.dumps(
            {
                "label": LABELS[max(range(5), key=probs.__getitem__)],
                "probabilities": dict(zip(LABELS, probs)),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
