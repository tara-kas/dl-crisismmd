"""Shared tokenisation, architecture and checkpoint loading for CrisisMMD Part B."""

import hashlib
import re
from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F

from prepare import LABELS

CONFIG = dict(
    max_tokens=64,
    min_frequency=2,
    embedding=128,
    kernels=[3, 4, 5],
    channels=64,
    image_dim=512,
    hidden=128,
    dropout=0.3,
    lr=0.001,
    batch=64,
    max_epochs=20,
    patience=3,
)
MODELS = ("text", "image", "fusion", "weighted")
URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
USER = re.compile(r"(?<!\w)@[\w_]+")
TOKENS = re.compile(r"<url>|<user>|[^\W_]+(?:['’][^\W_]+)*|[^\s\w]", re.UNICODE)


def tokenize(text):
    text = USER.sub(" <user> ", URL.sub(" <url> ", text.lower()))
    return TOKENS.findall(text.replace("#", ""))[: CONFIG["max_tokens"]]


def vocabulary(rows):
    counts = Counter(x for r in rows for x in tokenize(r["text"]))
    words = [
        t
        for t, n in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
        if n >= CONFIG["min_frequency"]
    ]
    return {t: i for i, t in enumerate(["<pad>", "<unk>"] + words)}


def tokens_tensor(rows, vocab):
    out = torch.zeros((len(rows), CONFIG["max_tokens"]), dtype=torch.long)
    for i, r in enumerate(rows):
        ids = [vocab.get(t, 1) for t in tokenize(r["text"])]
        if ids:
            out[i, : len(ids)] = torch.tensor(ids)
    return out


class Classifier(nn.Module):
    def __init__(self, name, num_words):
        super().__init__()
        if name not in MODELS:
            raise ValueError(name)
        self.name = name
        self.text = name != "image"
        self.image = name != "text"
        width = 0
        if self.text:
            self.embed = nn.Embedding(num_words, CONFIG["embedding"], padding_idx=0)
            self.convs = nn.ModuleList(
                nn.Conv1d(CONFIG["embedding"], CONFIG["channels"], k) for k in CONFIG["kernels"]
            )
            width += CONFIG["channels"] * len(CONFIG["kernels"])
        if self.image:
            width += CONFIG["image_dim"]
        self.head = nn.Sequential(
            nn.Linear(width, CONFIG["hidden"]),
            nn.ReLU(),
            nn.Dropout(CONFIG["dropout"]),
            nn.Linear(CONFIG["hidden"], len(LABELS)),
        )

    def forward(self, words, images):
        parts = []
        if self.text:
            lengths = (words != 0).sum(dim=1)
            x = self.embed(words).transpose(1, 2)
            for conv in self.convs:
                y = F.relu(conv(x))
                valid = (lengths - conv.kernel_size[0] + 1).clamp_min(1)
                mask = torch.arange(y.size(2), device=y.device)[None, :] >= valid[:, None]
                parts.append(y.masked_fill(mask[:, None, :], float("-inf")).amax(dim=2))
        if self.image:
            parts.append(images)
        return self.head(torch.cat(parts, dim=1))


def model_hash(model):
    h = hashlib.sha256()
    for v in model.state_dict().values():
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def from_checkpoint(path, device):
    info = torch.load(path, map_location="cpu", weights_only=True)
    if info["labels"] != LABELS or info["config"] != CONFIG:
        raise ValueError("Incompatible label order or configuration")
    model = Classifier(info["model"], len(info["vocab"]))
    model.load_state_dict(info["state_dict"])
    return model.to(device).eval(), info
