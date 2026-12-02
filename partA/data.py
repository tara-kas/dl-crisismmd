# data loading and text processing
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

# get raw data
ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "data/splits/crisismmd_datasplit_agreed_label"
IMAGES = ROOT / "data/images_extract/CrisisMMD_v2.0"
LABELS = {"not_informative":0, "informative":1}  
MAX_LEN = 64

def load_split(split):      # split: "train", "val", or "test"
    df = pd.read_csv(SPLITS / f"task_informative_text_img_agreed_lab_{split}.tsv",
                     sep="\t", dtype=str, keep_default_na=False)    # dtype=str keeps ids as strings
    df = df[df["image"].map(lambda p: (IMAGES / p).exists())]       # drop missing images
    df["y"] = df["label"].map(LABELS)
    return df.reset_index(drop=True)

def tokenise(text):     # lowercase the text, turn the URLs and mentions into url and user tokens
    text = text.lower()
    text = re.sub(r"https?://\S+", " <url> ", text)
    text = re.sub(r"@\w+", " <user> ", text)
    return re.findall(r"<url>|<user>|[a-z0-9]+", text)

def build_vocab(train_text, min_freq=2):
    counts = Counter(w for t in train_text for w in tokenise(t))   # tracks how many times each item appears
    words = sorted(w for w, c in counts.items() if c >= min_freq)
    return {w: i for i, w in enumerate(["<pad>","<unk>"] + words)}  # pad=0 to make every tweet the same length, unknown word=1

def encode(text, vocab):
    ids = [vocab.get(w,1) for w in tokenise(text)[:MAX_LEN]] or [1]     #empty tweet = one <unk>
    return ids + [0] * (MAX_LEN - len(ids))

class CrisisDataset(Dataset):
    def __init__(self, df, vocab, feats):   # feats are {image_id 512-d numpy vector}
        self.df = df
        self.text = torch.tensor([encode(t, vocab) for t in df["tweet_text"]])
        self.img = torch.tensor(np.stack([feats[i] for i in df["image_id"]]), dtype=torch.float32)
        self.y = torch.tensor(df["y"].values)
        
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, i):
        return self.text[i], self.img[i], self.y[i]
    

def make_loaders(feats, seed, batch_size=64):
    train, val, test = load_split("train"), load_split("dev"), load_split("test")
    vocab = build_vocab(train["tweet_text"])    # for train only
    g = torch.Generator().manual_seed(seed)
    return (        # feats is the {image_id: vector} dict that features.py produces
        DataLoader(CrisisDataset(train, vocab, feats), batch_size, shuffle=True, generator=g),
        DataLoader(CrisisDataset(val, vocab, feats), batch_size),
        DataLoader(CrisisDataset(test, vocab, feats), batch_size),
        vocab
    )
