# the feature extractor for the image side only 
# extract frozen ResNet18 features once and cache them

import sys
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18

from data import IMAGES, ROOT, SPLITS

CACHE = ROOT / "data/cache/resnet18_features.npz"

class ImageDataset(Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform
        
    def __len__(self):
        return len(self.paths)
    
    def __getitem__(self, i):
        return self.transform(Image.open(IMAGES / self.paths[i]).convert("RGB"))
    

def extract(limit=None):
    # evert image used by any split of either task, each listed once
    df = pd.concat(pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False)
                    for f in sorted(SPLITS.glob("task_*_agreed_lab_*.tsv")))     
                    # ^gets all 6 tsvs, 3 splits for each of the 2 tasks then concats them
    
    df = df.drop_duplicates("image_id")
    df = df[df["image"].map(lambda p: (IMAGES / p).exists())][:limit]  # drop rows whose image files don't exist; 
    # limit=None means the slice keeps everything after drop
    
    weights = ResNet18_Weights.IMAGENET1K_V1    # the pretrained weights, then build network
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()      # drop the 1000-class layer to a 512D output
    model.eval()                        # evaluation mode
    for p in model.parameters():
        p.requires_grad = False         # frozen!
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    
    loader = DataLoader(ImageDataset(list(df["image"]), weights.transforms()),
                        batch_size=64, num_workers=2)   # keep order: no shuffle
    
    out = []
    with torch.no_grad():
        for n, x in enumerate(loader, 1):
            out.append(model(x.to(device)).cpu().numpy())
            print(f"\rbatch {n}/{len(loader)}", end="")
    feats = np.concatenate(out)
    
    assert feats.shape == (len(df), 512) and np.isfinite(feats).all()
    out_path = CACHE if limit is None else CACHE.with_name(f"resnet18_features_debug{limit}.npz")  # debug never overwrites the real cache
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, ids=df["image_id"].to_numpy(dtype=str), feats=feats)    # writes ids and matrix into cache file
    print(f"\nsaved {feats.shape} to {out_path}")
    return len(df), device


def load_features():
    """return {image_id (str): 512-d float32 vector}, the format data.py expects."""
    z = np.load(CACHE)
    return dict(zip(z["ids"].tolist(), z["feats"]))
    
    
if __name__ == "__main__":
    from tracking import track_run
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    # images are shared by both tasks (and Part C), so this one run is logged once, as its own stage
    with track_run("feat", part="A", task="both (shared image cache)", stage="feature_extraction",
                   run_type="final" if limit is None else "debug", model="resnet18-frozen-imagenet1k_v1",
                   seed="n/a (deterministic, no training)", batch_size=64, epochs_completed=0,
                   data_fraction=1.0 if limit is None else f"first {limit} images",
                   purpose="cache 512-d image features once so no model re-runs ResNet",
                   cache_used="no: generating the cache", val_macro_f1="n/a", test_macro_f1="n/a") as run:
        run["n_examples"], run["device"] = extract(limit=limit)
    
