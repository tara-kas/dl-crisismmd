"""Build a deterministic 128-dimensional lexical initialization from B's training text."""

import hashlib
import math
from collections import Counter

import numpy as np
import torch
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from threadpoolctl import threadpool_limits

from energy import Run, load
from model import CONFIG, tokenize, vocabulary
from prepare import MANIFEST
from train import atomic_save


def build(root):
    path = root / "lexical_init.pt"
    if path.exists():
        return path
    with Run(root, "development", "exploratory", "train-only-lexical-initialization", device="cpu",
             model="training-corpus word embeddings", examples=6126, cache_used=False) as run:
        rows = load(MANIFEST)["train"]
        vocab = vocabulary(rows)
        docs = {}
        for r in rows:
            if docs.setdefault(r["tweet_id"], r["text"]) != r["text"]:
                raise ValueError("Conflicting text for a training tweet ID")
        indptr, indices, counts = [0], [], []
        for tweet in docs.values():
            frequencies = Counter(vocab[w] for w in tokenize(tweet) if w in vocab and vocab[w] >= 2)
            for word, count in sorted(frequencies.items()):
                indices.append(word)
                counts.append(count)
            indptr.append(len(indices))
        terms = csr_matrix((counts, indices, indptr), shape=(len(docs), len(vocab)), dtype=np.float32)
        dim = CONFIG["embedding"]
        run.phase("variable")
        with threadpool_limits(limits=4):
            tfidf = TfidfTransformer(sublinear_tf=True).fit_transform(terms)
            factors = TruncatedSVD(n_components=dim, n_iter=7, random_state=1701)
            vectors = torch.from_numpy(factors.fit_transform(tfidf.T.tocsr()).copy()).float()
        norm = vectors.norm(dim=1)
        valid = norm > 1e-7
        valid[:2] = False
        vectors[valid] = vectors[valid] / norm[valid, None] * math.sqrt(dim)
        if not torch.isfinite(vectors).all():
            raise ValueError("Nonfinite training-corpus word vector")
        run.phase("fixed")
        run.meta.update(unique_training_tweets=len(docs), initialized_words=int(valid.sum()),
                        vocabulary_size=len(vocab), dimensions=dim)
        atomic_save(dict(vocab=vocab, vectors=vectors, valid=valid, train_pairs=len(rows),
                         unique_training_tweets=len(docs), fit_split="train", method="TF-IDF + truncated SVD",
                         manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest()), path)
    return path
