"""C2: regroup the official Part A rows by disaster, not by old split."""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / 'partA'))
from data import SPLITS, IMAGES, LABELS, CrisisDataset, build_vocab

SPLIT_DIR = ROOT / 'partC' / 'splits'
CACHE = ROOT / 'data' / 'cache' / 'resnet18_features.npz'
EVENTS = {
    'train': ('harvey', 'irma', 'maria', 'iraq_iran', 'sri_lanka'),
    'dev': ('california',),
    'test': ('mexico',),
}
EXPECTED = {'train': 10399, 'dev': 1195, 'test': 1114}


def canonical_event(value):
    """Normalise known event-name variants; never silently guess an unknown event."""
    s = re.sub(r'[^a-z0-9]', '', str(value).lower())
    aliases = {'harvey': 'harvey', 'irma': 'irma', 'maria': 'maria',
               'iraqiran': 'iraq_iran', 'srilanka': 'sri_lanka',
               'california': 'california', 'mexico': 'mexico'}
    matches = [name for alias, name in aliases.items() if alias in s]
    if len(matches) != 1:
        raise ValueError(f'Unrecognised or ambiguous event: {value!r}')
    return matches[0]


def infer_event(row):
    # Prefer an explicit event field; otherwise use the image path's event folder.
    if 'event_name' in row and row['event_name']:
        return canonical_event(row['event_name'])
    if 'event' in row and row['event']:
        return canonical_event(row['event'])
    for component in str(row['image']).replace('\\', '/').split('/')[:-1]:
        try:
            return canonical_event(component)
        except ValueError:
            continue
    raise ValueError(f'Cannot identify event from image path: {row["image"]}')


def overlap_report(splits):
    rows = []
    for a, b in combinations(splits, 2):
        for col in ('tweet_id', 'image_id'):
            shared = sorted(set(splits[a][col]) & set(splits[b][col]))
            rows.append({'split_a': a, 'split_b': b, 'id_type': col,
                         'n_shared': len(shared), 'shared_ids': shared})
    return rows


def prepare_splits():
    """Run once before training. Audit raw membership and exclusions."""
    frames = []
    for old in ('train', 'dev', 'test'):
        path = SPLITS / f'task_informative_text_img_agreed_lab_{old}.tsv'
        df = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
        df['original_split'] = old
        frames.append(df)
    all_rows = pd.concat(frames, ignore_index=True)
    required = {'tweet_id', 'image_id', 'image', 'tweet_text', 'label'}
    if not required.issubset(all_rows):
        raise ValueError(f'Missing columns: {required - set(all_rows)}')
    if (all_rows[['tweet_id', 'image_id']] == '').any().any():
        raise ValueError('Blank tweet/image identifiers')
    all_rows['event_c2'] = all_rows.apply(infer_event, axis=1)
    all_rows['y'] = all_rows['label'].map(LABELS)
    if all_rows['y'].isna().any():
        raise ValueError('Unexpected informativeness labels')
    all_rows['y'] = all_rows['y'].astype(int)
    raw = {s: all_rows[all_rows.event_c2.isin(events)].copy()
           for s, events in EVENTS.items()}
    if sum(map(len, raw.values())) != len(all_rows):
        raise ValueError('Some rows were not assigned to an event split')
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    (SPLIT_DIR / 'manifest.json').unlink(missing_ok=True)
    with np.load(CACHE, allow_pickle=False) as z:
        ids = z['ids'].astype(str)
        feats = z['feats']
        if feats.shape != (len(ids), 512) or len(set(ids)) != len(ids):
            raise ValueError('Unexpected cache shape or duplicate image IDs')
        valid_ids = set(ids[np.isfinite(feats).all(axis=1)])
    clean, stats, excluded = {}, [], []
    for s, df in raw.items():
        present = df['image'].map(lambda p: (IMAGES / p).is_file())
        cached = df['image_id'].isin(valid_ids)
        keep = present & cached
        clean[s] = df[keep].reset_index(drop=True)
        bad = df[~keep].copy()
        bad['new_split'] = s
        bad['missing_file'] = ~present[~keep]
        bad['missing_or_invalid_cache'] = ~cached[~keep]
        excluded.append(bad)
        stats.append({'split': s, 'expected_raw': EXPECTED[s], 'raw': len(df),
                      'retained': int(keep.sum()), 'excluded': int((~keep).sum())})
    audit = {'counts': stats, 'raw_overlap': overlap_report(raw),
             'retained_overlap': overlap_report(clean),
             'duplicate_pairs': {s: int(df.duplicated(['tweet_id','image_id']).sum())
                                 for s, df in clean.items()}}
    (SPLIT_DIR / 'audit.json').write_text(json.dumps(audit, indent=2))
    pd.concat(excluded, ignore_index=True).to_csv(SPLIT_DIR / 'excluded.csv', index=False)
    print(pd.DataFrame(stats).to_string(index=False))
    if any(r['raw'] != r['expected_raw'] for r in stats):
        raise RuntimeError('Raw counts differ from brief. Inspect audit.json and event mapping.')
    if any(r['n_shared'] for r in audit['raw_overlap']):
        raise RuntimeError('Cross-event ID overlap detected. Inspect audit.json; agree a leakage policy before training.')
    if any(audit['duplicate_pairs'].values()):
        raise RuntimeError('Repeated tweet-image pairs detected. Inspect audit.json before training.')
    if any(df.empty for df in clean.values()):
        raise RuntimeError('Empty split after exclusions')
    for s, df in clean.items():
        df.to_csv(SPLIT_DIR / f'{s}.tsv', sep='\t', index=False)
    counts = pd.concat([df.assign(split=s) for s, df in clean.items()])
    counts.groupby(['split','event_c2','label']).size().rename('n').reset_index().to_csv(
        SPLIT_DIR / 'event_counts.csv', index=False)
    manifest = {s: hashlib.sha256((SPLIT_DIR / f'{s}.tsv').read_bytes()).hexdigest()
                for s in EVENTS}
    (SPLIT_DIR / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print('Saved verified C2 splits:', SPLIT_DIR)


def load_c2_split(split):
    if split not in EVENTS:
        raise ValueError(split)
    manifest = json.loads((SPLIT_DIR / 'manifest.json').read_text())
    path = SPLIT_DIR / f'{split}.tsv'
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[split]:
        raise RuntimeError('Split changed after preparation; rerun audit')
    df = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    df['y'] = df['y'].astype(int)
    return df


def make_loaders(feats, seed, balanced=False, batch_size=64):
    train_df, dev_df = load_c2_split('train'), load_c2_split('dev')
    vocab = build_vocab(train_df['tweet_text'])
    train_ds = CrisisDataset(train_df, vocab, feats)
    dev_ds = CrisisDataset(dev_df, vocab, feats)
    g = torch.Generator().manual_seed(seed)
    if balanced:
        counts = train_df['event_c2'].value_counts()
        weights = torch.tensor(train_df['event_c2'].map(1 / counts).to_numpy(), dtype=torch.double)
        sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True, generator=g)
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)
    return train_loader, DataLoader(dev_ds, batch_size=batch_size), vocab


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-track', action='store_true', help='Debug only')
    args = parser.parse_args()
    if args.no_track:
        prepare_splits()
    else:
        import tracking
        tracking.LOG_DIR = ROOT / 'partC' / 'experiments'
        tracking.LOG = tracking.LOG_DIR / 'experiment_log.csv'
        with tracking.track_run('prepare', part='C', task='C2', stage='partC',
                                run_type='final', model='n/a', purpose='Regroup and audit event splits',
                                cache_used='yes', device='cpu', seed='n/a', epochs_completed=0,
                                data_fraction=1.0) as run:
            prepare_splits()
            run['n_examples'] = sum(EXPECTED.values())
