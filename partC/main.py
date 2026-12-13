"""Train fresh C2 models using the audited source/validation splits."""
import argparse
import json
from contextlib import nullcontext
import torch
from data_c2 import ROOT, SPLIT_DIR, make_loaders
from features import load_features
from models import BiLSTM, TextCNN, ImageClassifier, FusionModel
from train import fit, set_seed

MODELS = (
    'textcnn',
    'bilstm',
    'image',
    'fusion_textcnn',
    'fusion_textcnn_balanced',
    'fusion_bilstm',
    'fusion_bilstm_balanced'
)
OUT = ROOT / 'partC' / 'experiments'


def build_model(name, vocab_size):
    if name == 'textcnn':
        return TextCNN(vocab_size, 2), 'text'

    if name == 'bilstm':
        return BiLSTM(vocab_size, 2), 'text'

    if name == 'image':
        return ImageClassifier(), 'image'

    if name in ('fusion_textcnn', 'fusion_textcnn_balanced'):
        return FusionModel(TextCNN(vocab_size, 2)), 'fusion'

    if name in ('fusion_bilstm', 'fusion_bilstm_balanced'):
        return FusionModel(BiLSTM(vocab_size, 2)), 'fusion'

    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', choices=MODELS, required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, choices=range(1,21), default=20)
    ap.add_argument('--device', choices=['cpu','cuda','mps'], default='cpu')
    ap.add_argument('--run-type', choices=['debug','exploratory','final'], default='debug')
    ap.add_argument('--no-track', action='store_true')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--l1', type=float, default=1e-6)
    ap.add_argument('--l2', type=float, default=1e-3)

    a = ap.parse_args()
    a = ap.parse_args()
    if a.run_type == 'final' and (a.seed not in (0,1,2) or a.epochs != 20 or a.no_track):
        ap.error('Final runs require seeds 0/1/2, 20-epoch cap and tracking')
    OUT.mkdir(parents=True, exist_ok=True)
    if a.no_track:
        from datetime import datetime
        ctx = nullcontext({'exp_id': f'C-debug-{a.model}-s{a.seed}-{datetime.now():%Y%m%d-%H%M%S-%f}'})
    else:
        import tracking
        tracking.LOG_DIR = OUT
        tracking.LOG = OUT / 'experiment_log.csv'
        ctx = tracking.track_run(f'{a.model}-s{a.seed}', part='C', task='C2', stage='partC',
            run_type=a.run_type, model=a.model, seed=a.seed, batch_size=64,
            device=a.device, data_fraction=1.0, cache_used='yes', purpose='C2 source-event training')
    with ctx as run:
        set_seed(a.seed)
        feats = load_features()
        balanced = a.model.endswith('_balanced')
        train_loader, dev_loader, vocab = make_loaders(feats, a.seed, balanced)
        model, modality = build_model(a.model, len(vocab))
        out = OUT / run['exp_id']
        out.mkdir(exist_ok=False)
        (out / 'config.json').write_text(json.dumps({**vars(a), 'balanced': balanced,
            'split_manifest': json.loads((SPLIT_DIR / 'manifest.json').read_text())}, indent=2))
        run['n_examples'] = len(train_loader.dataset)
        summary = fit(model, train_loader, dev_loader, vocab, torch.device(a.device),
              modality, out, a.model, a.seed, 
              epochs=a.epochs,
              lr=a.lr,
              l1_lambda=a.l1,
              l2_lambda=a.l2)
        run.update({k: summary[k] for k in ('epochs_completed','best_epoch','val_macro_f1')})
        print(summary)


if __name__ == '__main__':
    main()
