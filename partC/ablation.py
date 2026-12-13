"""C2 modality ablations: train fresh balanced fusion models, then evaluate separately.
Place in partC/ alongside data_c2.py. Run --help for options.
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

# Import data_c2 first: it adds partA to the module search path.
from data_c2 import ROOT, SPLIT_DIR, make_loaders, load_c2_split, CrisisDataset, build_vocab
from features import load_features
from models import BiLSTM, TextCNN, FusionModel
from train import fit, set_seed
from evaluate import compute_metrics
from eval_comparison import predict_with_probabilities, save_predictions, flatten_metrics
import tracking

OUT = ROOT / 'partC' / 'experiments'
BASES = ('fusion_bilstm_balanced', 'fusion_textcnn_balanced')
ABLATIONS = ('no_image', 'no_text')
MODELS = tuple(f'{base}_{ab}' for base in BASES for ab in ABLATIONS)
SEEDS = (0, 1, 2)


class AblatedFusion(FusionModel):
    """Keep the original fusion MLP and zero one representation before concatenation."""
    def __init__(self, text_model, ablation):
        super().__init__(text_model)
        self.ablation = ablation
        if ablation not in ABLATIONS:
            raise ValueError(ablation)

    def forward(self, text, image_features):
        text_features = self.text_projection(self.text_model.extract_features(text))
        if self.ablation == 'no_image':
            image_features = torch.zeros_like(image_features)
        else:
            text_features = torch.zeros_like(text_features)
        return self.mlp(torch.cat((image_features, text_features), dim=1))


def build_model(name, vocab_size):
    if name not in MODELS:
        raise ValueError(name)
    encoder = BiLSTM if name.startswith('fusion_bilstm') else TextCNN
    ablation = 'no_image' if name.endswith('_no_image') else 'no_text'
    return AblatedFusion(encoder(vocab_size, 2), ablation)


def manifest():
    return json.loads((SPLIT_DIR / 'manifest.json').read_text())


def train_one(args, name, seed):
    with tracking.track_run(f'{name}-s{seed}', part='C', task='C2', stage='partC',
                            run_type=args.run_type, model=name, seed=seed, batch_size=64,
                            device=args.device, data_fraction=1.0, cache_used='yes',
                            purpose='C2 balanced fusion modality ablation') as run:
        set_seed(seed)
        feats = load_features()
        train_loader, dev_loader, vocab = make_loaders(feats, seed, balanced=True)
        model = build_model(name, len(vocab))
        path = OUT / run['exp_id']
        path.mkdir(exist_ok=False)
        config = dict(model=name, seed=seed, balanced=True, ablation=model.ablation,
                      device=args.device, epochs=args.epochs, run_type=args.run_type,
                      lr=args.lr, l1=args.l1, l2=args.l2, split_manifest=manifest())
        (path / 'config.json').write_text(json.dumps(config, indent=2))
        run['n_examples'] = len(train_loader.dataset)
        summary = fit(model, train_loader, dev_loader, vocab, torch.device(args.device),
                      'fusion', path, name, seed, epochs=args.epochs, patience=3,
                      lr=args.lr, l1_lambda=args.l1, l2_lambda=args.l2)
        run.update({k: summary[k] for k in ('epochs_completed', 'best_epoch', 'val_macro_f1')})


def select_runs(args):
    log = pd.read_csv(OUT / 'experiment_log.csv', dtype={'seed': str})
    log = log[(log.part == 'C') & (log.task == 'C2') & (log.stage == 'partC') &
              (log.run_type == 'final') & (log.status == 'completed')]
    selected = []
    current_manifest = manifest()
    for name in MODELS:
        for seed in SEEDS:
            rows = log[(log.model == name) & (log.seed == str(seed))].sort_values('exp_id', ascending=False)
            for _, row in rows.iterrows():
                path = OUT / row.exp_id
                if not all((path / f).is_file() for f in ('config.json', 'summary.csv', 'best.pt')):
                    continue
                cfg = json.loads((path / 'config.json').read_text())
                summary = pd.read_csv(path / 'summary.csv').iloc[0].to_dict()
                if (cfg['split_manifest'] != current_manifest or not cfg['balanced'] or
                    int(summary['max_epochs']) != 20 or int(summary['patience']) != 3 or
                    int(summary['batch_size']) != 64 or
                    not all(np.isclose(summary[k], v, rtol=1e-7, atol=0) for k, v in
                            [('lr', args.lr), ('l1_lambda', args.l1), ('l2_lambda', args.l2)])):
                    continue
                selected.append((row.to_dict(), path, summary))
                print('Selected:', path.name)
                break
            else:
                raise RuntimeError(f'No matching completed final ablation: {name}, seed {seed}')
    return selected


def evaluate_all(args):
    selected = select_runs(args)
    median = {name: sorted([r for r in selected if r[0]['model'] == name],
                           key=lambda r: (r[2]['val_macro_f1'], int(r[0]['seed'])))[1][1].name
              for name in MODELS}
    # Choose runs and representative matrices before opening held-out test data.
    test = load_c2_split('test')
    feats = load_features()
    vocab = build_vocab(load_c2_split('train')['tweet_text'])
    loader = DataLoader(CrisisDataset(test, vocab, feats), batch_size=64)
    device = torch.device(args.device)
    output = OUT / 'comparison_ablation'
    cm_dir = output / 'confusion_matrices'
    cm_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for row, path, summary in selected:
        ckpt = torch.load(path / 'best.pt', map_location=device, weights_only=True)
        name = row['model']
        if (ckpt['model_name'] != name or int(ckpt['seed']) != int(row['seed']) or
            ckpt['vocab'] != vocab or not np.isclose(ckpt['val_macro_f1'], summary['val_macro_f1'])):
            raise RuntimeError(f'Checkpoint mismatch: {path}')
        model = build_model(name, len(vocab)).to(device)
        model.load_state_dict(ckpt['model_state_dict'])
        y, pred, probs = predict_with_probabilities(model, loader, 'fusion', device)
        metrics = compute_metrics(y, pred)
        metrics.update(model=name, seed=int(row['seed']), val_macro_f1=ckpt['val_macro_f1'])
        (path / 'test_metrics.json').write_text(json.dumps(metrics, indent=2))
        save_predictions(test, y, pred, probs, path / 'test_predictions.csv')
        is_median = path.name == median[name]
        if is_median:
            pd.DataFrame(metrics['confusion_matrix'], index=['true_not_informative','true_informative'],
                         columns=['pred_not_informative','pred_informative']).to_csv(cm_dir / f'{name}.csv')
        results.append({**summary, **flatten_metrics(metrics), 'run_dir': path.name,
                        'energy_kwh': row.get('energy_kwh'), 'emissions_kg': row.get('emissions_kg'),
                        'runtime_s': row.get('runtime_s'), 'median_validation_run': is_median})
    df = pd.DataFrame(results)
    df.to_csv(output / 'results_per_run.csv', index=False)
    cols = ['test_macro_f1','test_accuracy','informative_precision','informative_recall',
            'val_macro_f1','trainable_parameters','training_time_s','energy_kwh','emissions_kg','runtime_s']
    summary = df.groupby('model')[cols].agg(['mean','std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary.to_csv(output / 'results_summary.csv')
    print(summary.to_string())
    return len(test) * len(results)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--evaluate', action='store_true', help='Evaluate all 12 final ablation checkpoints on Mexico')
    ap.add_argument('--model', choices=MODELS, help='Train only this configuration (default: all four)')
    ap.add_argument('--seed', type=int, choices=SEEDS, help='Train only this seed (default: all three)')
    ap.add_argument('--device', choices=['cpu','cuda','mps'], default='cpu')
    ap.add_argument('--epochs', type=int, choices=range(1,21), default=20)
    ap.add_argument('--run-type', choices=['debug','exploratory','final'], default='final')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--l1', type=float, default=1e-6)
    ap.add_argument('--l2', type=float, default=1e-3)
    args = ap.parse_args()
    if args.run_type == 'final' and args.epochs != 20:
        ap.error('Final training requires the 20-epoch cap')
    if args.evaluate and (args.model is not None or args.seed is not None):
        ap.error('Evaluation requires all four configurations and three seeds')
    OUT.mkdir(parents=True, exist_ok=True)
    tracking.LOG_DIR, tracking.LOG = OUT, OUT / 'experiment_log.csv'
    if args.evaluate:
        with tracking.track_run('eval-ablation', part='C', task='C2', stage='evaluation',
                                run_type='final', model='all-C2-ablations', seed='multiple',
                                device=args.device, batch_size=64, epochs_completed=0,
                                data_fraction=1.0, cache_used='yes', purpose='Final ablation evaluation') as run:
            run['n_examples'] = evaluate_all(args)
    else:
        for name in ((args.model,) if args.model else MODELS):
            for seed in ((args.seed,) if args.seed is not None else SEEDS):
                train_one(args, name, seed)


if __name__ == '__main__':
    main()
