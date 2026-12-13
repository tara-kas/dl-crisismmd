"""Evaluate only completed final C2 runs, after all settings are fixed."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from data_c2 import ROOT, SPLIT_DIR, load_c2_split, CrisisDataset, build_vocab
from features import load_features
from main import MODELS, OUT, build_model
from evaluate import compute_metrics
from eval_comparison import predict_with_probabilities, save_predictions, flatten_metrics


def evaluate_all(device):
    log = pd.read_csv(OUT / 'experiment_log.csv')
    log = log[(log.part == 'C') & (log.task == 'C2') & (log.stage == 'partC') &
              (log.run_type == 'final') & (log.status == 'completed') & log.model.isin(MODELS)].copy()
    log['seed'] = log.seed.astype(int)
    manifest = json.loads((SPLIT_DIR / 'manifest.json').read_text())
    selected = []
    for model in MODELS:
        for seed in (0,1,2):
            rows = log[(log.model == model) & (log.seed == seed)]

            if len(rows) == 0:
                raise RuntimeError(
                    f'No completed final run: {model}, seed {seed}'
                )

            if len(rows) > 1:
                rows = rows.sort_values('exp_id', ascending=False)

                print(f'Multiple runs found for {model}, seed {seed}')
                print(f'Selected: {rows.iloc[0]["exp_id"]}')

                for exp_id in rows.iloc[1:]['exp_id']:
                    print(f'Ignored:  {exp_id}')

                rows = rows.iloc[:1]
                   
            row = rows.iloc[0].to_dict()
            path = OUT / row['exp_id']
            config = json.loads((path / 'config.json').read_text())
            if config['split_manifest'] != manifest:
                raise RuntimeError(f'Split manifest mismatch: {path}')
            summary = pd.read_csv(path / 'summary.csv').iloc[0].to_dict()
            selected.append((row, path, summary))
    median = {m: sorted([x for x in selected if x[0]['model'] == m],
                        key=lambda x: (x[2]['val_macro_f1'], x[0]['seed']))[1][1].name for m in MODELS}
    # Only now load the held-out Mexico test rows.
    test = load_c2_split('test')
    feats = load_features()
    expected_vocab = build_vocab(load_c2_split('train')['tweet_text'])
    results = []
    output = OUT / 'comparison'
    output.mkdir(exist_ok=True)
    cm_dir = output / 'confusion_matrices'
    cm_dir.mkdir(exist_ok=True)
    for row, path, summary in selected:
        ckpt = torch.load(path / 'best.pt', map_location=device, weights_only=True)
        if (ckpt['model_name'] != row['model'] or ckpt['seed'] != row['seed'] or
            ckpt['vocab'] != expected_vocab or not np.isclose(ckpt['val_macro_f1'], summary['val_macro_f1'])):
            raise RuntimeError(f'Checkpoint mismatch: {path}')
        model, modality = build_model(row['model'], len(ckpt['vocab']))
        model.load_state_dict(ckpt['model_state_dict'])
        loader = DataLoader(CrisisDataset(test, ckpt['vocab'], feats), batch_size=64)
        y, pred, probs = predict_with_probabilities(model.to(device), loader, modality, device)
        m = compute_metrics(y, pred)
        m.update(model=row['model'], seed=int(row['seed']), val_macro_f1=ckpt['val_macro_f1'])
        (path / 'test_metrics.json').write_text(json.dumps(m, indent=2))
        save_predictions(test, y, pred, probs, path / 'test_predictions.csv')
        is_median = path.name == median[row['model']]
        if is_median:
            pd.DataFrame(m['confusion_matrix'], index=['true_not_informative','true_informative'],
                         columns=['pred_not_informative','pred_informative']).to_csv(cm_dir / f"{row['model']}.csv")
        results.append({**summary, **flatten_metrics(m), 'run_dir': path.name,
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
    ap.add_argument('--device', choices=['cpu','cuda','mps'], default='cpu')
    args = ap.parse_args()
    import tracking
    tracking.LOG_DIR = OUT
    tracking.LOG = OUT / 'experiment_log.csv'
    with tracking.track_run('eval-c2', part='C', task='C2', stage='evaluation', run_type='final',
                            model='all-C2', seed='multiple', device=args.device, batch_size=64,
                            epochs_completed=0, data_fraction=1.0, cache_used='yes', purpose='Final Mexico evaluation') as run:
        run['n_examples'] = evaluate_all(torch.device(args.device))


if __name__ == '__main__':
    main()
