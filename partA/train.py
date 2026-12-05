import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import f1_score, accuracy_score

# reproducibility
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def forward_batch(model, text, images, modality, device):
    if modality == 'text':
        return model(text.to(device))
    if modality == 'image':
        return model(images.to(device))
    if modality == 'fusion':
        return model(text.to(device), images.to(device))
    raise ValueError(f'Unknown modality: {modality}')


def train_epoch(model, loader, optimizer, criterion, device,
                modality, l1_lambda=0.0):
    model.train()
    ce_sum, l1_sum = 0.0, 0.0
    for text, images, labels in loader:
        labels = labels.to(device, dtype=torch.long)
        optimizer.zero_grad()
        logits = forward_batch(model, text, images, modality, device)
        ce = criterion(logits, labels)
        loss = ce
        if l1_lambda > 0:
            l1 = l1_lambda * sum(p.abs().sum() for p in model.parameters()
                                 if p.requires_grad)
            loss = ce + l1
            l1_sum += l1.item() * labels.size(0)
        loss.backward()
        optimizer.step()
        ce_sum += ce.item() * labels.size(0)
    n = len(loader.dataset)
    # cross-entropy is comparable with val_loss; the L1 term is logged on its own
    return ce_sum / n, l1_sum / n


@torch.no_grad()
def validate(model, loader, criterion, device, modality):
    model.eval()
    total_loss = 0.0
    predictions, targets = [], []
    for text, images, labels in loader:
        labels = labels.to(device, dtype=torch.long)
        logits = forward_batch(model, text, images, modality, device)
        loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        targets.extend(labels.cpu().tolist())
    return {
        'val_loss': total_loss / len(loader.dataset),
        'val_macro_f1': f1_score(targets, predictions, labels=[0, 1],
                                 average='macro', zero_division=0),
        'val_accuracy': accuracy_score(targets, predictions),
    }


def fit(model, train_loader, val_loader, vocab, device, modality,
        output_dir, model_name, seed, epochs=20, patience=3,
        lr=1e-3, l1_lambda=0.0, l2_lambda=0.0):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr,
                                 weight_decay=l2_lambda)
    best_f1 = -float('inf')
    best_epoch = 0
    stale_epochs = 0
    history = []
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        train_ce, train_l1 = train_epoch(model, train_loader, optimizer, criterion,
                                         device, modality, l1_lambda)
        metrics = validate(model, val_loader, criterion, device, modality)
        history.append({'epoch': epoch, 'train_ce': train_ce,
                        'train_l1': train_l1, 'train_total': train_ce + train_l1,
                        **metrics})
        score = metrics['val_macro_f1']
        print(f'Epoch {epoch:02d} | train CE {train_ce:.4f} | '
              f'L1 {train_l1:.4f} | '
              f'val loss {metrics["val_loss"]:.4f} | macro-F1 {score:.4f}')
        if score > best_f1:
            best_f1, best_epoch = score, epoch
            stale_epochs = 0
            torch.save({'model_state_dict': model.state_dict(),
                        'model_name': model_name, 'modality': modality,
                        'seed': seed, 'vocab': vocab, 'best_epoch': best_epoch,
                        'val_macro_f1': float(best_f1), 'num_classes': 2},
                       output_dir / 'best.pt')
        else:
            stale_epochs += 1
        pd.DataFrame(history).to_csv(output_dir / 'history.csv', index=False)
        if stale_epochs >= patience:
            print(f'Early stopping at epoch {epoch}')
            break

    summary = {'model': model_name, 'seed': seed,
               'epochs_completed': len(history), 'best_epoch': best_epoch,
               'val_macro_f1': float(best_f1), 'trainable_parameters': n_params,
               'training_time_s': time.perf_counter() - start,
               'lr': lr, 'l1_lambda': l1_lambda, 'l2_lambda': l2_lambda,
               'batch_size': train_loader.batch_size, 'max_epochs': epochs,
               'patience': patience, 'device': str(device)}
    pd.DataFrame([summary]).to_csv(output_dir / 'summary.csv', index=False)
    return summary
