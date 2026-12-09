"""Read-only provenance replay of the existing Part B checkpoints on both annotation texts."""
import csv
import hashlib
import io
import json
import os
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
base, study, work = (Path(x).resolve() for x in sys.argv[1:4])
os.chdir(base)
sys.path.insert(0, str(base / "src"))
import torch
from sklearn.metrics import f1_score
from energy import Run, dump, load
from model import from_checkpoint, tokens_tensor, vocabulary
from prepare import LABELS, MANIFEST, CACHE
from train import predict, seed_all

archive = work / 'crisismmd_datasplit_agreed_label.zip'
archive_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
assert archive_sha == '32f2203bbf0545057be2c6d5c95636cfb5032aef58d0f57e04c5dfac246843ff'
device = 'cuda'
rows_out = []
with Run(work, 'verification', 'exploratory', 'data-source-frozen-model-replay',
         model='archived and updated frozen B1-B4', device=device, examples=1953,
         cache_used=True, inference_only=True, archive_sha256=archive_sha) as meter:
    seed_all(0)
    hist=load(MANIFEST)
    cache=torch.load(CACHE,map_location='cpu',weights_only=True)
    assert cache['manifest_sha256']==hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    lookup={key:idx for idx,key in enumerate(cache['ids'])}
    canonical={}
    flags={}
    with ZipFile(archive) as z:
        for split in ('train','dev','test'):
            fn=f'crisismmd_datasplit_agreed_label/task_humanitarian_text_img_agreed_lab_{split}.tsv'
            with io.TextIOWrapper(z.open(fn), encoding='utf-8-sig', newline='') as stream:
                ts=list(csv.DictReader(stream,delimiter='\t',quoting=csv.QUOTE_NONE))
            canonical[split]=[]
            flags[split]=[]
            for a,b in zip(hist[split],ts,strict=True):
                assert (a['tweet_id'],a['image_id'],a['image'],a['label'])==(b['tweet_id'],b['image_id'],b['image'].removeprefix('./'),b['label'])
                assert a['text'].replace('"','')==b['tweet_text'].replace('"','')
                canonical[split].append(dict(a,text=b['tweet_text']))
                flags[split].append(a['text']!=b['tweet_text'])
    vocab=vocabulary(hist['train'])
    new_vocab=vocabulary(canonical['train'])
    all_values={}
    token_stats={}
    for split in ('train','dev','test'):
        a=tokens_tensor(hist[split],vocab)
        b=tokens_tensor(canonical[split],vocab)
        tnew=tokens_tensor(canonical[split],new_vocab)
        token_stats[split]={'rows':len(a),'different_text':sum(flags[split]),
          'different_tokens_same_vocabulary': (a!=b).any(1).sum().item(),
          'different_encoded_rows_if_rebuilding_vocabulary':(a!=tnew).any(1).sum().item()}
        if split in ('dev','test'):
            pics=cache['features'][[lookup[r['image_id']] for r in hist[split]]].to(device)
            y=torch.tensor([LABELS.index(r['label']) for r in hist[split]]).to(device)
            all_values[split]=((a.to(device),pics,y),(b.to(device),pics,y))
    names={'B1':'text','B2':'image','B3':'fusion','B4':'weighted'}
    for version in ('original','updated'):
        for group,name in names.items():
            for seed in range(3):
                ddir=base/'results'/'runs'/f'{name}-s{seed}'
                path=ddir/'model.pt' if version=='original' else study/'suite'/'models'/f'{group}-s{seed}.pt'
                ck,info=from_checkpoint(path,device)
                assert info['vocab']==vocab and info['manifest_sha256']==cache['manifest_sha256']
                for split,(v1,v2) in all_values.items():
                    meter.phase('variable')
                    old_logits=predict(ck,v1)
                    new_logits=predict(ck,v2)
                    a=old_logits.argmax(1).numpy()
                    b=new_logits.argmax(1).numpy()
                    y=v1[2].cpu().numpy()
                    d=(old_logits.softmax(1)-new_logits.softmax(1)).abs().max(1).values.numpy()
                    assert all(flags[split][i] for i in (a!=b).nonzero()[0])
                    if split=='test':
                        preds=ddir/'test_predictions.csv' if version=='original' else study/'final_test'/'runs'/f'{name}-s{seed}'/'test_predictions.csv'
                        with preds.open(encoding='utf-8',newline='') as f:
                            for r,oldrow,j in zip(csv.DictReader(f),hist[split],a,strict=True):
                                assert (r['tweet_id'],r['image_id'],r['true'],r['predicted'])==(oldrow['tweet_id'],oldrow['image_id'],oldrow['label'],LABELS[j])
                    row=dict(version=version,model=group,seed=seed,split=split,
                        changed_predictions=int((a!=b).sum()),changed_prob_rows_above_1e_6=int((d>1e-6).sum()),
                        max_abs_probability_delta=float(d.max()),
                        previous_macro_f1=float(f1_score(y,a,labels=range(5),average='macro',zero_division=0)),
                        archive_macro_f1=float(f1_score(y,b,labels=range(5),average='macro',zero_division=0)),
                        previous_correct=int((a==y).sum()),archive_correct=int((b==y).sum()))
                    rows_out.append(row)
result=dict(archive_sha256=archive_sha,manifest_sha256=cache['manifest_sha256'],
            tokenization=token_stats,old_vocab_size=len(vocab),new_vocab_size=len(new_vocab),
            words_only_old=sorted(vocab.keys()-new_vocab.keys()),words_only_archive=sorted(new_vocab.keys()-vocab.keys()),
            shared_tokens_with_different_ids=sum(vocab[w]!=new_vocab[w] for w in vocab.keys() & new_vocab.keys()),
            per_run=rows_out,original_test_decisions_reproduced=24*955,model_retraining=False,replay_run=meter.id)
dump(work/'replay.json',result)
print(json.dumps({k:v for k,v in result.items() if k!='per_run'},indent=2))
for version in ('original','updated'):
    for g in names:
        print(version,g,[(split,[r['changed_predictions'] for r in rows_out if r['version']==version and r['model']==g and r['split']==split],round(sum(r['archive_macro_f1'] for r in rows_out if r['version']==version and r['model']==g and r['split']==split)/3,6)) for split in ('dev','test')])
