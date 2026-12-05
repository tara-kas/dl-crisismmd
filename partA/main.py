import argparse
import torch
from torch.utils.data import DataLoader
from data import ROOT, load_split, build_vocab, CrisisDataset
from models import TextCNN, BiLSTM, ImageClassifier, FusionModel
from features import load_features
from tracking import track_run
from train import set_seed, fit




def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
    '--model',
    choices=[
        'textcnn',
        'bilstm',
        'image',
        'fusion_textcnn',
        'fusion_bilstm'
    ],
    required=True
)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=20, choices=range(1, 21), metavar='1-20')
    parser.add_argument('--device', choices=['cpu', 'cuda', 'mps'], default='cpu')
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--l1', type=float, default=0.0)
    parser.add_argument('--l2', type=float, default=0.0)
    parser.add_argument('--run-type', choices=['debug', 'exploratory', 'final'], default='exploratory')

    args = parser.parse_args()
    if args.run_type == 'final' and (args.epochs != 20 or args.seed not in (0, 1, 2)):
        parser.error('Final runs require a 20-epoch cap and seed 0, 1 or 2.')
    
    
    set_seed(args.seed)
    device = torch.device(args.device)
    
    with track_run(f'{args.model}-s{args.seed}', part='A', task='informativeness',
                   stage='final_training' if args.run_type == 'final' else 'development',
                   run_type=args.run_type, model=args.model, seed=args.seed,
                   batch_size=64, device=str(device), data_fraction=1.0,
                   cache_used='yes', purpose='Part A model training') as run:
        
        feats = load_features()
        
        train_df, val_df = load_split('train'), load_split('dev')
        
        # Same cached-image availability rule must also be applied in evaluation.
        train_df = train_df[train_df.image_id.isin(feats)].reset_index(drop=True)
        val_df = val_df[val_df.image_id.isin(feats)].reset_index(drop=True)
        vocab = build_vocab(train_df['tweet_text'])
        
        train_loader = DataLoader(CrisisDataset(train_df, vocab, feats), 64,
                                  shuffle=True, generator=torch.Generator().manual_seed(args.seed))
        val_loader = DataLoader(CrisisDataset(val_df, vocab, feats), 64)
        
        
        if args.model == 'image':

            model = ImageClassifier()
            modality = 'image'

        elif args.model == 'textcnn':

            model = TextCNN(len(vocab), 2)
            modality = 'text'

        elif args.model == 'bilstm':

            model = BiLSTM(len(vocab), 2)
            modality = 'text'

        elif args.model == 'fusion_textcnn':

            text_model = TextCNN(len(vocab), 2)

            model = FusionModel(text_model)
            modality = 'fusion'

        elif args.model == 'fusion_bilstm':

            text_model = BiLSTM(len(vocab), 2)

            model = FusionModel(text_model)
            modality = 'fusion'        
        run['n_examples'] = len(train_df)
        
        out = ROOT / 'partA' / 'experiments' / 'tara' / run['exp_id']
        
        summary = fit(model, train_loader, val_loader, vocab, device, modality,
                      out, args.model, args.seed, epochs=args.epochs,
                      lr=args.lr, l1_lambda=args.l1, l2_lambda=args.l2)
        
        for key in ('epochs_completed', 'best_epoch', 'val_macro_f1'):
            run[key] = summary[key]
        
        print(summary)




if __name__ == '__main__':
    main()
