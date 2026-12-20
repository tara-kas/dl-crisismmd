# dl-crisismmd

Deep Learning coursework on [CrisisMMD v2.0](https://arxiv.org/abs/1805.00713): classifying disaster tweets (text + image pairs). Text models are small (TextCNN, BiLSTM, trained from scratch). Images use a frozen ImageNet ResNet18 with cached features. Fusion concatenates both and uses a small MLP. Every model is run with seeds 0, 1 and 2.

## Folders

| Folder | What it does |
|---|---|
| `partA/` | **Binary task (informative or not).** Majority baseline, text only, image only and fusion, then swaps TextCNN for BiLSTM in the fusion model. |
| `partB/` | **Five-class humanitarian task.** Text only (B1), image only (B2), fusion (B3) and class-weighted fusion (B4), plus an improved text initialisation (TF-IDF and SVD). Includes the selected checkpoint `experiments/selected/B4-s2.pt`. |
| `partC/` | **Extension: generalising to a new disaster.** Trains on Harvey, Irma, Maria, Iraq-Iran and Sri Lanka, validates on California, tests on Mexico. Compares single modalities, fusion, event-balanced sampling and ablations. |
| `environment/` | **Energy and carbon analysis** across all parts, built from the CodeCarbon run logs. |

Each part holds its code, `experiments/` (checkpoints, predictions, logs, result tables) and `figures/`.

## Setup

The data is not included. Put CrisisMMD v2.0 and the agreed-label splits in a root-level `data/` folder (git-ignored).

```bash
pip install -r requirements.txt     # Parts A, C and environment (Python 3.11)
```

## Run

```bash
# Part A (from partA/)
python features.py                                   # cache image features once
python main.py --model fusion_bilstm --seed 0 --run-type final
python eval_comparison.py                            # merge runs into experiments/comparison/

# Part C (from partC/)
python data_c2.py                                    # build and audit event splits
python main.py --model fusion_textcnn_balanced --seed 0 --run-type final
python ablation.py && python ablation.py --evaluate  # ablations, scored on Mexico

# Part B (own environment: Python 3.11, PyTorch 2.7.0, Torchvision 0.22.0)
cd partB && python -m pip install -r requirements.txt
cd baseline
python src/acquire.py && python src/prepare.py --rebuild-cache --device cpu
python src/train.py all --device cpu                 # all four models, 3 seeds
python src/evaluate.py select && python src/evaluate.py test --device cpu
cd .. && python improved/final_test.py --help        # improved comparison (see improved/study.py)

# Environment (from repo root)
python environment/rebuild.py && python environment/plots.py
```

Part A models: `textcnn`, `bilstm`, `image`, `fusion_textcnn`, `fusion_bilstm` (Part C adds `*_balanced`). Final runs need seed 0, 1 or 2 and a 20-epoch cap. Training uses Adam, batch size 64 and early stopping on validation macro-F1 (patience 3).

Part B can predict with the supplied checkpoint without retraining:

```bash
cd partB/baseline
python src/predict.py --checkpoint ../experiments/selected/B4-s2.pt \
  --image-id 905221184819781632_1 --text "A family with a newborn was rescued after the flood."
```

Licences for CrisisMMD and Torchvision are in `partB/licenses/`.
