# dl-crisismmd

Deep Learning coursework on [CrisisMMD v2.0](https://arxiv.org/abs/1805.00713): classifying disaster tweets (text + image pairs). Text models are small (TextCNN, BiLSTM, 128-d embeddings trained from scratch, 64-token limit). Images use a frozen ImageNet ResNet18 with cached 512-d features. Fusion concatenates both and uses a small MLP.

## Folders

| Folder | What it does |
|---|---|
| `partA/` | **Binary task (informative or not).** Majority baseline, text only, image only and fusion, then swaps TextCNN for BiLSTM in the fusion model. |
| `partB/` | **Five-class humanitarian task.** Text only (B1), image only (B2), fusion (B3) and class-weighted fusion (B4), plus an improved text initialisation (TF-IDF and SVD). |
| `partC/` | **Extension: generalising to a new disaster.** Train on Harvey, Irma, Maria, Iraq-Iran and Sri Lanka, validate on California, test on Mexico. Compares single modalities, fusion, event-balanced sampling and ablations. |
| `environment/` | **Energy and carbon analysis** across all parts, built from the CodeCarbon run logs. |

Each part holds its code, `experiments/` (checkpoints, per-example predictions, learning curves, logs, result tables) and `figures/`.

## Data (not in this repo)

The raw image archive is **not** included; `data/` is git-ignored. Download the images from [QCRI/CrisisMMD on Hugging Face](https://huggingface.co/datasets/QCRI/CrisisMMD) and the agreed-label split TSVs from the [authors' repo](https://github.com/firojalam/multimodal_social_media/tree/8862149a36f485f980cfd6ac719cba65e296647c/data/task_data). Parts A and C expect:

```
data/splits/crisismmd_datasplit_agreed_label/   # task_*_agreed_lab_{train,val,test}.tsv
data/images_extract/CrisisMMD_v2.0/             # data_image/...
```

Part B downloads and verifies its own data (below).

## Configuration, seeds and hardware

- **Training:** Adam, lr 0.001, batch size 64, at most 20 epochs, early stopping on validation macro-F1 (patience 3). Parts A and C also use L1 = 1e-6 and L2 = 1e-3. Final results use seeds **0, 1, 2** (mean and standard deviation). Test data is used only for the final evaluation.
- **Parts A and C:** run on CPU only (no GPU), on 16 GB Apple laptops (M1 and M5).
- **Part B:** reference runs on a UK workstation with an RTX 5080 (Linux, PyTorch 2.7.0, Torchvision 0.22.0, CUDA 12.8). CPU also works.
- **Energy:** every run is logged with CodeCarbon (UK grid factor) into each part's `experiment_log.csv`.

## Where the results are

| Output | Part A | Part B | Part C |
|---|---|---|---|
| Summary across seeds (mean and std) | `experiments/comparison/results_summary.csv`, `written_summary.txt` | `experiments/comparison/test_summary.csv` | `experiments/comparison/results_summary.csv`, `comparison_ablation/` |
| Per-run results (model, seed, validation macro-F1, selected epoch, test scores, parameters, training time) | `experiments/comparison/results_per_run.csv` | `experiments/comparison/test_by_seed.csv` | `experiments/comparison/results_per_run.csv` |
| Per-example predictions | `experiments/*/<run>/test_predictions.csv`, `comparison/majority_predictions.csv` | `experiments/predictions/` | `experiments/comparison*/` and run folders |
| Learning curves | `experiments/*/<run>/history.csv` | `experiments/comparison/learning_curves.csv` | run folders |
| Confusion matrices (median validation run, chosen before looking at test) | `experiments/comparison/confusion_matrices/` | `experiments/comparison/confusion_counts.csv` | `experiments/comparison*/confusion_matrices/` |
| Energy and runtime log | `experiments/*/experiment_log.csv` | `experiments/experiment_log.csv`, `experiments/energy/` | `experiments/experiment_log.csv` |
| Figures | `figures/` | `figures/` | `figures/` |

## Selected checkpoints

- **Part A:** `partA/experiments/Artemis/A-fusion_bilstm-s1-20261205-163923/best.pt` (best model, median validation run).
- **Part B:** `partB/experiments/selected/B4-s2.pt` (class-weighted fusion, median validation seed; includes vocabulary and config).
- **Part C:** one `best.pt` per run under `partC/experiments/`.

## Run it

```bash
pip install -r requirements.txt      # Parts A, C, environment (Python 3.11)

# Part A (from partA/): CPU, full run = 5 models x 3 seeds
python features.py                   # cache image features once (--limit not needed; takes a few minutes on CPU)
# quick CPU check first (1 epoch, not a final run):
python main.py --model fusion_bilstm --seed 0 --device cpu --epochs 1 --run-type debug
for m in textcnn bilstm image fusion_textcnn fusion_bilstm; do
  for s in 0 1 2; do
    python main.py --model $m --seed $s --device cpu --epochs 20 --l1 1e-6 --l2 1e-3 --run-type final
  done
done
python eval_comparison.py            # scores all 15 runs + majority baseline on the test set, writes experiments/comparison/
python reporting/figures.py          # figures in partA/figures/

# Part C (from partC/): CPU
python data_c2.py                    # build and audit the event splits
for m in textcnn bilstm image fusion_textcnn fusion_textcnn_balanced fusion_bilstm fusion_bilstm_balanced; do
  for s in 0 1 2; do python main.py --model $m --seed $s --run-type final; done
done
python ablation.py && python ablation.py --evaluate     # 12 ablation runs, then scored on Mexico
python reporting/figures.py                             # figures in partC/figures/
```

```bash
# Part B (from the repo root): own environment
cd partB && python3.11 -m venv .venv && . .venv/bin/activate
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128   # use .../cpu for CPU
python -m pip install -r requirements.txt
cd baseline
python src/acquire.py                                   # download + verify data
python src/prepare.py --rebuild-cache --device cuda     # or --device cpu
python src/train.py all --device cuda                   # 4 models x 3 seeds (or --device cpu)
python src/evaluate.py select                           # lock checkpoints before testing
python src/evaluate.py test --device cuda
cd ..
# improved comparison (reads the baseline results above)
run_dir="$PWD/runs/improved"
python improved/study.py --base baseline --out "$run_dir/results" --stage weights --device cuda
for stage in sampling refinement lexical; do
  python improved/study.py --base baseline --out "$run_dir/${stage}_results" \
    --control "$run_dir/results" --stage "$stage" --device cuda
done
python improved/verify_suite.py --base baseline --lexical "$run_dir/lexical_results" --out "$run_dir/suite" --device cuda
python improved/final_test.py --base baseline --suite "$run_dir/suite" --out "$run_dir/final_test" --device cuda
# predict with the supplied checkpoint (no retraining)
cd baseline && python src/predict.py --device cpu --checkpoint ../experiments/selected/B4-s2.pt \
  --image-id 905221184819781632_1 --text "A family with a newborn was rescued after the flood."
```

```bash
# Environment analysis (from the repo root)
python environment/rebuild.py && python environment/plots.py
```

## References and licences

- Alam et al. (2018), CrisisMMD dataset (ICWSM): [arXiv:1805.00713](https://arxiv.org/abs/1805.00713). Data is CC BY-NC-SA 4.0.
- Ofli et al. (2020), multimodal deep learning for disaster response (ISCRAM), for the published baselines: [arXiv:2004.11838](https://arxiv.org/abs/2004.11838). These literature numbers are kept separate from our runs.
- Image encoder: Torchvision ResNet18, ImageNet weights (BSD 3-Clause). Licences are in `partB/licenses/`.
- TextCNN and BiLSTM were re-implemented from scratch in PyTorch, using [yangyucheng000/textcnn](https://github.com/yangyucheng000/textcnn) and [arubior/bilstm](https://github.com/arubior/bilstm) as references.
- Energy tracking: [CodeCarbon](https://github.com/mlco2/codecarbon) 3.3.3.
- AI use: Codex and Claude assisted with code debugging, formatting, and documenting.
