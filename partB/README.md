# Part B · Five-class humanitarian classification

Part B compares text only (B1), image only (B2), ordinary text–image fusion (B3) and class-weighted fusion (B4). The [baseline](baseline/src) learns word embeddings from random initialization. The [improved models](improved) initialize the same TextCNN from TF-IDF and truncated SVD on the training tweets. Both use the same frozen ResNet18 image features, split membership and five labels. B4 uses inverse-frequency weights in the training loss.

## Recorded results

The [B4 checkpoint](experiments/selected/B4-s2.pt) includes the vocabulary, label order and model configuration. [Validation scores](experiments/selected/selection.json) determined the winning configuration and its median seed (2). The selected weights are from epoch 4.

- [Test results](experiments/comparison/test_summary.csv) cover three seeds per model. The [individual runs](experiments/comparison/test_by_seed.csv) link to the experiment log by `training_run_id`. Each [prediction file](experiments/predictions) contains the 955 test pairs and five class probabilities.
- [Baseline vs. improved](experiments/comparison/original_vs_improved.csv) compares both versions on the same pairs. The [baseline records](experiments/baseline) and improved results share the same B2 image-only runs.
- [Figures](figures) include the architecture, confusion matrices, paired examples, energy and learning curves. [Epoch records](experiments/comparison/learning_curves.csv) give training loss and validation macro F1.
- The [experiment log](experiments/experiment_log.csv) contains 103 historical runs, 12 CodeCarbon replays and one warm-up. The [energy tables](experiments/energy) describe these same runs. Count each `run_id` once when calculating totals. Replay timestamps come from the project logger, while CodeCarbon measures replay duration and energy.

## Install

From the repository root, use a separate Python 3.11 environment for Part B. The measured Linux setup used PyTorch 2.7.0, Torchvision 0.22.0 and CUDA 12.8.

```bash
cd partB
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

For Linux CPU, use the PyTorch wheel index ending in `/cpu`. On macOS use the standard PyPI index for the same two packages. Commands below start in `partB/` and use a POSIX shell.

## Prepare the data

The acquisition script downloads the pinned authors’ agreed-label humanitarian TSVs and verifies each image against the pinned QCRI SHA-256 index. All four models use 6,126 training, 998 validation and 955 test pairs. After the five-class mapping, every tweet/image ID, split, image path and label matches the official agreed-label archive. The reported experiments retained two extra quotation marks in 39 training, seven validation and six test texts when reading the authors’ TSVs. The reproduction code preserves that reading. [Author TSVs](https://github.com/firojalam/multimodal_social_media/tree/8862149a36f485f980cfd6ac719cba65e296647c/data/task_data) · [QCRI dataset and image files](https://huggingface.co/datasets/QCRI/CrisisMMD/tree/10a5626ba112ab9c50369c473a2062bcf205d708)

On the documented UK RTX 5080 workstation, export the power profile **before** data preparation to record whole-system electricity estimates for subsequent runs. On other hardware, use an appropriate profile or leave the variable unset for performance-only runs.

```bash
export PARTB_ENERGY_PROFILE="$PWD/baseline/energy_uk_5080.json"
```

Build the 512-dimensional image cache once. The CPU device is also supported.

```bash
(
  cd baseline
  python src/acquire.py
  python src/prepare.py --rebuild-cache --device cuda
)
```

For an existing Part B cache, place `resnet18_v1.pt` in `baseline/data/` and use these commands instead. Preparation verifies the manifest, feature dimensions and image IDs.

```bash
(
  cd baseline
  python src/acquire.py --annotations-only
  python src/prepare.py --from-cache --device cpu
)
```

## Run the baseline

For a single CPU fit, run the following from `partB/`.

```bash
(
  cd baseline
  PARTB_RESULTS="$PWD/../runs/cpu_one" python src/train.py one --model fusion --seed 0 --device cpu
)
```

For the four-model comparison, leave `PARTB_RESULTS` unset. The improved study reads the baseline checkpoints and metrics under `baseline/results/`.

```bash
(
  cd baseline
  python src/train.py smoke --device cuda
  python src/train.py all --device cuda
  python src/evaluate.py select
  python src/evaluate.py test --device cuda
  python src/report.py --metrics-only
)
```

The smoke run exercises all four models. Formal training uses seeds 0, 1 and 2, batch size 64, Adam at 0.001 and early stopping on validation macro F1 with patience 3. The selection command locks the checkpoints before the 955-pair test. Each run saves a checkpoint, learning history, predictions and probabilities for all five classes. For a profiled UK run, generate the environmental report with `(cd baseline && python src/environment.py)`.

## Run the improved comparison

Use a fresh output directory for a new experiment. The commands below reproduce the validation studies, freeze the four improved configurations and compare both versions on the same test pairs. To reproduce only the selected text initialization, run just `lexical` in the loop after the weights control.

```bash
run_dir="$PWD/runs/improved"
python improved/study.py --base baseline --out "$run_dir/results" --stage weights --device cuda
for stage in sampling refinement lexical
do
  python improved/study.py --base baseline --out "$run_dir/${stage}_results" \
    --control "$run_dir/results" --stage "$stage" --device cuda
done
python improved/verify_suite.py --base baseline --lexical "$run_dir/lexical_results" --out "$run_dir/suite" --device cuda
python improved/final_test.py --base baseline --suite "$run_dir/suite" --out "$run_dir/final_test" --device cuda
```

Read `runs/improved/final_test/comparison.csv` for the three-seed means of both versions, `by_seed.csv` for individual runs and `runs/*/test_predictions.csv` for individual predictions.

## Run the supplied model

After preparing the image cache, run the supplied checkpoint without retraining. To use a newly trained checkpoint, set `--checkpoint` to `../runs/improved/final_test/selected/model.pt`.

```bash
(
  cd baseline
  python src/predict.py --device cpu --checkpoint ../experiments/selected/B4-s2.pt \
    --image-id 905221184819781632_1 --text "A family with a newborn was rescued after the flood."
)
```

## CodeCarbon and figures

The [CodeCarbon replay](codecarbon/measure.py) repeats the 12 improved fits on the reference UK RTX 5080 setup. It checks the preparation files, training histories and model weights against [the recorded references](codecarbon/expected.json). It measures training and validation with the previously computed feature and embedding caches. The warm-up is recorded separately. Results use a 0.1-second sampling interval and a UK carbon factor of 130.96 g CO₂e/kWh.

```bash
python -m pip install codecarbon==3.3.3
python codecarbon/measure.py
python codecarbon/summarize.py
```

Each fit writes its own `emissions.csv` under `runs/codecarbon/`. The summary command writes the combined raw rows, per-seed values and model means under `runs/codecarbon/tables/`.

To reproduce the archived-text comparison, fetch the agreed-label archive into `runs/audit/`. The replay checks its SHA-256 and compares both sets of frozen checkpoints. The performance and energy figures use the profiled UK run and the original images in `baseline/data/`.

```bash
mkdir -p runs/audit
curl -fL --retry 2 -o runs/audit/crisismmd_datasplit_agreed_label.zip \
  'https://web.archive.org/web/20250715040913id_/https://crisisnlp.qcri.org/data/crisismmd/crisismmd_datasplit_agreed_label.zip'
python audit/replay_check.py baseline runs/improved runs/audit
python reporting/collect.py
python reporting/figures.py
```

The plotting inputs and PNG files are under `runs/report/`. The network diagram can be drawn independently with `python -m pip install reportlab` and `python reporting/architecture.py --language en`.

[Dataset paper](https://arxiv.org/abs/1805.00713) · [Published five-class baseline](https://arxiv.org/abs/2004.11838) · [Dataset and Torchvision licences](licenses/). Codex assisted with implementation, experiment execution and verification.
