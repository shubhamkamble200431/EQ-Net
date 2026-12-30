# Querying the Right Electrodes for Noise-Aware EEG-to-Text Decoding

Code for EQ-Net, an EEG-to-text model that reads a recording with learned electrode queries and decodes it with a QLoRA-adapted BART, together with the baselines it is compared against.

## Repository layout

```
eqnet/                model, losses, noise synthesis, data loading, metrics
configs/              one JSON file per dataset and level (all hyperparameters)
scripts/
  train.py            training (resumable)
  evaluate.py         decoding and scoring
  run_seeds.py        train and evaluate seeds 43, 45 and 47
  build_cofett.py     COFETT sentence-level preprocessing
baselines/
  common/             band-power feature extraction and scoring shared by the baselines
  translator/         BART, T5 and Pegasus translators on band-power features
  multiview/          multi-view transformer
  dewave/             DeWave
  delta/              DELTA (tokenizer, pre-training, fine-tuning, generation)
```

## Installation

```
pip install -r requirements.txt
```

Python 3.10 or newer and one CUDA GPU with at least 24 GB of memory are required. Pretrained language models are downloaded from the Hugging Face Hub on first use (`facebook/bart-base` and `fnlp/bart-base-chinese` for EQ-Net).

## Data

All data lives under one root directory (default `data/`, override with `EQNET_DATA` for the baselines and `--data-dir` for EQ-Net):

```
data/zuco/sentence/{train,val,test}_split.pkl
data/zuco/word/{train,val,test}_split.pkl
data/cofett/sentence/{train,val,test}_split.pkl
data/cofett/word/{train,val,test}_split.pkl
```

Every split file is a pickled list of dictionaries.

| level | `eeg` | `content` |
|---|---|---|
| sentence | float array `[channels, samples]` | sentence string |
| word | float array `[words, channels, window]` | sentence string |

ZuCo uses 105 channels at 500 Hz with 200-sample word windows. COFETT uses 124 channels at 250 Hz with 100-sample character windows.

COFETT sentence-level files are produced from the OpenNeuro dataset ds006317 and its stimulus sheets:

```
python scripts/build_cofett.py --bids <path/to/ds006317> --stimuli <path/to/stimulus_sheets> --out data/cofett/sentence
```

## Training

```
python scripts/train.py --config configs/zuco_sentence.json --out runs/zuco_sentence/seed_43 --seed 43
```

Available configs: `zuco_sentence`, `zuco_word`, `cofett_sentence`, `cofett_word`. Training resumes automatically from `last.pt` in the output directory and keeps the best validation checkpoint in `best.pt`.

Useful flags: `--data-dir`, `--epochs`, `--batch-size`, `--train-input {eeg,gaussian,pink,emg}`.

## Evaluation

```
python scripts/evaluate.py --run-dir runs/zuco_sentence/seed_43
```

Writes predictions and BLEU-1 to BLEU-4, ROUGE-1 and error rate to `<run-dir>/generation_test_eeg.json`.

| flag | meaning |
|---|---|
| `--split {val,test}` | split to decode |
| `--input {eeg,gaussian,pink,emg}` | replace the recording with synthetic noise of the same length and scale |
| `--teacher-forcing` | score argmax predictions given the reference prefix |
| `--min-length-ratio` | override the minimum output length ratio from the config |

All three seeds of one configuration:

```
python scripts/run_seeds.py --config zuco_sentence
```

## Baselines

Band-power features (used by the translators, MultiView word level and DeWave word level):

```
python baselines/common/features.py --level word --dataset zuco
python baselines/common/features.py --level sentence --dataset zuco
```

Translators:

```
python baselines/translator/translator.py --model bart --level word --seed 43 --out outputs
```

`--model` is one of `bart`, `t5`, `pegasus`; `--dataset` is `zuco` or `cofett`.

MultiView and DeWave:

```
python baselines/multiview/multiview.py --level sentence --seed 43
python baselines/dewave/dewave_paper.py --level sentence --seed 43
```

DELTA:

```
python baselines/delta/download_llada.py --out baselines/delta/sentence/llada_local
python baselines/delta/prepare_data.py --level sentence --out baselines/delta/sentence
(cd baselines/delta/sentence && python train_rvq.py)
python baselines/delta/run_chain.py --dir baselines/delta/sentence --seed 43
```

For the word level use `baselines/delta/word` and `--level word`. For COFETT run `python baselines/delta/make_cofett.py --level sentence --out <new_dir>` and prepare the data with `--dataset cofett`.

## Hyperparameters

All EQ-Net hyperparameters are in `configs/*.json`. The seeds used for every reported model are 43, 45 and 47.
