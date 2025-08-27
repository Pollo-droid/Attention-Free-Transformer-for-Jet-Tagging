# Attention-Free Transformer (AFT) for Jet Tagging

This repository contains code and scripts to preprocess jet data and train Attention-Free Transformer models for jet tagging on various datasets.

---

## Setup

### 1. Clone the helper Repository

```bash
git clone https://github.com/JavierZhao/l1-jet-id-hls4ml
cd l1-jet-id-hls4ml
```

### 2. Install Dependencies
```bash
pip install -e .
```

## Dataset Preparation
To download and process the [hls4ml dataset](https://zenodo.org/records/3602260) :
```bash
python l1-jet-id-hls4ml/fast_jetclass/data/prepare_hls4ml_data.py \
  --root PATH-TO-DATA-DIR \
  --nconst [16|32|150] \
  --feats ptetaphi \
  --norm standard \
  --seed 42 \
  --kfolds 5
```

To download and process the [Top Quark Tagging Reference Dataset](https://zenodo.org/records/2603256):
```bash
python SAL-T4HEP/scripts/python process_top.py \
--input_dir PATH-TO-STORE-RAW-DATA \
--output_dir PATH-TO-STORE-PROCESSED-DATA \
```

To download and process the [Quark Gluon Dataset](https://zenodo.org/records/3164691):
```bash
python SAL-T4HEP/scripts/python process_qg.py \
--input_dir PATH-TO-STORE-RAW-DATA \
--output_dir PATH-TO-STORE-PROCESSED-DATA \
```
At this point, for the purpose of running our code, you no longer need the raw data, so you can safely delete that directory.

## Running Training (AFT Transformer)
To train the AFT-based jet classifier use `scripts/train_aft.py`:
```bash
python SAL-T4HEP/scripts/train_aft.py \
  --data_dir PATH-TO-DATA \
  --save_dir PATH-TO-SAVE-RESULTS \
  --dataset [hls4ml|top|QG|jetclass] \
  --aft_type [full|simple|local] \
  --sort_by [pt|eta|phi|delta_R|kt|cluster] \
  --batch_size 4096 \
  --d_model 16 \
  --d_ff 16 \
  --num_layers 1 \
  --max_seqlen 150 \
  [--num_particles N]
```
**Key arguments:**

- `--data_dir`: Path to preprocessed data
- `--save_dir`: Output directory for logs and checkpoints
- `--dataset`: One of `hls4ml`, `top`, `QG`, `jetclass`
- `--aft_type`: AFT variant (`full`, `simple`, `local`)
- `--sort_by`: Particle sorting (`pt`, `eta`, `phi`, `delta_R`, `kt`, `cluster`)
- `--batch_size`, `--d_model`, `--d_ff`, `--num_layers`, `--max_seqlen`: Model/training hyperparameters
- `--num_particles`: Required for `hls4ml` only; ignored for `jetclass`
