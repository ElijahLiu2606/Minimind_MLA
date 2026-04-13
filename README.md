# MiniMind

[English](README.md) | [中文](README_zh.md)

MiniMind is a lightweight LLM training playground focused on the full pipeline from pre-training to SFT, with architecture experiments such as MoE and MLA (Multi-head Latent Attention).

## Highlights

- Decoder-only language model implementation (`MiniMindForCausalLM`).
- Architecture switches for `use_moe` and `use_mla`.
- Training scripts with DDP, mixed precision, gradient accumulation, and resume support.
- Weight export utility from `.pth` to HuggingFace format.
- Inference benchmark script for MLA vs GQA.

## Project Structure

```text
Minimind/
├── model/
│   ├── model_minimind.py
│   ├── model_lora.py
│   ├── tokenizer.json
│   └── tokenizer_config.json
├── dataset/
│   └── lm_dataset.py
├── trainer/
│   ├── train_pretrain.py
│   ├── train_full_sft.py
│   └── trainer_utils.py
├── benchmark_speed.py
├── pth2hf.py
├── test_hf.py
└── requirements.txt
```

## Setup

```bash
cd Minimind
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data Format

### Pre-train JSONL

Each line should at least contain:

```json
{"text": "a pretraining sample"}
```

### SFT JSONL

Each line should contain a `conversations` list:

```json
{
  "conversations": [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi, how can I help?"}
  ]
}
```

## Quick Start

Note: `train_pretrain.py` and `train_full_sft.py` use relative defaults based on the `trainer/` folder. Running from `trainer/` is recommended.

### 1) Pre-train

```bash
cd trainer
torchrun --nproc_per_node=4 train_pretrain.py \
  --epochs 1 \
  --batch_size 32 \
  --hidden_size 512 \
  --num_hidden_layers 8 \
  --use_moe 0 \
  --use_mla 0 \
  --data_path ../dataset/pretrain_hq.jsonl \
  --save_dir ../out
```

### 2) Full SFT

```bash
cd trainer
torchrun --nproc_per_node=4 train_full_sft.py \
  --epochs 2 \
  --batch_size 16 \
  --hidden_size 512 \
  --num_hidden_layers 8 \
  --use_moe 0 \
  --data_path ../dataset/sft_mini_512.jsonl \
  --from_weight pretrain \
  --save_dir ../out
```

### 3) Export to HuggingFace

```bash
cd ..
python pth2hf.py \
  --load_from model \
  --save_dir out \
  --weight full_sft \
  --hidden_size 512 \
  --use_moe 0 \
  --use_mla 0
```

### 4) HF Load Test

```bash
python test_hf.py
```

### 5) Inference Benchmark (MLA vs GQA)

```bash
python benchmark_speed.py \
  --mode both \
  --device cuda:0 \
  --dtype bfloat16 \
  --prefill_lens 1024 2048 4096 \
  --decode_steps 256
```

## Notes

- Large files (weights, datasets, outputs) are excluded by default via `.gitignore`.
- Training artifacts are typically saved under `out/` and `checkpoints/`.
- For resume training, use `--from_resume 1` and keep checkpoint files intact.
- If running scripts from repo root, pass explicit paths instead of relying on trainer-relative defaults.
