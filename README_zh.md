# MiniMind

[English](README.md) | [中文](README_zh.md)

MiniMind 是一个轻量中文 LLM 训练与实验工程，覆盖了从预训练（Pre-Train）到监督微调（SFT）的完整基础链路，并集成了 MoE、MLA（Multi-head Latent Attention）等结构实验能力。

## 项目特点

- Decoder-only 语言模型实现（`MiniMindForCausalLM`）。
- 支持结构开关：`use_moe`、`use_mla`。
- 训练脚本支持 DDP、混合精度、梯度累积、断点续训。
- 内置权重导出脚本（`.pth -> HuggingFace` 格式）。
- 提供 MLA vs GQA 推理性能基准脚本。

## 目录结构

```text
Minimind/
├── model/
│   ├── model_minimind.py        # 主模型与配置
│   ├── model_lora.py            # LoRA工具
│   ├── tokenizer.json
│   └── tokenizer_config.json
├── dataset/
│   └── lm_dataset.py            # Pretrain/SFT/DPO/RLAIF 数据集定义
├── trainer/
│   ├── train_pretrain.py        # 预训练入口
│   ├── train_full_sft.py        # 全量SFT入口
│   └── trainer_utils.py
├── benchmark_speed.py           # MLA/GQA 推理速度测试
├── pth2hf.py                    # 权重导出为HF格式
├── test_hf.py                   # HF加载测试
└── requirements.txt
```

## 环境安装

```bash
cd Minimind
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 数据格式说明

### Pretrain 数据（JSONL）

每行至少包含一个 `text` 字段：

```json
{"text": "这是一条预训练语料。"}
```

### SFT 数据（JSONL）

每行包含 `conversations` 列表，按 user/assistant 交替：

```json
{
  "conversations": [
    {"role": "user", "content": "你好"},
    {"role": "assistant", "content": "你好，我可以帮你什么？"}
  ]
}
```

## 快速开始

注意：`train_pretrain.py` / `train_full_sft.py` 默认相对路径是按 `trainer/` 目录设计的，建议在 `trainer/` 下运行。

### 1) 预训练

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

### 2) 全量 SFT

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

### 3) 导出为 HuggingFace 格式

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

### 4) HF 加载测试

```bash
python test_hf.py
```

### 5) 推理性能基准（MLA vs GQA）

```bash
python benchmark_speed.py \
  --mode both \
  --device cuda:0 \
  --dtype bfloat16 \
  --prefill_lens 1024 2048 4096 \
  --decode_steps 256
```

## 说明与注意事项

- 当前仓库默认不跟踪大文件（权重、数据、训练输出），见 `.gitignore`。
- 训练产物默认在 `out/` 和 `checkpoints/`。
- 若要启用断点续训，使用 `--from_resume 1` 并保持 `checkpoints/` 完整。
- 若在仓库根目录直接运行训练脚本，请显式传入与默认值等价的正确路径参数。
