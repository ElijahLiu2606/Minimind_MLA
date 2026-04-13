import argparse
import time

import torch

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


def get_device_index(device: str):
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return None
    return torch.device(device).index


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark MiniMind MLA vs GQA inference speed")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--prefill_lens", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    parser.add_argument("--decode_steps", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", type=str, default="both", choices=["both", "mla", "gqa"])

    parser.add_argument("--hidden_size", type=int, default=1024)
    parser.add_argument("--num_hidden_layers", type=int, default=16)
    parser.add_argument("--num_attention_heads", type=int, default=16)
    parser.add_argument("--num_key_value_heads", type=int, default=4)
    parser.add_argument("--vocab_size", type=int, default=6400)
    parser.add_argument("--max_position_embeddings", type=int, default=32768)
    parser.add_argument("--use_moe", type=int, default=0, choices=[0, 1])

    parser.add_argument("--q_lora_rank", type=int, default=32)
    parser.add_argument("--kv_lora_rank", type=int, default=32)
    parser.add_argument("--qk_nope_head_dim", type=int, default=8)
    parser.add_argument("--qk_rope_head_dim", type=int, default=4)
    parser.add_argument("--v_head_dim", type=int, default=8)
    return parser.parse_args()


def get_dtype(name: str) -> torch.dtype:
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    return torch.float32


def sync(device: str):
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(get_device_index(device))


def reset_mem(device: str):
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(get_device_index(device))


def mem_stats_mb(device: str):
    if device.startswith("cuda") and torch.cuda.is_available():
        device_idx = get_device_index(device)
        return {
            "alloc": torch.cuda.memory_allocated(device_idx) / 1024 / 1024,
            "reserved": torch.cuda.memory_reserved(device_idx) / 1024 / 1024,
            "peak_alloc": torch.cuda.max_memory_allocated(device_idx) / 1024 / 1024,
            "peak_reserved": torch.cuda.max_memory_reserved(device_idx) / 1024 / 1024,
        }
    return {
        "alloc": 0.0,
        "reserved": 0.0,
        "peak_alloc": 0.0,
        "peak_reserved": 0.0,
    }


def build_model(args, use_mla: bool, dtype: torch.dtype):
    config = MiniMindConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        num_attention_heads=args.num_attention_heads,
        num_key_value_heads=args.num_key_value_heads,
        vocab_size=args.vocab_size,
        max_position_embeddings=args.max_position_embeddings,
        use_moe=bool(args.use_moe),
        use_mla=use_mla,
        q_lora_rank=args.q_lora_rank,
        kv_lora_rank=args.kv_lora_rank,
        qk_nope_head_dim=args.qk_nope_head_dim,
        qk_rope_head_dim=args.qk_rope_head_dim,
        v_head_dim=args.v_head_dim,
    )
    model = MiniMindForCausalLM(config).to(device=args.device)
    if dtype != torch.float32:
        model = model.to(dtype=dtype)
    model.eval()
    return model


@torch.no_grad()
def benchmark_prefill(model, input_ids, attention_mask, repeat, warmup, device):
    for _ in range(warmup):
        _ = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
    sync(device)

    reset_mem(device)
    base_stats = mem_stats_mb(device)
    start = time.perf_counter()
    for _ in range(repeat):
        _ = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
    sync(device)
    end = time.perf_counter()

    avg_time = (end - start) / repeat
    toks_per_sec = input_ids.numel() / avg_time
    end_stats = mem_stats_mb(device)
    return avg_time, toks_per_sec, base_stats, end_stats


@torch.no_grad()
def benchmark_decode(model, input_ids, attention_mask, decode_steps, warmup, device):
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
    past_key_values = out.past_key_values
    next_token = input_ids[:, -1:]

    for _ in range(warmup):
        out = model(input_ids=next_token, past_key_values=past_key_values, use_cache=True)
        past_key_values = out.past_key_values
        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    sync(device)

    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
    past_key_values = out.past_key_values
    next_token = input_ids[:, -1:]

    reset_mem(device)
    base_stats = mem_stats_mb(device)
    start = time.perf_counter()
    for _ in range(decode_steps):
        out = model(input_ids=next_token, past_key_values=past_key_values, use_cache=True)
        past_key_values = out.past_key_values
        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    sync(device)
    end = time.perf_counter()

    total_time = end - start
    toks_per_sec = decode_steps / total_time
    ms_per_token = total_time * 1000 / decode_steps
    end_stats = mem_stats_mb(device)
    return total_time, toks_per_sec, ms_per_token, base_stats, end_stats


def run_one_model(name, args, dtype):
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    model = build_model(args, use_mla=(name == "MLA"), dtype=dtype)

    print(f"\n{name}")
    print("-" * 80)
    for seq_len in args.prefill_lens:
        input_ids = torch.randint(
            low=0,
            high=args.vocab_size,
            size=(args.batch_size, seq_len),
            dtype=torch.long,
            device=args.device,
        )
        attention_mask = torch.ones_like(input_ids, device=args.device)

        prefill_time, prefill_tps, prefill_base_mem, prefill_end_mem = benchmark_prefill(
            model, input_ids, attention_mask, repeat=args.repeat, warmup=args.warmup, device=args.device
        )
        decode_time, decode_tps, decode_ms, decode_base_mem, decode_end_mem = benchmark_decode(
            model,
            input_ids,
            attention_mask,
            decode_steps=args.decode_steps,
            warmup=args.warmup,
            device=args.device,
        )

        print(f"[seq_len={seq_len}]")
        print(
            f"  Prefill: {prefill_time:.4f}s | {prefill_tps:.2f} tok/s | "
            f"alloc={prefill_end_mem['alloc']:.1f} MB | reserved={prefill_end_mem['reserved']:.1f} MB | "
            f"peak_alloc={prefill_end_mem['peak_alloc']:.1f} MB | peak_reserved={prefill_end_mem['peak_reserved']:.1f} MB"
        )
        print(
            f"  Decode : {decode_time:.4f}s / {args.decode_steps} tok | {decode_tps:.2f} tok/s | {decode_ms:.2f} ms/tok | "
            f"alloc={decode_end_mem['alloc']:.1f} MB | reserved={decode_end_mem['reserved']:.1f} MB | "
            f"peak_alloc={decode_end_mem['peak_alloc']:.1f} MB | peak_reserved={decode_end_mem['peak_reserved']:.1f} MB"
        )

    del model
    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    args = parse_args()
    dtype = get_dtype(args.dtype)

    print("MiniMind inference benchmark")
    print(f"device={args.device} dtype={args.dtype} batch_size={args.batch_size}")
    print(
        f"hidden={args.hidden_size} layers={args.num_hidden_layers} heads={args.num_attention_heads} "
        f"kv_heads={args.num_key_value_heads} decode_steps={args.decode_steps}"
    )

    modes = []
    if args.mode in {"both", "gqa"}:
        modes.append("GQA")
    if args.mode in {"both", "mla"}:
        modes.append("MLA")

    for name in modes:
        run_one_model(name, args, dtype)


if __name__ == "__main__":
    main()
