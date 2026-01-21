"""
Integrate CS Module into GPT-2 and Evaluate

将训练好的压缩-解码器模块集成到GPT-2的FFN层中，评估模型性能。

Usage:
    python scripts/integrate_and_eval.py --checkpoint checkpoints/compressor/layer6_cr0.25/best_model.pt
    python scripts/integrate_and_eval.py --checkpoint checkpoints/compressor/layer6_cr0.25/best_model.pt --all_layers
    python scripts/integrate_and_eval.py --all_layers --checkpoint_dir checkpoints/compressor --checkpoint_pattern "layer{layer}_cr{compression_ratio}/best_model.pt" --compression_ratio 0.25
    python scripts/integrate_and_eval.py --all_layers --checkpoint_map configs/gpt2_layer_checkpoints.json
"""

import os
import sys
import json
import argparse
import copy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import yaml

try:
    from transformers import GPT2LMHeadModel, GPT2Tokenizer
    from datasets import load_dataset
except ImportError:
    print("请安装依赖: pip install transformers datasets")
    sys.exit(1)

# 导入训练时定义的模块
sys.path.insert(0, str(Path(__file__).parent))
from train_compressor import LearnedCompressor, LearnedDecoder, CompressorDecoder


class CSMLP(nn.Module):
    """
    CS-compressed MLP for GPT-2

    原始GPT-2 MLP:
        h = GELU(c_fc(x))
        output = c_proj(h)

    CS-MLP:
        h = GELU(c_fc(x))
        y = compressor(h)      # 压缩
        h_rec = decoder(y)     # 解码
        output = c_proj(h_rec)
    """

    def __init__(
        self,
        original_mlp: nn.Module,
        compressor: LearnedCompressor,
        decoder: LearnedDecoder,
    ):
        super().__init__()
        # 保留原始的c_fc和c_proj
        self.c_fc = original_mlp.c_fc
        self.c_proj = original_mlp.c_proj
        self.act = original_mlp.act
        self.dropout = original_mlp.dropout if hasattr(original_mlp, 'dropout') else nn.Identity()

        # 添加CS模块
        self.compressor = compressor
        self.decoder = decoder

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # 原始上投影 + 激活
        h = self.c_fc(hidden_states)
        h = self.act(h)

        # CS压缩和解码
        y = self.compressor(h)
        h_rec = self.decoder(y)

        # 原始下投影
        output = self.c_proj(h_rec)
        output = self.dropout(output)

        return output


def load_compressor_decoder(checkpoint_path: str, device: torch.device) -> Tuple[CompressorDecoder, Dict[str, Any]]:
    """加载训练好的压缩-解码器"""
    checkpoint = torch.load(checkpoint_path, map_location=device)

    d_ff = checkpoint["d_ff"]
    compression_ratio = checkpoint["compression_ratio"]
    compressed_dim = checkpoint.get("compressed_dim")
    if compressed_dim is not None and int(d_ff * compression_ratio) != compressed_dim:
        compression_ratio = compressed_dim / d_ff

    decoder_arch = checkpoint.get("decoder_architecture", checkpoint.get("decoder_arch", "mlp"))
    decoder_hidden_dims = checkpoint.get("decoder_hidden_dims")
    dropout = checkpoint.get("dropout", 0.1)

    model = CompressorDecoder(
        d_ff=d_ff,
        compression_ratio=compression_ratio,
        decoder_architecture=decoder_arch,
        decoder_hidden_dims=decoder_hidden_dims,
        dropout=dropout,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    print(f"Loaded compressor-decoder: {d_ff} → {model.compressed_dim} → {d_ff}")
    print(f"Compression ratio: {compression_ratio:.1%}")
    print(f"Decoder architecture: {decoder_arch}")
    print(f"Validation MSE: {checkpoint['val_mse']:.6f}")

    meta = {
        "d_ff": d_ff,
        "compression_ratio": compression_ratio,
        "compressed_dim": model.compressed_dim,
        "decoder_architecture": decoder_arch,
    }

    return model, meta


def load_checkpoint_map(path: str) -> Dict[int, str]:
    """Load layer -> checkpoint mapping from JSON or YAML."""
    map_path = Path(path)
    if not map_path.exists():
        raise FileNotFoundError(f"Checkpoint map not found: {map_path}")

    if map_path.suffix in [".yml", ".yaml"]:
        with open(map_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    else:
        with open(map_path, "r", encoding="utf-8") as f:
            data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("Checkpoint map must be a JSON/YAML object of {layer: path}")

    mapping = {}
    for key, value in data.items():
        mapping[int(key)] = str(value)

    return mapping


def resolve_layer_checkpoints(
    args,
    layer_indices: List[int],
) -> Dict[int, str]:
    """Resolve layer -> checkpoint path mapping based on CLI args."""
    sources = [args.checkpoint, args.checkpoint_dir, args.checkpoint_map]
    if sum(bool(x) for x in sources) == 0:
        raise ValueError("Provide --checkpoint, --checkpoint_dir, or --checkpoint_map")
    if sum(bool(x) for x in sources) > 1:
        raise ValueError("Use only one of --checkpoint, --checkpoint_dir, --checkpoint_map")

    if args.checkpoint_map:
        mapping = load_checkpoint_map(args.checkpoint_map)
        missing = [idx for idx in layer_indices if idx not in mapping]
        if missing:
            raise ValueError(f"Missing checkpoints for layers: {missing}")
        for layer_idx in layer_indices:
            ckpt_path = Path(mapping[layer_idx])
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
            mapping[layer_idx] = str(ckpt_path)
        return mapping

    if args.checkpoint_dir:
        if "{compression_ratio}" in args.checkpoint_pattern and args.compression_ratio is None:
            raise ValueError("Provide --compression_ratio for checkpoint_pattern")
        ratio_str = str(args.compression_ratio) if args.compression_ratio is not None else ""

        mapping = {}
        base_dir = Path(args.checkpoint_dir)
        for layer_idx in layer_indices:
            rel_path = args.checkpoint_pattern.format(
                layer=layer_idx,
                compression_ratio=ratio_str,
            )
            ckpt_path = base_dir / rel_path
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
            mapping[layer_idx] = str(ckpt_path)
        return mapping

    return {idx: args.checkpoint for idx in layer_indices}


def replace_mlp_with_cs(
    gpt2_model: nn.Module,
    compressor_decoders: Dict[int, CompressorDecoder],
    layer_indices: List[int],
    device: torch.device,
) -> nn.Module:
    """
    将GPT-2的指定层MLP替换为CS-MLP

    Args:
        gpt2_model: GPT-2模型
        compressor_decoders: Per-layer compressor-decoder mapping
        layer_indices: 要替换的层索引
        device: 设备

    Returns:
        修改后的模型
    """
    model = copy.deepcopy(gpt2_model)

    for layer_idx in layer_indices:
        if layer_idx not in compressor_decoders:
            raise ValueError(f"Missing compressor-decoder for layer {layer_idx}")
        original_mlp = model.transformer.h[layer_idx].mlp
        compressor_decoder = compressor_decoders[layer_idx]

        # 创建CS-MLP
        cs_mlp = CSMLP(
            original_mlp=original_mlp,
            compressor=copy.deepcopy(compressor_decoder.compressor),
            decoder=copy.deepcopy(compressor_decoder.decoder),
        )

        # 替换
        model.transformer.h[layer_idx].mlp = cs_mlp
        print(f"Replaced layer {layer_idx} MLP with CS-MLP")

    model = model.to(device)
    return model


def evaluate_perplexity(
    model: nn.Module,
    tokenizer,
    dataset_name: str = "wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
    split: str = "test",
    max_length: int = 512,
    stride: int = 256,
    device: torch.device = None,
) -> Dict[str, float]:
    """
    评估模型的困惑度 (Perplexity)

    使用滑动窗口方法计算PPL
    """
    model.eval()

    # 加载测试数据
    dataset = load_dataset(dataset_name, dataset_config, split=split)

    # 合并所有文本
    text = "\n\n".join([item["text"] for item in dataset if item["text"].strip()])

    # Tokenize
    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids.to(device)

    seq_len = input_ids.size(1)
    print(f"Evaluating on {seq_len} tokens...")

    nlls = []
    prev_end_loc = 0

    for begin_loc in tqdm(range(0, seq_len, stride), desc="Computing PPL"):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc  # 实际要计算loss的长度

        input_chunk = input_ids[:, begin_loc:end_loc]

        with torch.no_grad():
            outputs = model(input_chunk, labels=input_chunk)
            # 只计算新增部分的loss
            neg_log_likelihood = outputs.loss * trg_len

        nlls.append(neg_log_likelihood)

        prev_end_loc = end_loc
        if end_loc >= seq_len:
            break

    # 计算PPL
    total_nll = torch.stack(nlls).sum()
    ppl = torch.exp(total_nll / seq_len)

    return {
        "perplexity": ppl.item(),
        "total_tokens": seq_len,
        "avg_nll": (total_nll / seq_len).item(),
    }


def benchmark_inference_speed(
    model: nn.Module,
    tokenizer,
    device: torch.device,
    input_length: int = 256,
    num_warmup: int = 10,
    num_runs: int = 50,
) -> Dict[str, float]:
    """基准测试推理速度"""
    model.eval()

    # 创建随机输入
    input_ids = torch.randint(0, tokenizer.vocab_size, (1, input_length), device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(input_ids)

    if device.type == "cuda":
        torch.cuda.synchronize()

    # 计时
    import time
    times = []

    with torch.no_grad():
        for _ in range(num_runs):
            if device.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()
            _ = model(input_ids)

            if device.type == "cuda":
                torch.cuda.synchronize()

            end = time.perf_counter()
            times.append((end - start) * 1000)  # ms

    times = np.array(times)

    return {
        "mean_latency_ms": float(np.mean(times)),
        "std_latency_ms": float(np.std(times)),
        "min_latency_ms": float(np.min(times)),
        "max_latency_ms": float(np.max(times)),
        "throughput_tokens_per_sec": float(input_length * 1000 / np.mean(times)),
    }


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """统计参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "total": total,
        "trainable": trainable,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Integrate CS module into GPT-2")
    parser.add_argument("--checkpoint", type=str, default=None,
                       help="Path to compressor-decoder checkpoint")
    parser.add_argument("--checkpoint_dir", type=str, default=None,
                       help="Base directory for per-layer checkpoints")
    parser.add_argument("--checkpoint_pattern", type=str,
                       default="layer{layer}_cr{compression_ratio}/best_model.pt",
                       help="Pattern under checkpoint_dir")
    parser.add_argument("--checkpoint_map", type=str, default=None,
                       help="JSON/YAML map of layer index to checkpoint path")
    parser.add_argument("--compression_ratio", type=float, default=None,
                       help="Compression ratio for checkpoint_pattern")
    parser.add_argument("--model", type=str, default="gpt2",
                       help="GPT-2 model variant")
    parser.add_argument("--layer", type=int, default=6,
                       help="Layer to replace (default: 6)")
    parser.add_argument("--all_layers", action="store_true",
                       help="Replace all layers (need checkpoints for all)")
    parser.add_argument("--layers", type=str, default=None,
                       help="Specific layers to replace (comma-separated, e.g., '4,5,6,7')")
    parser.add_argument("--eval_ppl", action="store_true", default=True,
                       help="Evaluate perplexity")
    parser.add_argument("--benchmark", action="store_true", default=True,
                       help="Run inference benchmark")
    parser.add_argument("--device", type=str, default="auto",
                       help="Device (auto, cuda, cpu)")
    return parser.parse_args()


def main():
    args = parse_args()

    # 设置设备
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    # 加载原始GPT-2
    print(f"\nLoading original GPT-2: {args.model}")
    tokenizer = GPT2Tokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token

    original_model = GPT2LMHeadModel.from_pretrained(args.model)
    original_model = original_model.to(device)
    original_model.eval()

    original_params = count_parameters(original_model)
    print(f"Original model parameters: {original_params['total']:,}")

    # 确定要替换的层
    if args.layers:
        layer_indices = [int(x) for x in args.layers.split(",")]
    elif args.all_layers:
        layer_indices = list(range(original_model.config.n_layer))
    else:
        layer_indices = [args.layer]

    print(f"\nReplacing layers: {layer_indices}")

    # 解析每层checkpoint
    layer_checkpoints = resolve_layer_checkpoints(args, layer_indices)

    # 加载压缩-解码器
    print(f"\nLoading compressor-decoder checkpoints ({len(layer_checkpoints)} layers)")
    compressor_decoders = {}
    decoder_meta = {}
    cache = {}
    for layer_idx in layer_indices:
        ckpt_path = layer_checkpoints[layer_idx]
        if ckpt_path not in cache:
            cache[ckpt_path] = load_compressor_decoder(ckpt_path, device)
        compressor_decoders[layer_idx], decoder_meta[layer_idx] = cache[ckpt_path]

    # 创建CS-GPT2
    cs_model = replace_mlp_with_cs(
        gpt2_model=original_model,
        compressor_decoders=compressor_decoders,
        layer_indices=layer_indices,
        device=device,
    )

    cs_params = count_parameters(cs_model)
    print(f"CS model parameters: {cs_params['total']:,}")
    print(f"Parameter change: {(cs_params['total'] - original_params['total']) / original_params['total'] * 100:+.2f}%")

    # 评估原始模型PPL
    print("\n" + "="*60)
    print("Evaluating Original GPT-2")
    print("="*60)

    if args.eval_ppl:
        original_ppl = evaluate_perplexity(
            original_model, tokenizer, device=device
        )
        print(f"Original PPL: {original_ppl['perplexity']:.2f}")

    if args.benchmark:
        original_speed = benchmark_inference_speed(
            original_model, tokenizer, device=device
        )
        print(f"Original Latency: {original_speed['mean_latency_ms']:.2f} ms")

    # 评估CS模型PPL
    print("\n" + "="*60)
    print(f"Evaluating CS-GPT-2 (layers {layer_indices})")
    print("="*60)

    if args.eval_ppl:
        cs_ppl = evaluate_perplexity(
            cs_model, tokenizer, device=device
        )
        print(f"CS-GPT2 PPL: {cs_ppl['perplexity']:.2f}")
        print(f"PPL Increase: {(cs_ppl['perplexity'] - original_ppl['perplexity']) / original_ppl['perplexity'] * 100:+.2f}%")

    if args.benchmark:
        cs_speed = benchmark_inference_speed(
            cs_model, tokenizer, device=device
        )
        print(f"CS-GPT2 Latency: {cs_speed['mean_latency_ms']:.2f} ms")
        print(f"Speedup: {original_speed['mean_latency_ms'] / cs_speed['mean_latency_ms']:.2f}x")

    # 打印总结
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Model: {args.model}")
    print(f"Replaced layers: {layer_indices}")
    compression_ratios = sorted({meta["compression_ratio"] for meta in decoder_meta.values()})
    if len(compression_ratios) == 1:
        compression_str = f"{compression_ratios[0]:.1%}"
    else:
        compression_str = f"{compression_ratios[0]:.1%} - {compression_ratios[-1]:.1%}"
    print(f"Compression ratio: {compression_str}")
    print()
    print(f"{'Metric':<25} {'Original':<15} {'CS-GPT2':<15} {'Change':<15}")
    print("-"*70)

    if args.eval_ppl:
        ppl_change = (cs_ppl['perplexity'] - original_ppl['perplexity']) / original_ppl['perplexity'] * 100
        print(f"{'Perplexity':<25} {original_ppl['perplexity']:<15.2f} {cs_ppl['perplexity']:<15.2f} {ppl_change:+.2f}%")

    if args.benchmark:
        speedup = original_speed['mean_latency_ms'] / cs_speed['mean_latency_ms']
        print(f"{'Latency (ms)':<25} {original_speed['mean_latency_ms']:<15.2f} {cs_speed['mean_latency_ms']:<15.2f} {speedup:.2f}x")

    param_change = (cs_params['total'] - original_params['total']) / original_params['total'] * 100
    print(f"{'Parameters':<25} {original_params['total']:<15,} {cs_params['total']:<15,} {param_change:+.2f}%")


if __name__ == "__main__":
    main()
