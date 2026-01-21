"""
Integrate CS Module into GPT-2 and Evaluate (V2 - True Compression)

真正压缩版本：用 CS 模块替代原始 FFN，而不是在原始 FFN 上叠加。

三种模式：
1. "replace": 完全替换 FFN，只用 CS 模块 (真正压缩)
2. "bottleneck": 直接减少中间维度 (baseline)
3. "cs_addon": 原有设计，在 FFN 中间插入 CS (参数增加)

Usage:
    python scripts/integrate_and_eval_v2.py --mode replace --compression_ratio 0.25 --all_layers
    python scripts/integrate_and_eval_v2.py --mode bottleneck --compression_ratio 0.25 --all_layers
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

try:
    from transformers import GPT2LMHeadModel, GPT2Tokenizer
    from datasets import load_dataset
except ImportError:
    print("请安装依赖: pip install transformers datasets")
    sys.exit(1)

# 导入训练时定义的模块
sys.path.insert(0, str(Path(__file__).parent))
from train_compressor import LearnedCompressor, LearnedDecoder, CompressorDecoder


class BottleneckMLP(nn.Module):
    """
    直接减少中间维度的 MLP (Baseline)

    原始: x → W1(768→3072) → GELU → W2(3072→768)
    Bottleneck: x → W1(768→m) → GELU → W2(m→768)
    """

    def __init__(
        self,
        hidden_size: int,
        bottleneck_dim: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.c_fc = nn.Linear(hidden_size, bottleneck_dim)
        self.act = nn.GELU()
        self.c_proj = nn.Linear(bottleneck_dim, hidden_size)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        h = self.c_fc(hidden_states)
        h = self.act(h)
        h = self.c_proj(h)
        h = self.dropout(h)
        return h


class CSMLP_Replace(nn.Module):
    """
    真正压缩的 CS-MLP：完全替代原始 FFN

    原始: x → W1(768→3072) → GELU → W2(3072→768)
    CS-Replace: x → Encoder(768→m) → Decoder(m→768)

    其中 Encoder 和 Decoder 从预训练的 compressor/decoder 初始化
    """

    def __init__(
        self,
        hidden_size: int,
        compressed_dim: int,
        decoder_architecture: str = "linear",
        dropout: float = 0.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.compressed_dim = compressed_dim

        # Encoder: 768 → m
        self.encoder = nn.Linear(hidden_size, compressed_dim)
        self.act = nn.GELU()

        # Decoder: m → 768
        if decoder_architecture == "linear":
            self.decoder = nn.Linear(compressed_dim, hidden_size)
        else:
            # MLP decoder
            self.decoder = nn.Sequential(
                nn.Linear(compressed_dim, compressed_dim * 2),
                nn.LayerNorm(compressed_dim * 2),
                nn.GELU(),
                nn.Linear(compressed_dim * 2, hidden_size),
            )

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        h = self.encoder(hidden_states)
        h = self.act(h)
        h = self.decoder(h)
        h = self.dropout(h)
        return h

    @classmethod
    def from_pretrained_cs(
        cls,
        original_mlp: nn.Module,
        compressor_decoder: CompressorDecoder,
        hidden_size: int,
        decoder_architecture: str = "linear",
    ):
        """
        从预训练的 compressor-decoder 初始化

        原始 FFN: output = c_proj(GELU(c_fc(x)))
        其中: c_fc: (hidden, d_ff), c_proj: (d_ff, hidden)

        CS 模块在 h = GELU(c_fc(x)) 空间上操作:
        y = Φ @ h, h_rec = D(y)

        新结构需要:
        encoder: (hidden, m) 使得 GELU(encoder(x)) ≈ Φ @ GELU(c_fc(x))
        decoder: (m, hidden) 使得 decoder(y) ≈ c_proj(D(y))

        由于 GELU 是非线性的，我们不能直接合并。
        这里用简化方案：直接用预训练的压缩维度，随机初始化 encoder/decoder。
        """
        compressed_dim = compressor_decoder.compressed_dim

        model = cls(
            hidden_size=hidden_size,
            compressed_dim=compressed_dim,
            decoder_architecture=decoder_architecture,
        )

        # 由于 GELU 的非线性，无法直接合并权重
        # 这里使用随机初始化，后续可以通过知识蒸馏来训练
        # 但至少维度是从预训练模型得到的

        return model


class CSMLP_Addon(nn.Module):
    """
    原有设计：在 FFN 中间插入 CS 模块（参数会增加）
    """

    def __init__(
        self,
        original_mlp: nn.Module,
        compressor: LearnedCompressor,
        decoder: LearnedDecoder,
    ):
        super().__init__()
        self.c_fc = original_mlp.c_fc
        self.c_proj = original_mlp.c_proj
        self.act = original_mlp.act
        self.dropout = original_mlp.dropout if hasattr(original_mlp, 'dropout') else nn.Identity()

        self.compressor = compressor
        self.decoder = decoder

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        h = self.c_fc(hidden_states)
        h = self.act(h)

        # CS 压缩和解码
        y = self.compressor(h)
        h_rec = self.decoder(y)

        output = self.c_proj(h_rec)
        output = self.dropout(output)
        return output


class CSMLP_Efficient(nn.Module):
    """
    高效设计：保留 c_fc 和 c_proj，但用线性压缩/解码替代 MLP decoder

    这种设计：
    - 保留预训练的 c_fc 和 c_proj
    - 只在中间插入线性的 Φ 和 Φ^T（伪逆）
    - 参数增加较少：2 × m × d_ff

    结构：
    h = GELU(c_fc(x))           # (batch, seq, d_ff)
    y = Φ @ h                   # (batch, seq, m) - 压缩
    h_rec = Φ^T @ y             # (batch, seq, d_ff) - 线性解码
    output = c_proj(h_rec)      # (batch, seq, hidden)
    """

    def __init__(
        self,
        original_mlp: nn.Module,
        d_ff: int,
        compressed_dim: int,
    ):
        super().__init__()
        self.c_fc = original_mlp.c_fc
        self.c_proj = original_mlp.c_proj
        self.act = original_mlp.act
        self.dropout = original_mlp.dropout if hasattr(original_mlp, 'dropout') else nn.Identity()

        # 线性压缩和解码
        self.compressor = nn.Linear(d_ff, compressed_dim, bias=False)
        self.decoder = nn.Linear(compressed_dim, d_ff, bias=False)

        # 初始化为正交矩阵的一部分
        nn.init.orthogonal_(self.compressor.weight)
        # decoder 初始化为 compressor 的转置
        with torch.no_grad():
            self.decoder.weight.copy_(self.compressor.weight.T)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        h = self.c_fc(hidden_states)
        h = self.act(h)

        # 线性压缩和解码
        y = self.compressor(h)
        h_rec = self.decoder(y)

        output = self.c_proj(h_rec)
        output = self.dropout(output)
        return output

    @classmethod
    def from_pretrained_cs(
        cls,
        original_mlp: nn.Module,
        compressor_decoder: CompressorDecoder,
        d_ff: int,
    ):
        """从预训练的 compressor 初始化"""
        compressed_dim = compressor_decoder.compressed_dim

        model = cls(
            original_mlp=original_mlp,
            d_ff=d_ff,
            compressed_dim=compressed_dim,
        )

        # 复制预训练的压缩矩阵
        with torch.no_grad():
            model.compressor.weight.copy_(compressor_decoder.compressor.weight)

            # 对于 decoder，尝试使用 compressor 的伪逆
            # 或者如果预训练 decoder 是线性的，直接使用
            if hasattr(compressor_decoder.decoder, 'decoder'):
                if isinstance(compressor_decoder.decoder.decoder, nn.Linear):
                    model.decoder.weight.copy_(compressor_decoder.decoder.decoder.weight)
                else:
                    # MLP decoder，使用 compressor 的转置
                    model.decoder.weight.copy_(compressor_decoder.compressor.weight.T)
            else:
                model.decoder.weight.copy_(compressor_decoder.compressor.weight.T)

        return model


def load_compressor_decoder(checkpoint_path: str, device: torch.device) -> Tuple[CompressorDecoder, Dict[str, Any]]:
    """加载训练好的压缩-解码器"""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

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

    meta = {
        "d_ff": d_ff,
        "compression_ratio": compression_ratio,
        "compressed_dim": model.compressed_dim,
        "decoder_architecture": decoder_arch,
        "val_mse": checkpoint.get("val_mse", 0),
    }

    return model, meta


def replace_mlp(
    gpt2_model: nn.Module,
    layer_indices: List[int],
    mode: str,
    compression_ratio: float,
    compressor_decoders: Optional[Dict[int, CompressorDecoder]] = None,
    device: torch.device = None,
) -> nn.Module:
    """
    替换 GPT-2 的 MLP 层

    Args:
        mode: "replace", "bottleneck", "cs_addon", "efficient"
    """
    model = copy.deepcopy(gpt2_model)
    hidden_size = model.config.n_embd
    d_ff = model.config.n_embd * 4
    compressed_dim = int(d_ff * compression_ratio)

    for layer_idx in layer_indices:
        original_mlp = model.transformer.h[layer_idx].mlp

        if mode == "bottleneck":
            # 直接减少中间维度
            new_mlp = BottleneckMLP(
                hidden_size=hidden_size,
                bottleneck_dim=compressed_dim,
            )

        elif mode == "replace":
            # 用 CS 模块完全替代 FFN
            if compressor_decoders and layer_idx in compressor_decoders:
                new_mlp = CSMLP_Replace.from_pretrained_cs(
                    original_mlp=original_mlp,
                    compressor_decoder=compressor_decoders[layer_idx],
                    hidden_size=hidden_size,
                    decoder_architecture="linear",
                )
            else:
                # 随机初始化
                new_mlp = CSMLP_Replace(
                    hidden_size=hidden_size,
                    compressed_dim=compressed_dim,
                    decoder_architecture="linear",
                )

        elif mode == "cs_addon":
            # 原有设计：在 FFN 中间插入 CS（使用 MLP decoder）
            if not compressor_decoders or layer_idx not in compressor_decoders:
                raise ValueError(f"cs_addon mode requires pretrained compressor for layer {layer_idx}")
            cd = compressor_decoders[layer_idx]
            new_mlp = CSMLP_Addon(
                original_mlp=original_mlp,
                compressor=copy.deepcopy(cd.compressor),
                decoder=copy.deepcopy(cd.decoder),
            )

        elif mode == "efficient":
            # 高效设计：保留原始 FFN，使用线性 CS 模块
            if compressor_decoders and layer_idx in compressor_decoders:
                new_mlp = CSMLP_Efficient.from_pretrained_cs(
                    original_mlp=original_mlp,
                    compressor_decoder=compressor_decoders[layer_idx],
                    d_ff=d_ff,
                )
            else:
                # 随机初始化
                new_mlp = CSMLP_Efficient(
                    original_mlp=original_mlp,
                    d_ff=d_ff,
                    compressed_dim=compressed_dim,
                )
        else:
            raise ValueError(f"Unknown mode: {mode}")

        model.transformer.h[layer_idx].mlp = new_mlp
        print(f"Replaced layer {layer_idx} MLP with {mode}")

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
    """评估模型的困惑度"""
    model.eval()

    dataset = load_dataset(dataset_name, dataset_config, split=split)
    text = "\n\n".join([item["text"] for item in dataset if item["text"].strip()])

    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids.to(device)

    seq_len = input_ids.size(1)
    print(f"Evaluating on {seq_len} tokens...")

    nlls = []
    prev_end_loc = 0

    for begin_loc in tqdm(range(0, seq_len, stride), desc="Computing PPL"):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc

        input_chunk = input_ids[:, begin_loc:end_loc]

        with torch.no_grad():
            outputs = model(input_chunk, labels=input_chunk)
            neg_log_likelihood = outputs.loss * trg_len

        nlls.append(neg_log_likelihood)

        prev_end_loc = end_loc
        if end_loc >= seq_len:
            break

    total_nll = torch.stack(nlls).sum()
    ppl = torch.exp(total_nll / seq_len)

    return {
        "perplexity": ppl.item(),
        "total_tokens": seq_len,
    }


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """统计参数量"""
    total = sum(p.numel() for p in model.parameters())
    return {"total": total}


def parse_args():
    parser = argparse.ArgumentParser(description="Integrate CS module into GPT-2 (V2)")
    parser.add_argument("--mode", type=str, default="efficient",
                       choices=["replace", "bottleneck", "cs_addon", "efficient"],
                       help="Compression mode")
    parser.add_argument("--compression_ratio", type=float, default=0.25,
                       help="Compression ratio")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints/compressor",
                       help="Directory with pretrained compressor-decoders")
    parser.add_argument("--model", type=str, default="gpt2",
                       help="GPT-2 model variant")
    parser.add_argument("--layer", type=int, default=6,
                       help="Single layer to replace")
    parser.add_argument("--all_layers", action="store_true",
                       help="Replace all layers")
    parser.add_argument("--layers", type=str, default=None,
                       help="Specific layers (comma-separated)")
    parser.add_argument("--device", type=str, default="auto",
                       help="Device")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    # 加载原始模型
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
    print(f"Mode: {args.mode}")
    print(f"Compression ratio: {args.compression_ratio:.1%}")

    # 加载预训练的 compressor-decoder（如果需要）
    compressor_decoders = None
    if args.mode in ["replace", "cs_addon", "efficient"]:
        compressor_decoders = {}
        checkpoint_dir = Path(args.checkpoint_dir)

        # 尝试找到对应压缩率的 checkpoints
        for layer_idx in layer_indices:
            # 先尝试精确匹配
            ckpt_path = checkpoint_dir / f"layer{layer_idx}_cr{args.compression_ratio}" / "best_model.pt"
            if not ckpt_path.exists():
                # 尝试 0.1 作为备选
                ckpt_path = checkpoint_dir / f"layer{layer_idx}_cr0.1" / "best_model.pt"

            if ckpt_path.exists():
                cd, meta = load_compressor_decoder(str(ckpt_path), device)
                compressor_decoders[layer_idx] = cd
                print(f"  Layer {layer_idx}: loaded (MSE={meta['val_mse']:.6f})")
            else:
                print(f"  Layer {layer_idx}: no pretrained checkpoint, using random init")

    # 创建压缩模型
    compressed_model = replace_mlp(
        gpt2_model=original_model,
        layer_indices=layer_indices,
        mode=args.mode,
        compression_ratio=args.compression_ratio,
        compressor_decoders=compressor_decoders,
        device=device,
    )

    compressed_params = count_parameters(compressed_model)
    param_change = (compressed_params['total'] - original_params['total']) / original_params['total'] * 100
    print(f"\nCompressed model parameters: {compressed_params['total']:,}")
    print(f"Parameter change: {param_change:+.2f}%")

    # 评估原始模型
    print("\n" + "="*60)
    print("Evaluating Original GPT-2")
    print("="*60)
    original_ppl = evaluate_perplexity(original_model, tokenizer, device=device)
    print(f"Original PPL: {original_ppl['perplexity']:.2f}")

    # 评估压缩模型
    print("\n" + "="*60)
    print(f"Evaluating Compressed GPT-2 ({args.mode})")
    print("="*60)
    compressed_ppl = evaluate_perplexity(compressed_model, tokenizer, device=device)
    print(f"Compressed PPL: {compressed_ppl['perplexity']:.2f}")

    ppl_change = (compressed_ppl['perplexity'] - original_ppl['perplexity']) / original_ppl['perplexity'] * 100

    # 总结
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Model: {args.model}")
    print(f"Mode: {args.mode}")
    print(f"Replaced layers: {layer_indices}")
    print(f"Compression ratio: {args.compression_ratio:.1%}")
    print()
    print(f"{'Metric':<25} {'Original':<15} {'Compressed':<15} {'Change':<15}")
    print("-"*70)
    print(f"{'Perplexity':<25} {original_ppl['perplexity']:<15.2f} {compressed_ppl['perplexity']:<15.2f} {ppl_change:+.2f}%")
    print(f"{'Parameters':<25} {original_params['total']:<15,} {compressed_params['total']:<15,} {param_change:+.2f}%")

    # 计算 FFN 层的参数压缩情况
    d_ff = original_model.config.n_embd * 4
    hidden_size = original_model.config.n_embd
    original_ffn_params = 2 * hidden_size * d_ff  # W1 + W2

    if args.mode == "bottleneck" or args.mode == "replace":
        compressed_dim = int(d_ff * args.compression_ratio)
        compressed_ffn_params = 2 * hidden_size * compressed_dim
        ffn_compression = compressed_ffn_params / original_ffn_params * 100
        print(f"\nPer-layer FFN compression: {original_ffn_params:,} → {compressed_ffn_params:,} ({ffn_compression:.1f}%)")


if __name__ == "__main__":
    main()
