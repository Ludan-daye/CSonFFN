"""
FFN Activation Data Collection Script for LLaMA-2

收集 LLaMA-2 模型中 FFN 层的中间激活数据。

LLaMA MLP 结构 (SwiGLU):
    gate = gate_proj(x)
    up = up_proj(x)
    h = SiLU(gate) * up   <- 我们要收集这个 h
    output = down_proj(h)

Usage:
    python scripts/collect_activations_llama.py --model meta-llama/Llama-2-7b-hf --num_samples 10000
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Dict, List, Optional
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
except ImportError:
    print("请安装依赖: pip install transformers datasets accelerate")
    sys.exit(1)


def parse_args():
    parser = argparse.ArgumentParser(description="Collect FFN activations from LLaMA-2")
    parser.add_argument("--model", type=str, default="meta-llama/Llama-2-7b-hf",
                       help="LLaMA model path or HuggingFace ID")
    parser.add_argument("--dataset", type=str, default="wikitext",
                       help="Dataset to use")
    parser.add_argument("--dataset_config", type=str, default="wikitext-2-raw-v1",
                       help="Dataset configuration")
    parser.add_argument("--output_dir", type=str, default="data/activations_llama2",
                       help="Output directory")
    parser.add_argument("--num_samples", type=int, default=10000,
                       help="Number of activation samples to collect per layer")
    parser.add_argument("--max_length", type=int, default=512,
                       help="Maximum sequence length")
    parser.add_argument("--batch_size", type=int, default=2,
                       help="Batch size (smaller for 7B model)")
    parser.add_argument("--layers", type=str, default="all",
                       help="Which layers to collect (all, or comma-separated: 0,1,2)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--dtype", type=str, default="float16",
                       choices=["float16", "bfloat16", "float32"],
                       help="Model dtype")
    return parser.parse_args()


class LLaMAActivationCollector:
    """
    收集 LLaMA FFN 层的中间激活

    LLaMA MLP (SwiGLU):
        gate = gate_proj(x)      # (batch, seq, intermediate_size)
        up = up_proj(x)          # (batch, seq, intermediate_size)
        h = SiLU(gate) * up      # <- 收集这个
        output = down_proj(h)
    """

    def __init__(
        self,
        model: nn.Module,
        layers: Optional[List[int]] = None,
        max_samples: int = 10000,
    ):
        self.model = model
        self.max_samples = max_samples
        self.hooks = []

        # 获取模型配置
        self.config = model.config
        self.num_layers = self.config.num_hidden_layers
        self.hidden_size = self.config.hidden_size
        self.intermediate_size = self.config.intermediate_size

        # 确定要收集的层
        if layers is None:
            self.target_layers = list(range(self.num_layers))
        else:
            self.target_layers = layers

        # 存储激活数据
        self.activations: Dict[int, List[torch.Tensor]] = defaultdict(list)
        self.sample_counts: Dict[int, int] = defaultdict(int)

        print(f"Model config: {self.num_layers} layers, "
              f"hidden_size={self.hidden_size}, "
              f"intermediate_size={self.intermediate_size}")

    def _make_hook(self, layer_idx: int):
        """创建 hook 来捕获 SwiGLU 后的激活"""
        def hook(module, input, output):
            # output 是 down_proj 的输入，即 SiLU(gate) * up
            # 我们需要在 down_proj 之前捕获
            if self.sample_counts[layer_idx] < self.max_samples:
                act = input[0].detach().float().cpu()
                batch_seq = act.shape[0] * act.shape[1]
                act = act.view(-1, act.shape[-1])

                num_to_add = min(
                    act.shape[0],
                    self.max_samples - self.sample_counts[layer_idx]
                )
                if num_to_add > 0:
                    indices = torch.randperm(act.shape[0])[:num_to_add]
                    self.activations[layer_idx].append(act[indices])
                    self.sample_counts[layer_idx] += num_to_add

        return hook

    def register_hooks(self):
        """注册 hooks 到 down_proj 的输入"""
        for layer_idx in self.target_layers:
            # LLaMA 结构: model.layers[i].mlp.down_proj
            mlp = self.model.model.layers[layer_idx].mlp
            hook = mlp.down_proj.register_forward_hook(self._make_hook(layer_idx))
            self.hooks.append(hook)

        print(f"Registered hooks on {len(self.target_layers)} layers")

    def remove_hooks(self):
        """移除所有 hooks"""
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def get_activations(self) -> Dict[int, torch.Tensor]:
        """获取收集的激活数据"""
        result = {}
        for layer_idx, acts in self.activations.items():
            if acts:
                result[layer_idx] = torch.cat(acts, dim=0)
        return result

    def get_stats(self) -> Dict[str, any]:
        """获取收集统计信息"""
        return {
            "num_layers": len(self.target_layers),
            "samples_per_layer": dict(self.sample_counts),
            "intermediate_size": self.intermediate_size,
            "hidden_size": self.hidden_size,
        }


def load_text_data(
    dataset_name: str,
    dataset_config: str,
    tokenizer,
    max_length: int,
    num_samples: int,
):
    """加载并预处理文本数据"""
    print(f"Loading dataset: {dataset_name}/{dataset_config}")

    if dataset_name == "wikitext":
        dataset = load_dataset(dataset_name, dataset_config, split="train")
        text_column = "text"
    else:
        dataset = load_dataset(dataset_name, dataset_config, split="train")
        text_column = "text"

    # 过滤空文本
    dataset = dataset.filter(lambda x: len(x[text_column].strip()) > 100)

    if len(dataset) > num_samples * 2:
        dataset = dataset.select(range(num_samples * 2))

    print(f"Dataset size: {len(dataset)}")

    def tokenize_function(examples):
        return tokenizer(
            examples[text_column],
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors="pt",
        )

    tokenized = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
    )

    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask"])
    return tokenized


def analyze_sparsity(activations: torch.Tensor, name: str = ""):
    """分析激活的稀疏性"""
    flat = activations.flatten()

    near_zero_01 = (flat.abs() < 0.01).float().mean().item()
    near_zero_001 = (flat.abs() < 0.001).float().mean().item()
    exact_zero = (flat == 0).float().mean().item()
    negative_ratio = (flat < 0).float().mean().item()

    mean = flat.mean().item()
    std = flat.std().item()

    sorted_abs = flat.abs().sort(descending=True).values
    total_energy = (sorted_abs ** 2).sum()
    top_10_energy = (sorted_abs[:int(len(sorted_abs)*0.1)] ** 2).sum() / total_energy
    top_20_energy = (sorted_abs[:int(len(sorted_abs)*0.2)] ** 2).sum() / total_energy

    print(f"\n{'='*50}")
    print(f"Sparsity Analysis: {name}")
    print(f"{'='*50}")
    print(f"Shape: {activations.shape}")
    print(f"Mean: {mean:.6f}, Std: {std:.6f}")
    print(f"Exact zeros: {exact_zero*100:.2f}%")
    print(f"Near zero (<0.01): {near_zero_01*100:.2f}%")
    print(f"Negative values: {negative_ratio*100:.2f}%")
    print(f"Top 10% energy: {top_10_energy*100:.2f}%")

    return {
        "shape": list(activations.shape),
        "mean": mean,
        "std": std,
        "exact_zero": exact_zero,
        "near_zero_01": near_zero_01,
        "near_zero_001": near_zero_001,
        "negative_ratio": negative_ratio,
        "top_10_energy": top_10_energy.item(),
        "top_20_energy": top_20_energy.item(),
    }


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 设置 dtype
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    dtype = dtype_map[args.dtype]

    # 加载模型和 tokenizer
    print(f"\nLoading model: {args.model}")
    print(f"This may take a while for 7B model...")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map="auto",  # 自动分配到可用 GPU
        low_cpu_mem_usage=True,
    )
    model.eval()

    print(f"Model loaded successfully!")
    print(f"Model config: {model.config.num_hidden_layers} layers, "
          f"hidden={model.config.hidden_size}, "
          f"intermediate={model.config.intermediate_size}")

    # 解析目标层
    if args.layers == "all":
        target_layers = None
    else:
        target_layers = [int(x) for x in args.layers.split(",")]

    # 创建激活收集器
    collector = LLaMAActivationCollector(
        model=model,
        layers=target_layers,
        max_samples=args.num_samples,
    )
    collector.register_hooks()

    # 加载数据
    dataset = load_text_data(
        dataset_name=args.dataset,
        dataset_config=args.dataset_config,
        tokenizer=tokenizer,
        max_length=args.max_length,
        num_samples=args.num_samples,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    # 收集激活
    print(f"\nCollecting activations (target: {args.num_samples} samples per layer)...")

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Processing batches"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            _ = model(input_ids=input_ids, attention_mask=attention_mask)

            min_samples = min(collector.sample_counts.values()) if collector.sample_counts else 0
            if min_samples >= args.num_samples:
                print(f"\nReached target: {args.num_samples} samples")
                break

    collector.remove_hooks()

    # 获取激活数据
    activations = collector.get_activations()
    stats = collector.get_stats()

    print(f"\nCollection complete!")
    print(f"Stats: {stats}")

    # 分析并保存每层的激活
    all_sparsity_stats = {}

    for layer_idx, act in activations.items():
        print(f"\nProcessing layer {layer_idx}...")

        sparsity_stats = analyze_sparsity(act, f"Layer {layer_idx}")
        all_sparsity_stats[f"layer_{layer_idx}"] = sparsity_stats

        save_path = output_dir / f"layer_{layer_idx}_activations.pt"
        torch.save({
            "activations": act,
            "layer_idx": layer_idx,
            "model": args.model,
            "num_samples": act.shape[0],
            "intermediate_size": act.shape[1],
            "sparsity_stats": sparsity_stats,
        }, save_path)
        print(f"Saved: {save_path} ({act.shape[0]} samples, {act.shape[1]} dims)")

    # 保存汇总信息
    summary = {
        "model": args.model,
        "dataset": args.dataset,
        "num_samples_per_layer": args.num_samples,
        "intermediate_size": model.config.intermediate_size,
        "hidden_size": model.config.hidden_size,
        "num_layers": model.config.num_hidden_layers,
        "sparsity_stats": all_sparsity_stats,
        "collection_stats": stats,
    }

    summary_path = output_dir / "summary.pt"
    torch.save(summary, summary_path)
    print(f"\nSaved summary: {summary_path}")

    # 打印总结
    print("\n" + "="*60)
    print("COLLECTION SUMMARY")
    print("="*60)
    print(f"Model: {args.model}")
    print(f"Layers collected: {len(activations)}")
    print(f"Samples per layer: ~{args.num_samples}")
    print(f"Activation dimension: {model.config.intermediate_size}")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
