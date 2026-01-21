"""
FFN Activation Data Collection Script for OPT

OPT MLP 结构:
    h = RELU(fc1(x))   <- 收集这个 h
    output = fc2(h)

Usage:
    python scripts/collect_activations_opt.py --model facebook/opt-6.7b --num_samples 10000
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
    print("请安装依赖: pip install transformers datasets")
    sys.exit(1)


def parse_args():
    parser = argparse.ArgumentParser(description="Collect FFN activations from OPT")
    parser.add_argument("--model", type=str, default="facebook/opt-6.7b")
    parser.add_argument("--dataset", type=str, default="wikitext")
    parser.add_argument("--dataset_config", type=str, default="wikitext-2-raw-v1")
    parser.add_argument("--output_dir", type=str, default="data/activations_opt6.7b")
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--layers", type=str, default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", type=str, default="float16")
    return parser.parse_args()


class OPTActivationCollector:
    """收集 OPT FFN 层的中间激活"""

    def __init__(self, model, layers=None, max_samples=10000):
        self.model = model
        self.max_samples = max_samples
        self.hooks = []

        self.config = model.config
        self.num_layers = self.config.num_hidden_layers
        self.hidden_size = self.config.hidden_size
        self.intermediate_size = self.config.ffn_dim

        if layers is None:
            self.target_layers = list(range(self.num_layers))
        else:
            self.target_layers = layers

        self.activations = defaultdict(list)
        self.sample_counts = defaultdict(int)

        print(f"Model: {self.num_layers} layers, hidden={self.hidden_size}, ffn_dim={self.intermediate_size}")

    def _make_hook(self, layer_idx):
        def hook(module, input, output):
            if self.sample_counts[layer_idx] < self.max_samples:
                # output 是 RELU 后的激活
                act = output.detach().float().cpu()
                act = act.view(-1, act.shape[-1])

                num_to_add = min(act.shape[0], self.max_samples - self.sample_counts[layer_idx])
                if num_to_add > 0:
                    indices = torch.randperm(act.shape[0])[:num_to_add]
                    self.activations[layer_idx].append(act[indices])
                    self.sample_counts[layer_idx] += num_to_add
        return hook

    def register_hooks(self):
        for layer_idx in self.target_layers:
            # OPT: model.decoder.layers[i].fc1 后面有 activation_fn
            mlp = self.model.model.decoder.layers[layer_idx]
            # Hook activation function 的输出
            hook = mlp.activation_fn.register_forward_hook(self._make_hook(layer_idx))
            self.hooks.append(hook)
        print(f"Registered hooks on {len(self.target_layers)} layers")

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def get_activations(self):
        return {k: torch.cat(v, dim=0) for k, v in self.activations.items() if v}


def analyze_sparsity(activations, name=""):
    flat = activations.flatten()
    stats = {
        "shape": list(activations.shape),
        "mean": flat.mean().item(),
        "std": flat.std().item(),
        "sparsity_01": (flat.abs() < 0.01).float().mean().item(),
        "exact_zero": (flat == 0).float().mean().item(),
        "negative_ratio": (flat < 0).float().mean().item(),
    }

    sorted_abs = flat.abs().sort(descending=True).values
    total_energy = (sorted_abs ** 2).sum()
    stats["top_10_energy"] = ((sorted_abs[:int(len(sorted_abs)*0.1)] ** 2).sum() / total_energy).item()

    print(f"{name}: sparsity(<0.01)={stats['sparsity_01']*100:.1f}%, zeros={stats['exact_zero']*100:.1f}%")
    return stats


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nLoading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.eval()
    print(f"Model loaded! Layers={model.config.num_hidden_layers}, FFN_dim={model.config.ffn_dim}")

    target_layers = None if args.layers == "all" else [int(x) for x in args.layers.split(",")]

    collector = OPTActivationCollector(model, target_layers, args.num_samples)
    collector.register_hooks()

    # 加载数据
    print(f"\nLoading dataset: {args.dataset}")
    dataset = load_dataset(args.dataset, args.dataset_config, split="train")
    dataset = dataset.filter(lambda x: len(x["text"].strip()) > 100)

    def tokenize(examples):
        return tokenizer(examples["text"], truncation=True, max_length=args.max_length, padding="max_length")

    dataset = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)
    dataset.set_format(type="torch", columns=["input_ids", "attention_mask"])

    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    print(f"\nCollecting activations (target: {args.num_samples}/layer)...")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Collecting"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            _ = model(input_ids=input_ids, attention_mask=attention_mask)

            if min(collector.sample_counts.values()) >= args.num_samples:
                break

    collector.remove_hooks()
    activations = collector.get_activations()

    print(f"\n{'='*60}")
    print("Saving activations...")
    for layer_idx, act in activations.items():
        stats = analyze_sparsity(act, f"Layer {layer_idx}")
        save_path = output_dir / f"layer_{layer_idx}_activations.pt"
        torch.save({
            "activations": act,
            "layer_idx": layer_idx,
            "model": args.model,
            "intermediate_size": act.shape[1],
            "sparsity_stats": stats,
        }, save_path)

    print(f"\nDone! Saved to {output_dir}")
    print(f"Layers: {len(activations)}, Samples/layer: ~{args.num_samples}, FFN_dim: {model.config.ffn_dim}")


if __name__ == "__main__":
    main()
