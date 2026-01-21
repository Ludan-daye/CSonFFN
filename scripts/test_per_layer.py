"""
测试每一层单独压缩的效果
"""

import sys
from pathlib import Path
import torch
import json
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from integrate_and_eval import (
    load_compressor_decoder,
    replace_mlp_with_cs,
    evaluate_perplexity,
    count_parameters,
)

try:
    from transformers import GPT2LMHeadModel, GPT2Tokenizer
except ImportError:
    print("请安装依赖: pip install transformers datasets")
    sys.exit(1)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 加载原始模型
    print("Loading GPT-2...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    original_model = GPT2LMHeadModel.from_pretrained("gpt2")
    original_model = original_model.to(device)
    original_model.eval()

    # 评估原始模型
    print("\nEvaluating original model...")
    original_ppl = evaluate_perplexity(original_model, tokenizer, device=device)
    print(f"Original PPL: {original_ppl['perplexity']:.2f}")

    # 测试每一层
    results = []
    checkpoint_dir = Path("checkpoints/compressor")

    for layer_idx in range(12):
        print(f"\n{'='*50}")
        print(f"Testing Layer {layer_idx}")
        print(f"{'='*50}")

        # 加载该层的压缩器
        ckpt_path = checkpoint_dir / f"layer{layer_idx}_cr0.1" / "best_model.pt"
        if not ckpt_path.exists():
            print(f"  Checkpoint not found: {ckpt_path}")
            continue

        cd, meta = load_compressor_decoder(str(ckpt_path), device)

        # 创建压缩模型（只压缩这一层）
        cs_model = replace_mlp_with_cs(
            gpt2_model=original_model,
            compressor_decoders={layer_idx: cd},
            layer_indices=[layer_idx],
            device=device,
        )

        # 评估
        cs_ppl = evaluate_perplexity(cs_model, tokenizer, device=device)

        ppl_increase = (cs_ppl['perplexity'] - original_ppl['perplexity']) / original_ppl['perplexity'] * 100

        result = {
            "layer": layer_idx,
            "original_ppl": original_ppl['perplexity'],
            "cs_ppl": cs_ppl['perplexity'],
            "ppl_increase_pct": ppl_increase,
            "compression_ratio": meta['compression_ratio'],
        }
        results.append(result)

        print(f"  PPL: {original_ppl['perplexity']:.2f} → {cs_ppl['perplexity']:.2f} ({ppl_increase:+.2f}%)")

        # 清理
        del cs_model
        torch.cuda.empty_cache()

    # 输出结果
    print("\n" + "="*70)
    print("SUMMARY - Per Layer CS Compression (cr=0.1)")
    print("="*70)
    print(f"{'Layer':<8} {'Original PPL':<15} {'CS PPL':<15} {'PPL Increase':<15}")
    print("-"*70)

    for r in sorted(results, key=lambda x: x['ppl_increase_pct']):
        print(f"{r['layer']:<8} {r['original_ppl']:<15.2f} {r['cs_ppl']:<15.2f} {r['ppl_increase_pct']:+14.2f}%")

    # 保存结果
    output_path = Path("experiments/per_layer_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_path}")

    # 找出最佳层
    best = min(results, key=lambda x: x['ppl_increase_pct'])
    worst = max(results, key=lambda x: x['ppl_increase_pct'])
    print(f"\nBest layer:  {best['layer']} (PPL increase: {best['ppl_increase_pct']:+.2f}%)")
    print(f"Worst layer: {worst['layer']} (PPL increase: {worst['ppl_increase_pct']:+.2f}%)")


if __name__ == "__main__":
    main()
