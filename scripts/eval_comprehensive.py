"""
多维度评估每层 CS 压缩效果

评估维度：
1. PPL (困惑度)
2. 重建误差 (MSE, Cosine Similarity)
3. 激活稀疏性
4. 推理速度
5. 生成质量对比
6. 参数量变化
"""

import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F
import json
import numpy as np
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
    from datasets import load_dataset
except ImportError:
    print("请安装依赖: pip install transformers datasets")
    sys.exit(1)


def load_activation_stats(data_dir: Path, layer_idx: int) -> dict:
    """加载激活数据的统计信息"""
    data_path = data_dir / f"layer_{layer_idx}_activations.pt"
    if not data_path.exists():
        return None

    data = torch.load(data_path, weights_only=False)
    activations = data["activations"]

    # 计算稀疏性指标
    flat = activations.flatten()

    stats = {
        "num_samples": activations.shape[0],
        "dim": activations.shape[1],
        "mean": flat.mean().item(),
        "std": flat.std().item(),
        "sparsity_01": (flat.abs() < 0.01).float().mean().item(),  # 近零比例
        "sparsity_001": (flat.abs() < 0.001).float().mean().item(),
        "exact_zero": (flat == 0).float().mean().item(),
        "negative_ratio": (flat < 0).float().mean().item(),
    }

    # Top-k 能量占比
    sorted_abs = flat.abs().sort(descending=True).values
    total_energy = (sorted_abs ** 2).sum()
    stats["top_10_energy"] = ((sorted_abs[:int(len(sorted_abs)*0.1)] ** 2).sum() / total_energy).item()
    stats["top_20_energy"] = ((sorted_abs[:int(len(sorted_abs)*0.2)] ** 2).sum() / total_energy).item()

    return stats


def evaluate_reconstruction(compressor_decoder, data_dir: Path, layer_idx: int, device, num_samples=5000):
    """评估重建质量"""
    data_path = data_dir / f"layer_{layer_idx}_activations.pt"
    if not data_path.exists():
        return None

    data = torch.load(data_path, weights_only=False)
    activations = data["activations"][:num_samples].to(device)

    compressor_decoder.eval()
    with torch.no_grad():
        h_rec, y = compressor_decoder(activations)

        # MSE
        mse = F.mse_loss(h_rec, activations).item()
        rmse = np.sqrt(mse)

        # 相对误差
        relative_error = (torch.norm(h_rec - activations) / torch.norm(activations)).item()

        # 余弦相似度
        cosine_sim = F.cosine_similarity(activations, h_rec, dim=-1).mean().item()

        # 逐样本相关系数
        correlations = []
        for i in range(min(100, len(activations))):
            corr = torch.corrcoef(torch.stack([activations[i], h_rec[i]]))[0, 1].item()
            if not np.isnan(corr):
                correlations.append(corr)
        avg_correlation = np.mean(correlations) if correlations else 0

        # 压缩后的稀疏性
        compressed_sparsity = (y.abs() < 0.01).float().mean().item()

    return {
        "mse": mse,
        "rmse": rmse,
        "relative_error": relative_error,
        "cosine_similarity": cosine_sim,
        "avg_correlation": avg_correlation,
        "compressed_sparsity": compressed_sparsity,
        "compression_dim": y.shape[-1],
    }


def benchmark_speed(model, tokenizer, device, num_runs=20):
    """测试推理速度"""
    model.eval()
    input_text = "The quick brown fox jumps over the lazy dog. " * 10
    inputs = tokenizer(input_text, return_tensors="pt", max_length=256, truncation=True)
    input_ids = inputs["input_ids"].to(device)

    # Warmup
    with torch.no_grad():
        for _ in range(5):
            _ = model(input_ids)

    if device.type == "cuda":
        torch.cuda.synchronize()

    # Timing
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            _ = model(input_ids)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)

    return {
        "mean_ms": np.mean(times),
        "std_ms": np.std(times),
        "min_ms": np.min(times),
        "max_ms": np.max(times),
    }


def generate_samples(model, tokenizer, device, prompts=None):
    """生成文本样本"""
    if prompts is None:
        prompts = [
            "The meaning of life is",
            "In the year 2050, technology will",
            "The best way to learn programming is",
        ]

    model.eval()
    generations = []

    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model.generate(
                inputs["input_ids"],
                max_new_tokens=50,
                num_return_sequences=1,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )
        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
        generations.append({
            "prompt": prompt,
            "generated": generated,
        })

    return generations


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

    original_params = count_parameters(original_model)

    # 原始模型基准
    print("\n" + "="*70)
    print("Original Model Baseline")
    print("="*70)

    print("Evaluating PPL...")
    original_ppl = evaluate_perplexity(original_model, tokenizer, device=device)
    print(f"Original PPL: {original_ppl['perplexity']:.2f}")

    print("Benchmarking speed...")
    original_speed = benchmark_speed(original_model, tokenizer, device)
    print(f"Original Speed: {original_speed['mean_ms']:.2f} ms")

    print("Generating samples...")
    original_generations = generate_samples(original_model, tokenizer, device)

    # 测试每一层
    results = []
    checkpoint_dir = Path("checkpoints/compressor")
    data_dir = Path("data/activations_gpt2_50k")

    for layer_idx in range(12):
        print(f"\n{'='*70}")
        print(f"Layer {layer_idx}")
        print(f"{'='*70}")

        result = {"layer": layer_idx}

        # 1. 激活稀疏性统计
        print("  Loading activation stats...")
        activation_stats = load_activation_stats(data_dir, layer_idx)
        if activation_stats:
            result["activation_stats"] = activation_stats
            print(f"    Sparsity (<0.01): {activation_stats['sparsity_01']*100:.1f}%")
            print(f"    Top-10% energy: {activation_stats['top_10_energy']*100:.1f}%")

        # 2. 加载压缩器并评估重建
        ckpt_path = checkpoint_dir / f"layer{layer_idx}_cr0.1" / "best_model.pt"
        if not ckpt_path.exists():
            print(f"  Checkpoint not found!")
            continue

        cd, meta = load_compressor_decoder(str(ckpt_path), device)
        result["compression_ratio"] = meta["compression_ratio"]
        result["compressed_dim"] = meta["compressed_dim"]

        print("  Evaluating reconstruction...")
        recon_stats = evaluate_reconstruction(cd, data_dir, layer_idx, device)
        if recon_stats:
            result["reconstruction"] = recon_stats
            print(f"    RMSE: {recon_stats['rmse']:.4f}")
            print(f"    Cosine Similarity: {recon_stats['cosine_similarity']:.4f}")
            print(f"    Relative Error: {recon_stats['relative_error']*100:.2f}%")

        # 3. 创建压缩模型
        cs_model = replace_mlp_with_cs(
            gpt2_model=original_model,
            compressor_decoders={layer_idx: cd},
            layer_indices=[layer_idx],
            device=device,
        )

        cs_params = count_parameters(cs_model)
        param_change = (cs_params['total'] - original_params['total']) / original_params['total'] * 100
        result["param_change_pct"] = param_change

        # 4. PPL
        print("  Evaluating PPL...")
        cs_ppl = evaluate_perplexity(cs_model, tokenizer, device=device)
        ppl_increase = (cs_ppl['perplexity'] - original_ppl['perplexity']) / original_ppl['perplexity'] * 100
        result["ppl"] = cs_ppl['perplexity']
        result["ppl_increase_pct"] = ppl_increase
        print(f"    PPL: {cs_ppl['perplexity']:.2f} ({ppl_increase:+.2f}%)")

        # 5. 推理速度
        print("  Benchmarking speed...")
        cs_speed = benchmark_speed(cs_model, tokenizer, device)
        speedup = original_speed['mean_ms'] / cs_speed['mean_ms']
        result["speed_ms"] = cs_speed['mean_ms']
        result["speedup"] = speedup
        print(f"    Speed: {cs_speed['mean_ms']:.2f} ms ({speedup:.2f}x)")

        # 6. 生成质量
        print("  Generating samples...")
        cs_generations = generate_samples(cs_model, tokenizer, device)
        result["generations"] = cs_generations

        results.append(result)

        # 清理
        del cs_model
        torch.cuda.empty_cache()

    # 输出综合结果
    print("\n" + "="*100)
    print("COMPREHENSIVE SUMMARY - Per Layer CS Compression (cr=0.1)")
    print("="*100)

    print(f"\n{'Layer':<6} {'PPL↑%':<10} {'RMSE':<10} {'CosSim':<10} {'Sparsity':<10} {'Speed':<10} {'Params↑%':<10}")
    print("-"*100)

    for r in sorted(results, key=lambda x: x.get('ppl_increase_pct', 999)):
        layer = r['layer']
        ppl_inc = r.get('ppl_increase_pct', 0)
        rmse = r.get('reconstruction', {}).get('rmse', 0)
        cos_sim = r.get('reconstruction', {}).get('cosine_similarity', 0)
        sparsity = r.get('activation_stats', {}).get('sparsity_01', 0) * 100
        speed = r.get('speedup', 0)
        params = r.get('param_change_pct', 0)

        print(f"{layer:<6} {ppl_inc:+9.2f}% {rmse:<10.4f} {cos_sim:<10.4f} {sparsity:<9.1f}% {speed:<9.2f}x {params:+9.2f}%")

    # 保存完整结果
    output_path = Path("experiments/comprehensive_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 转换为可序列化格式
    save_results = []
    for r in results:
        save_r = {}
        for k, v in r.items():
            if k == "generations":
                save_r[k] = v
            elif isinstance(v, dict):
                save_r[k] = {kk: float(vv) if isinstance(vv, (np.floating, float)) else vv for kk, vv in v.items()}
            elif isinstance(v, (np.floating, float)):
                save_r[k] = float(v)
            else:
                save_r[k] = v
        save_results.append(save_r)

    with open(output_path, "w") as f:
        json.dump({
            "original_ppl": original_ppl['perplexity'],
            "original_speed_ms": original_speed['mean_ms'],
            "original_params": original_params['total'],
            "original_generations": original_generations,
            "per_layer_results": save_results,
        }, f, indent=2)

    print(f"\nFull results saved to: {output_path}")

    # 打印生成对比示例
    print("\n" + "="*100)
    print("GENERATION COMPARISON (Prompt: 'The meaning of life is')")
    print("="*100)
    print(f"\nOriginal: {original_generations[0]['generated']}")

    for r in sorted(results, key=lambda x: x.get('ppl_increase_pct', 999))[:3]:
        if 'generations' in r:
            print(f"\nLayer {r['layer']} (PPL +{r['ppl_increase_pct']:.2f}%): {r['generations'][0]['generated']}")


if __name__ == "__main__":
    main()
