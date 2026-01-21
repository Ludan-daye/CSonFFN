#!/usr/bin/env python
"""
评估所有32层的单层CS压缩效果
输出详细的中文结果表格
"""
import os
import sys
import torch
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import subprocess
import json

PROJECT_ROOT = Path(__file__).parent.parent
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints/compressor_opt6.7b"
RESULTS_FILE = PROJECT_ROOT / "results/eval_all_layers.json"


def eval_single_layer(layer: int):
    """评估单层压缩效果，返回PPL"""
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts/eval_opt.py"),
        "--layers", str(layer),
        "--max_samples", "50",
        "--checkpoint_dir", "checkpoints/compressor_opt6.7b"
    ]
    
    result = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True
    )
    
    output = result.stdout
    
    # 解析结果
    baseline_ppl = None
    compressed_ppl = None
    
    for line in output.split('\n'):
        if 'Baseline:' in line and 'PPL' not in line:
            try:
                baseline_ppl = float(line.split(':')[1].strip())
            except:
                pass
        if 'Compressed:' in line:
            try:
                compressed_ppl = float(line.split(':')[1].strip())
            except:
                pass
    
    return layer, baseline_ppl, compressed_ppl


def load_checkpoint_info(layer: int):
    """加载checkpoint信息"""
    ckpt_path = CHECKPOINT_DIR / f"layer{layer}_cr0.05" / "best_model.pt"
    if not ckpt_path.exists():
        return None
    
    ckpt = torch.load(ckpt_path, map_location="cpu")
    return {
        "layer": layer,
        "d_ff": ckpt.get("d_ff"),
        "compressed_dim": ckpt.get("compressed_dim"),
        "compression_ratio": ckpt.get("compression_ratio"),
        "decoder_architecture": ckpt.get("decoder_architecture"),
        "dropout": ckpt.get("dropout"),
        "epoch": ckpt.get("epoch"),
        "val_mse": ckpt.get("val_mse"),
    }


def main():
    print("="*80)
    print("OPT-6.7B 全部 32 层单层压缩评估")
    print("="*80)
    
    # 首先收集所有层的训练信息
    print("\n【训练参数汇总】")
    print("-"*80)
    print(f"{'层':>4} | {'d_ff':>6} | {'压缩维度':>8} | {'压缩比':>6} | {'解码器':>8} | {'Epoch':>5} | {'val_mse':>12}")
    print("-"*80)
    
    all_info = []
    for layer in range(32):
        info = load_checkpoint_info(layer)
        if info:
            all_info.append(info)
            print(f"{info['layer']:>4} | {info['d_ff']:>6} | {info['compressed_dim']:>8} | {info['compression_ratio']:>6.2f} | {info['decoder_architecture']:>8} | {info['epoch']:>5} | {info['val_mse']:>12.6f}")
    
    print("\n" + "="*80)
    print("开始评估每层PPL（这需要一些时间...）")
    print("="*80)
    
    # 逐层评估（因为需要加载大模型，不能真正并行）
    results = []
    baseline_ppl = 22.67  # 已知的baseline
    
    for layer in range(32):
        print(f"\n评估 Layer {layer}...")
        layer_id, b_ppl, c_ppl = eval_single_layer(layer)
        
        if c_ppl is not None:
            ppl_change = (c_ppl - baseline_ppl) / baseline_ppl * 100
            results.append({
                "layer": layer,
                "baseline_ppl": baseline_ppl,
                "compressed_ppl": c_ppl,
                "ppl_change_pct": ppl_change,
            })
            print(f"  Layer {layer}: PPL {baseline_ppl:.2f} → {c_ppl:.2f} ({ppl_change:+.2f}%)")
        else:
            print(f"  Layer {layer}: 评估失败")
    
    # 输出最终结果
    print("\n" + "="*80)
    print("【完整评估结果】")
    print("="*80)
    print(f"{'层':>4} | {'val_mse':>12} | {'基准PPL':>8} | {'压缩后PPL':>10} | {'PPL变化':>10} | {'可用性':>6}")
    print("-"*80)
    
    for r in results:
        layer = r['layer']
        info = next((i for i in all_info if i['layer'] == layer), None)
        val_mse = info['val_mse'] if info else 0
        
        ppl_change = r['ppl_change_pct']
        if ppl_change < 1:
            status = "✅"
        elif ppl_change < 5:
            status = "⚠️"
        else:
            status = "❌"
        
        print(f"{layer:>4} | {val_mse:>12.6f} | {r['baseline_ppl']:>8.2f} | {r['compressed_ppl']:>10.2f} | {ppl_change:>+9.2f}% | {status:>6}")
    
    # 保存结果
    RESULTS_FILE.parent.mkdir(exist_ok=True)
    with open(RESULTS_FILE, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n结果已保存到: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
