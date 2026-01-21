# CS-FFN

Compressed Sensing for FFN Compression in Vision Transformers (ViT) and Large Language Models (GPT-2, OPT).

## 核心思想

利用 Transformer FFN 层中间激活的**稀疏性**，通过压缩感知技术实现激活压缩：

```
原始 FFN:  h = σ(W1·x)  →  output = W2·h
CS-FFN:    h = σ(W1·x)  →  y = Φ·h (压缩)  →  h' = D(y) (恢复)  →  output = W2·h'
```

## OPT-6.7B 实验结果

### 单层压缩效果（CR=5%，16384→819维）

| 层区间 | PPL变化范围 | 可用性 |
|--------|-------------|--------|
| Layer 0 | +220% | ❌ 不可用（首层敏感） |
| Layer 1-4 | +0.79% ~ +4.90% | ⚠️ 部分可用 |
| **Layer 5-13** | **-0.53% ~ +0.93%** | **✅ 最佳区间** |
| Layer 14-18 | +0.35% ~ +1.37% | ✅ 可用 |
| Layer 19-28 | +1.01% ~ +4.15% | ⚠️ 勉强可用 |
| Layer 29-31 | +5.38% ~ +19.28% | ❌ 不可用（末层敏感） |

### 多层压缩组合效果

| 组合 | 层号 | PPL | PPL变化 | 激活内存节省 |
|------|------|-----|---------|--------------|
| **2层（最佳）** | 7,8 | 22.53 | **-0.62%** | 30.4 MB |
| 2层（间隔） | 7,9 | 22.55 | -0.53% | 30.4 MB |
| 3层（间隔） | 5,7,9 | 23.04 | +1.63% | 45.6 MB |
| 3层（相邻） | 6,7,8 | 23.10 | +1.90% | 45.6 MB |
| 4层（相邻） | 5,6,7,8 | 25.60 | +12.92% | 60.8 MB |
| 5层（相邻） | 5,6,7,8,9 | 30.55 | +34.76% | 76.0 MB |

**基准 PPL: 22.67**

### 关键发现

1. **单层压缩可行**：中间层（5-18）单层压缩 PPL 变化 < 1%
2. **2层压缩最佳**：Layer 7,8 组合 PPL 反而下降 0.62%
3. **误差累积严重**：超过3层后 PPL 快速退化
4. **首末层敏感**：Layer 0 和 Layer 29-31 不可压缩
5. **MSE ≠ PPL影响**：Layer 0 的 MSE 最低但 PPL 影响最大

### 压缩优势

| 指标 | 原始 | 压缩后（单层） | 变化 |
|------|------|----------------|------|
| 激活维度 | 16,384 | 819 | -95% |
| 激活内存/层 | 16.0 MB | 0.8 MB | -95% |
| PPL（Layer 7,8） | 22.67 | 22.53 | -0.62% |

## Setup
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

GPT-2 scripts require extra deps:
```bash
pip install transformers datasets
```

## Config
`configs/default.yaml` is the main entry for training and evaluation settings.

## Train CS-ViT
```bash
python scripts/train.py --config configs/default.yaml --data_dir /path/to/imagenet
```

Common overrides:
`--compression_ratio`, `--measurement_type`, `--recovery_type`,
`--epochs`, `--batch_size`, `--lr`, `--no_wandb`.

## Evaluate CS-ViT
```bash
python scripts/evaluate.py --checkpoint checkpoints/best_model.pth \
  --data_dir /path/to/imagenet \
  --analyze_sparsity --analyze_reconstruction --benchmark
```

## GPT-2 learned CS pipeline
1) Collect activations
```bash
python scripts/collect_activations.py --model gpt2 \
  --output_dir data/activations_gpt2_50k --num_samples 50000
```

2) Train a compressor-decoder for one layer
```bash
python scripts/train_compressor.py --data_dir data/activations_gpt2_50k \
  --layer 6 --compression_ratio 0.25 --decoder_arch mlp
```

3) Integrate into GPT-2 and evaluate
```bash
python scripts/integrate_and_eval.py \
  --checkpoint checkpoints/compressor/layer6_cr0.25/best_model.pt --layer 6
```

## Multi-layer GPT-2 integration
Use a single checkpoint for all layers:
```bash
python scripts/integrate_and_eval.py --checkpoint /path/to/best_model.pt --all_layers
```

Use per-layer checkpoints with a pattern:
```bash
python scripts/integrate_and_eval.py --all_layers \
  --checkpoint_dir checkpoints/compressor \
  --checkpoint_pattern "layer{layer}_cr{compression_ratio}/best_model.pt" \
  --compression_ratio 0.25
```

Use a JSON/YAML map:
```json
{
  "0": "checkpoints/compressor/layer0_cr0.25/best_model.pt",
  "1": "checkpoints/compressor/layer1_cr0.25/best_model.pt"
}
```
```bash
python scripts/integrate_and_eval.py --all_layers \
  --checkpoint_map configs/gpt2_layer_checkpoints.json
```

## OPT-6.7B CS Pipeline

### 1) 采集激活数据
```bash
python scripts/collect_activations_opt.py --model facebook/opt-6.7b \
  --output_dir data/activations_opt6.7b --num_samples 10000
```

### 2) 训练压缩器（每层独立）
```bash
# 训练单层
python scripts/train_compressor.py --data_dir data/activations_opt6.7b \
  --layer 8 --compression_ratio 0.05 --decoder_arch linear \
  --output_dir checkpoints/compressor_opt6.7b

# 批量训练所有层
bash scripts/train_all_layers.sh
```

### 3) 评估单层/多层压缩效果
```bash
# 单层评估
python scripts/eval_opt.py --layers 8 --max_samples 50

# 多层评估（最佳组合）
python scripts/eval_opt.py --layers 7,8 --max_samples 50

# 评估所有层
python scripts/eval_all_layers.py
```

## Data
- ImageNet expects `data_dir/train` and `data_dir/val`.
- CIFAR downloads automatically (set `data.dataset` to `cifar10` or `cifar100`).
- OPT activations saved to `data/activations_opt6.7b/layer_*_activations.pt`.

## 项目结构

```
CSonFFN/
├── cs_ffn/                    # 核心模块
│   ├── models/                # CS-FFN, 测量矩阵, ViT集成
│   ├── algorithms/            # ISTA/FISTA/OMP/Learned Decoder
│   ├── utils/                 # 指标, 稀疏性分析
│   └── data/                  # 数据集加载
├── scripts/                   # 训练/评估脚本
│   ├── train.py               # CS-ViT训练
│   ├── evaluate.py            # CS-ViT评估
│   ├── collect_activations_opt.py  # OPT激活采集
│   ├── train_compressor.py    # 压缩器训练
│   ├── eval_opt.py            # OPT压缩评估
│   └── eval_all_layers.py     # 全层评估
├── configs/                   # 配置文件
├── checkpoints/               # 模型权重
│   └── compressor_opt6.7b/    # OPT压缩器 (32层)
├── data/                      # 数据目录
│   └── activations_opt6.7b/   # OPT激活数据
└── results/                   # 评估结果
    └── ppl_results.txt        # PPL评估结果
```

## Notes
- Disable W&B with `--no_wandb`.
- OPT-6.7B 需要约 15GB GPU 显存进行评估。
- 推荐压缩层: Layer 7,8（PPL 无损，激活内存节省 95%）。
