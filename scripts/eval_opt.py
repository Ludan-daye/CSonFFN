"""
OPT-6.7B Compressed Sensing FFN Evaluation
Evaluates compression effects on perplexity, speed, and generation quality
"""
import os
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm
import argparse
from typing import Optional, Tuple

# Import compressor classes from train_compressor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_compressor import LearnedCompressor, LearnedDecoder, CompressorDecoder


class CSMLP_OPT(nn.Module):
    """CS-enhanced MLP for OPT model"""
    def __init__(self, original_mlp, compressor_decoder):
        super().__init__()
        self.fc1 = original_mlp.fc1
        self.fc2 = original_mlp.fc2
        self.activation_fn = original_mlp.activation_fn
        self.compressor_decoder = compressor_decoder

    def forward(self, hidden_states):
        # OPT MLP: h = relu(fc1(x)), output = fc2(h)
        h = self.fc1(hidden_states)
        h = self.activation_fn(h)  # ReLU

        # Compress and reconstruct
        h_rec, _ = self.compressor_decoder(h)

        output = self.fc2(h_rec)
        return output


def load_compressor_decoder(checkpoint_path, device):
    """Load trained CompressorDecoder from checkpoint"""
    ckpt = torch.load(checkpoint_path, map_location=device)

    # Get config from checkpoint
    d_ff = ckpt['d_ff']
    compression_ratio = ckpt['compression_ratio']
    decoder_architecture = ckpt.get('decoder_architecture', 'linear')
    decoder_hidden_dims = ckpt.get('decoder_hidden_dims', None)
    dropout = ckpt.get('dropout', 0.0)

    # Create model
    model = CompressorDecoder(
        d_ff=d_ff,
        compression_ratio=compression_ratio,
        decoder_architecture=decoder_architecture,
        decoder_hidden_dims=decoder_hidden_dims,
        dropout=dropout
    )

    # Load weights
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device)
    model.eval()

    return model


def make_cs_forward(original_layer, compressor_decoder):
    """
    创建一个新的forward函数，将CS压缩应用于FFN激活值
    
    这个函数会替换OPT模型中某一层的forward方法，在FFN的中间激活上
    插入压缩-解码操作，实现激活值的压缩存储
    
    Args:
        original_layer: 原始的OPT decoder layer
        compressor_decoder: 训练好的CompressorDecoder模块，包含压缩器和解码器
    
    Returns:
        cs_forward: 新的forward函数，带有CS压缩功能
    """
    def cs_forward(
        self,
        hidden_states: torch.Tensor,  # 输入隐藏状态 (batch, seq_len, hidden_dim)
        attention_mask=None,
        layer_head_mask=None,
        past_key_value=None,
        output_attentions=False,
        use_cache=False,
    ):
        # ==================== 自注意力部分 (与原始OPT相同) ====================
        
        # 保存残差连接的输入
        residual = hidden_states

        # Pre-LayerNorm: 在注意力之前做LayerNorm (OPT的标准做法)
        if self.do_layer_norm_before:
            hidden_states = self.self_attn_layer_norm(hidden_states)

        # 自注意力计算
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            past_key_value=past_key_value,
            attention_mask=attention_mask,
            layer_head_mask=layer_head_mask,
            output_attentions=output_attentions,
        )
        # Dropout + 残差连接
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)
        hidden_states = residual + hidden_states

        # Post-LayerNorm (如果不是Pre-LN模式)
        if not self.do_layer_norm_before:
            hidden_states = self.self_attn_layer_norm(hidden_states)

        # ==================== FFN部分 (带CS压缩) ====================
        
        # 保存原始形状，后面需要恢复
        hidden_states_shape = hidden_states.shape  # (batch, seq_len, hidden_dim)
        # 展平为2D: (batch * seq_len, hidden_dim)
        hidden_states = hidden_states.reshape(-1, hidden_states.size(-1))
        # 保存残差
        residual = hidden_states

        # Pre-LayerNorm
        if self.do_layer_norm_before:
            hidden_states = self.final_layer_norm(hidden_states)

        # ========== FFN前向传播 (核心修改部分) ==========
        # 原始流程: fc1 -> activation -> fc2
        # 修改后:   fc1 -> activation -> [CS压缩 -> CS解码] -> fc2
        
        # 第一层全连接: hidden_dim(4096) -> d_ff(16384)
        hidden_states = self.fc1(hidden_states)
        
        # 激活函数 (OPT使用ReLU)
        hidden_states = self.activation_fn(hidden_states)
        
        # ===== CS压缩和重建 (关键步骤) =====
        # 此时 hidden_states 的维度是 (batch*seq, 16384)
        # compressor_decoder 会:
        #   1. 压缩: 16384 -> 8192 (CR=0.5时)
        #   2. 解码: 8192 -> 16384
        # 目的: 验证压缩-解码过程对模型输出的影响
        with torch.no_grad():  # 不需要梯度，CS模块已经训练好
            h_rec, _ = compressor_decoder(hidden_states.float())
        # 转回原始数据类型 (FP16)
        hidden_states = h_rec.to(hidden_states.dtype)
        
        # 第二层全连接: d_ff(16384) -> hidden_dim(4096)
        hidden_states = self.fc2(hidden_states)
        # Dropout
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)

        # 残差连接 + 恢复原始形状
        hidden_states = (residual + hidden_states).view(hidden_states_shape)

        # Post-LayerNorm
        if not self.do_layer_norm_before:
            hidden_states = self.final_layer_norm(hidden_states)

        # ==================== 返回输出 ====================
        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        return outputs

    return cs_forward


def replace_mlp_with_cs(model, layer_indices, checkpoint_dir, device, compression_ratio=0.05):
    """
    将指定层的MLP替换为带CS压缩的版本
    
    这个函数会:
    1. 加载每层对应的CompressorDecoder checkpoint
    2. 用make_cs_forward创建新的forward函数
    3. 动态替换OPT模型中指定层的forward方法
    
    Args:
        model: OPT模型 (AutoModelForCausalLM)
        layer_indices: 要替换的层索引列表，如 [8, 9, 10, 11]
        checkpoint_dir: CompressorDecoder checkpoint的目录
        device: 设备 ('cuda' 或 'cpu')
        compression_ratio: 压缩比，用于定位checkpoint文件
    
    Returns:
        replaced_layers: 成功替换的层索引列表
    
    Example:
        >>> replaced = replace_mlp_with_cs(model, [8, 9, 10], 
        ...     'checkpoints/compressor_opt6.7b_cr0.5', 'cuda')
        >>> print(f"成功替换 {len(replaced)} 层")
    """
    replaced_layers = []

    for layer_idx in layer_indices:
        # 构建checkpoint路径: checkpoints/xxx/layer{idx}_cr{ratio}/best_model.pt
        ckpt_path = os.path.join(checkpoint_dir, f'layer{layer_idx}_cr{compression_ratio}', 'best_model.pt')
        
        if not os.path.exists(ckpt_path):
            # 如果指定压缩比的checkpoint不存在，尝试自动检测
            # 这样可以兼容不同压缩比的checkpoint
            import glob
            pattern = os.path.join(checkpoint_dir, f'layer{layer_idx}_cr*', 'best_model.pt')
            matches = glob.glob(pattern)
            if matches:
                ckpt_path = matches[0]  # 使用找到的第一个匹配
            else:
                print(f"Warning: Checkpoint not found for layer {layer_idx}")
                continue

        # 加载训练好的CompressorDecoder模块
        # 包含: compressor (压缩矩阵) + decoder (解码器)
        compressor_decoder = load_compressor_decoder(ckpt_path, device)
        
        # 计算实际压缩比 (从模型参数中获取)
        cr = compressor_decoder.compressor.compressed_dim / compressor_decoder.compressor.input_dim

        # 获取OPT模型中对应的decoder layer
        # OPT结构: model.model.decoder.layers[i]
        layer = model.model.decoder.layers[layer_idx]

        # 动态替换forward方法
        # 使用types.MethodType将函数绑定到layer实例
        import types
        layer.forward = types.MethodType(
            make_cs_forward(layer, compressor_decoder),  # 创建带CS压缩的forward
            layer  # 绑定到这个layer实例
        )

        replaced_layers.append(layer_idx)
        print(f"Replaced layer {layer_idx} MLP with CS module ({cr*100:.1f}% compression)")

    return replaced_layers


def evaluate_perplexity(model, tokenizer, dataset, max_samples=100, max_length=512, device='cuda'):
    """Evaluate perplexity on dataset"""
    model.eval()
    total_loss = 0
    total_tokens = 0

    with torch.no_grad():
        for i, sample in enumerate(tqdm(dataset, total=max_samples, desc="Evaluating PPL")):
            if i >= max_samples:
                break

            text = sample['text']
            if len(text.strip()) < 10:
                continue

            inputs = tokenizer(
                text,
                return_tensors='pt',
                truncation=True,
                max_length=max_length
            ).to(device)

            if inputs['input_ids'].shape[1] < 2:
                continue

            outputs = model(**inputs, labels=inputs['input_ids'])
            loss = outputs.loss

            num_tokens = inputs['input_ids'].shape[1]
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

    avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
    perplexity = np.exp(avg_loss)

    return perplexity


def measure_inference_speed(model, tokenizer, num_runs=20, prompt_length=128, device='cuda'):
    """Measure inference speed"""
    model.eval()

    # Warmup
    dummy_input = torch.randint(0, 1000, (1, prompt_length)).to(device)
    with torch.no_grad():
        for _ in range(5):
            _ = model(dummy_input)

    torch.cuda.synchronize()

    # Measure
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            start = time.perf_counter()
            _ = model(dummy_input)
            torch.cuda.synchronize()
            end = time.perf_counter()
            times.append(end - start)

    return {
        'mean_time': np.mean(times),
        'std_time': np.std(times),
        'throughput': prompt_length / np.mean(times)
    }


def test_generation(model, tokenizer, prompts, max_new_tokens=50, device='cuda'):
    """Test text generation quality"""
    model.eval()
    results = []

    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors='pt').to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
        results.append({
            'prompt': prompt,
            'generated': generated
        })

    return results


def count_parameters(model):
    """Count model parameters"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--layers', type=str, default='0,8,16,24,31',
                       help='Comma-separated layer indices to compress')
    parser.add_argument('--max_samples', type=int, default=100)
    parser.add_argument('--checkpoint_dir', type=str,
                       default='checkpoints/compressor_opt6.7b')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Load model and tokenizer
    print("Loading OPT-6.7B...")
    model_name = "facebook/opt-6.7b"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # First evaluate baseline
    print("\n" + "="*60)
    print("BASELINE EVALUATION (No compression)")
    print("="*60)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map='auto'
    )

    baseline_params, _ = count_parameters(model)
    print(f"Baseline parameters: {baseline_params:,}")

    # Load evaluation dataset
    print("Loading WikiText-2...")
    dataset = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')

    # Baseline metrics
    print("\nMeasuring baseline perplexity...")
    baseline_ppl = evaluate_perplexity(model, tokenizer, dataset,
                                        max_samples=args.max_samples, device=device)
    print(f"Baseline PPL: {baseline_ppl:.2f}")

    print("\nMeasuring baseline speed...")
    baseline_speed = measure_inference_speed(model, tokenizer, device=device)
    print(f"Baseline throughput: {baseline_speed['throughput']:.2f} tokens/sec")

    # Test prompts
    test_prompts = [
        "The meaning of life is",
        "In the year 2050, artificial intelligence",
        "The most important scientific discovery was",
    ]

    print("\nBaseline generation:")
    baseline_gen = test_generation(model, tokenizer, test_prompts, device=device)
    for g in baseline_gen:
        print(f"  Prompt: {g['prompt']}")
        print(f"  Output: {g['generated'][:200]}...")
        print()

    # Now apply compression
    print("\n" + "="*60)
    print("COMPRESSED EVALUATION")
    print("="*60)

    layer_indices = [int(x) for x in args.layers.split(',')]
    print(f"Compressing layers: {layer_indices}")

    # Get checkpoint directory with absolute path
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    checkpoint_dir = os.path.join(project_root, args.checkpoint_dir)

    replaced = replace_mlp_with_cs(model, layer_indices, checkpoint_dir, device)
    print(f"Successfully replaced {len(replaced)} layers")

    # Compressed metrics
    print("\nMeasuring compressed perplexity...")
    compressed_ppl = evaluate_perplexity(model, tokenizer, dataset,
                                          max_samples=args.max_samples, device=device)
    print(f"Compressed PPL: {compressed_ppl:.2f}")

    print("\nMeasuring compressed speed...")
    compressed_speed = measure_inference_speed(model, tokenizer, device=device)
    print(f"Compressed throughput: {compressed_speed['throughput']:.2f} tokens/sec")

    print("\nCompressed generation:")
    compressed_gen = test_generation(model, tokenizer, test_prompts, device=device)
    for g in compressed_gen:
        print(f"  Prompt: {g['prompt']}")
        print(f"  Output: {g['generated'][:200]}...")
        print()

    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)

    ppl_change = (compressed_ppl - baseline_ppl) / baseline_ppl * 100
    speed_ratio = compressed_speed['throughput'] / baseline_speed['throughput']

    print(f"Layers compressed: {replaced}")
    # 动态获取压缩比信息
    ckpt_sample = os.path.join(checkpoint_dir, f'layer{replaced[0]}_cr*', 'best_model.pt')
    import glob
    matches = glob.glob(ckpt_sample)
    if matches:
        ckpt_info = torch.load(matches[0], map_location='cpu')
        cr = ckpt_info.get('compression_ratio', 0.05)
        d_ff = ckpt_info.get('d_ff', 16384)
        compressed_dim = ckpt_info.get('compressed_dim', int(d_ff * cr))
        print(f"Compression ratio: {cr*100:.0f}% ({d_ff} -> {compressed_dim} dims)")
    else:
        print(f"Compression ratio: unknown")
    print(f"")
    print(f"Perplexity:")
    print(f"  Baseline:   {baseline_ppl:.2f}")
    print(f"  Compressed: {compressed_ppl:.2f}")
    print(f"  Change:     {ppl_change:+.2f}%")
    print(f"")
    print(f"Speed:")
    print(f"  Baseline:   {baseline_speed['throughput']:.2f} tokens/sec")
    print(f"  Compressed: {compressed_speed['throughput']:.2f} tokens/sec")
    print(f"  Ratio:      {speed_ratio:.2f}x")


if __name__ == '__main__':
    main()
