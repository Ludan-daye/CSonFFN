"""
OPT-6.7B Comprehensive Evaluation
Evaluates multiple aspects: reconstruction, speed, generation quality, etc.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_compressor import CompressorDecoder


def load_compressor_decoder(checkpoint_path, device):
    """Load trained CompressorDecoder"""
    ckpt = torch.load(checkpoint_path, map_location=device)

    model = CompressorDecoder(
        d_ff=ckpt['d_ff'],
        compression_ratio=ckpt['compression_ratio'],
        decoder_architecture=ckpt.get('decoder_architecture', 'linear'),
        decoder_hidden_dims=ckpt.get('decoder_hidden_dims', None),
        dropout=ckpt.get('dropout', 0.0)
    )
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device)
    model.eval()
    return model


class ActivationCollector:
    """Collect FFN activations for analysis"""
    def __init__(self):
        self.activations = []
        self.reconstructed = []

    def clear(self):
        self.activations = []
        self.reconstructed = []


def make_cs_forward_with_collection(layer, compressor_decoder, collector):
    """Forward with activation collection"""
    def cs_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        layer_head_mask=None,
        past_key_value=None,
        output_attentions=False,
        use_cache=False,
    ):
        residual = hidden_states

        if self.do_layer_norm_before:
            hidden_states = self.self_attn_layer_norm(hidden_states)

        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            past_key_value=past_key_value,
            attention_mask=attention_mask,
            layer_head_mask=layer_head_mask,
            output_attentions=output_attentions,
        )
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)
        hidden_states = residual + hidden_states

        if not self.do_layer_norm_before:
            hidden_states = self.self_attn_layer_norm(hidden_states)

        hidden_states_shape = hidden_states.shape
        hidden_states = hidden_states.reshape(-1, hidden_states.size(-1))
        residual = hidden_states

        if self.do_layer_norm_before:
            hidden_states = self.final_layer_norm(hidden_states)

        hidden_states = self.fc1(hidden_states)
        hidden_states = self.activation_fn(hidden_states)

        # Collect original activation
        if len(collector.activations) < 100:  # Limit collection
            collector.activations.append(hidden_states.detach().float().cpu())

        # CS compression
        with torch.no_grad():
            h_rec, _ = compressor_decoder(hidden_states.float())

        # Collect reconstructed
        if len(collector.reconstructed) < 100:
            collector.reconstructed.append(h_rec.detach().float().cpu())

        hidden_states = h_rec.to(hidden_states.dtype)

        hidden_states = self.fc2(hidden_states)
        hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)

        hidden_states = (residual + hidden_states).view(hidden_states_shape)

        if not self.do_layer_norm_before:
            hidden_states = self.final_layer_norm(hidden_states)

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights,)
        if use_cache:
            outputs += (present_key_value,)

        return outputs

    return cs_forward


def evaluate_reconstruction(collector):
    """Evaluate reconstruction quality"""
    if not collector.activations:
        return {}

    all_orig = torch.cat(collector.activations, dim=0)
    all_rec = torch.cat(collector.reconstructed, dim=0)

    # MSE
    mse = F.mse_loss(all_rec, all_orig).item()
    rmse = np.sqrt(mse)

    # Cosine similarity
    cos_sim = F.cosine_similarity(all_orig, all_rec, dim=-1).mean().item()

    # Relative error
    rel_error = (torch.norm(all_rec - all_orig) / torch.norm(all_orig)).item()

    # Sparsity preservation
    orig_sparsity = (all_orig.abs() < 1e-6).float().mean().item()
    rec_sparsity = (all_rec.abs() < 1e-6).float().mean().item()

    return {
        'mse': mse,
        'rmse': rmse,
        'cosine_sim': cos_sim,
        'relative_error': rel_error,
        'orig_sparsity': orig_sparsity,
        'rec_sparsity': rec_sparsity
    }


def measure_speed(model, tokenizer, num_runs=30, seq_length=128, device='cuda'):
    """Measure inference speed"""
    model.eval()
    dummy_input = torch.randint(0, 1000, (1, seq_length)).to(device)

    # Warmup
    with torch.no_grad():
        for _ in range(5):
            _ = model(dummy_input)
    torch.cuda.synchronize()

    # Measure forward pass
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            torch.cuda.synchronize()
            start = time.perf_counter()
            _ = model(dummy_input)
            torch.cuda.synchronize()
            end = time.perf_counter()
            times.append(end - start)

    return {
        'mean_latency_ms': np.mean(times) * 1000,
        'std_latency_ms': np.std(times) * 1000,
        'throughput_tokens_sec': seq_length / np.mean(times)
    }


def evaluate_generation(model, tokenizer, device='cuda'):
    """Evaluate generation quality"""
    prompts = [
        "The capital of France is",
        "Machine learning is a field of",
        "The theory of relativity states that",
        "In 1969, humans first",
        "The largest planet in our solar system is",
    ]

    results = []
    model.eval()

    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors='pt').to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=30,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
        results.append({
            'prompt': prompt,
            'completion': generated[len(prompt):].strip()[:100]
        })

    return results


def evaluate_perplexity(model, tokenizer, dataset, max_samples=50, device='cuda'):
    """Evaluate perplexity"""
    model.eval()
    total_loss = 0
    total_tokens = 0

    with torch.no_grad():
        for i, sample in enumerate(dataset):
            if i >= max_samples:
                break
            text = sample['text']
            if len(text.strip()) < 10:
                continue

            inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=512).to(device)
            if inputs['input_ids'].shape[1] < 2:
                continue

            outputs = model(**inputs, labels=inputs['input_ids'])
            num_tokens = inputs['input_ids'].shape[1]
            total_loss += outputs.loss.item() * num_tokens
            total_tokens += num_tokens

    return np.exp(total_loss / total_tokens) if total_tokens > 0 else float('inf')


def main():
    device = 'cuda'
    checkpoint_dir = 'checkpoints/compressor_opt6.7b'
    test_layer = 8  # Best performing layer

    print("="*70)
    print("OPT-6.7B Comprehensive Evaluation")
    print("="*70)

    # Load model
    print("\nLoading OPT-6.7B...")
    model_name = "facebook/opt-6.7b"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map='auto'
    )

    # Load dataset
    dataset = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')

    # Store original forward
    original_forward = model.model.decoder.layers[test_layer].forward

    #==========================================================================
    # BASELINE EVALUATION
    #==========================================================================
    print("\n" + "="*70)
    print("1. BASELINE (No Compression)")
    print("="*70)

    print("\n[Perplexity]")
    baseline_ppl = evaluate_perplexity(model, tokenizer, dataset, device=device)
    print(f"  PPL: {baseline_ppl:.2f}")

    print("\n[Inference Speed]")
    baseline_speed = measure_speed(model, tokenizer, device=device)
    print(f"  Latency: {baseline_speed['mean_latency_ms']:.2f} ± {baseline_speed['std_latency_ms']:.2f} ms")
    print(f"  Throughput: {baseline_speed['throughput_tokens_sec']:.0f} tokens/sec")

    print("\n[Generation Quality]")
    baseline_gen = evaluate_generation(model, tokenizer, device=device)
    for g in baseline_gen:
        print(f"  \"{g['prompt']}\" → {g['completion'][:60]}...")

    #==========================================================================
    # COMPRESSED EVALUATION (Single Layer)
    #==========================================================================
    print("\n" + "="*70)
    print(f"2. COMPRESSED (Layer {test_layer}, 5% compression)")
    print("="*70)

    # Load compressor and setup collection
    ckpt_path = os.path.join(checkpoint_dir, f'layer{test_layer}_cr0.05', 'best_model.pt')
    compressor_decoder = load_compressor_decoder(ckpt_path, device)
    collector = ActivationCollector()

    # Replace forward
    import types
    layer = model.model.decoder.layers[test_layer]
    layer.forward = types.MethodType(
        make_cs_forward_with_collection(layer, compressor_decoder, collector),
        layer
    )

    print("\n[Perplexity]")
    compressed_ppl = evaluate_perplexity(model, tokenizer, dataset, device=device)
    ppl_change = (compressed_ppl - baseline_ppl) / baseline_ppl * 100
    print(f"  PPL: {compressed_ppl:.2f} ({ppl_change:+.2f}%)")

    print("\n[Reconstruction Quality]")
    recon_metrics = evaluate_reconstruction(collector)
    print(f"  MSE: {recon_metrics['mse']:.6f}")
    print(f"  RMSE: {recon_metrics['rmse']:.6f}")
    print(f"  Cosine Similarity: {recon_metrics['cosine_sim']:.4f}")
    print(f"  Relative Error: {recon_metrics['relative_error']*100:.2f}%")
    print(f"  Original Sparsity: {recon_metrics['orig_sparsity']*100:.1f}%")
    print(f"  Reconstructed Sparsity: {recon_metrics['rec_sparsity']*100:.1f}%")

    print("\n[Inference Speed]")
    compressed_speed = measure_speed(model, tokenizer, device=device)
    speed_ratio = compressed_speed['throughput_tokens_sec'] / baseline_speed['throughput_tokens_sec']
    print(f"  Latency: {compressed_speed['mean_latency_ms']:.2f} ± {compressed_speed['std_latency_ms']:.2f} ms")
    print(f"  Throughput: {compressed_speed['throughput_tokens_sec']:.0f} tokens/sec ({speed_ratio:.2f}x)")

    print("\n[Generation Quality]")
    compressed_gen = evaluate_generation(model, tokenizer, device=device)
    for g in compressed_gen:
        print(f"  \"{g['prompt']}\" → {g['completion'][:60]}...")

    #==========================================================================
    # SUMMARY
    #==========================================================================
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)

    print(f"""
Configuration:
  Model: OPT-6.7B (6.7B parameters)
  Compressed Layer: {test_layer}
  Compression Ratio: 5% (16384 → 819 dims)
  Decoder: Linear

Results:
  ┌─────────────────────┬───────────────┬───────────────┬──────────┐
  │ Metric              │ Baseline      │ Compressed    │ Change   │
  ├─────────────────────┼───────────────┼───────────────┼──────────┤
  │ Perplexity          │ {baseline_ppl:>10.2f}    │ {compressed_ppl:>10.2f}    │ {ppl_change:>+6.2f}%  │
  │ Throughput (tok/s)  │ {baseline_speed['throughput_tokens_sec']:>10.0f}    │ {compressed_speed['throughput_tokens_sec']:>10.0f}    │ {speed_ratio:>6.2f}x  │
  │ Latency (ms)        │ {baseline_speed['mean_latency_ms']:>10.2f}    │ {compressed_speed['mean_latency_ms']:>10.2f}    │          │
  └─────────────────────┴───────────────┴───────────────┴──────────┘

Reconstruction Quality:
  • Cosine Similarity: {recon_metrics['cosine_sim']:.4f} (1.0 = perfect)
  • Relative Error: {recon_metrics['relative_error']*100:.2f}%
  • Sparsity: {recon_metrics['orig_sparsity']*100:.1f}% → {recon_metrics['rec_sparsity']*100:.1f}%
""")


if __name__ == '__main__':
    main()
