"""
Test per-layer CS compression for OPT-6.7B
Evaluates each layer independently to find which layers are most compressible
"""
import os
import sys
import torch
import torch.nn as nn
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm
import copy

# Import compressor classes
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_compressor import CompressorDecoder


def load_compressor_decoder(checkpoint_path, device):
    """Load trained CompressorDecoder from checkpoint"""
    ckpt = torch.load(checkpoint_path, map_location=device)

    d_ff = ckpt['d_ff']
    compression_ratio = ckpt['compression_ratio']
    decoder_architecture = ckpt.get('decoder_architecture', 'linear')
    decoder_hidden_dims = ckpt.get('decoder_hidden_dims', None)
    dropout = ckpt.get('dropout', 0.0)

    model = CompressorDecoder(
        d_ff=d_ff,
        compression_ratio=compression_ratio,
        decoder_architecture=decoder_architecture,
        decoder_hidden_dims=decoder_hidden_dims,
        dropout=dropout
    )

    model.load_state_dict(ckpt['model_state_dict'])
    model.to(device)
    model.eval()

    return model, ckpt.get('val_mse', 0), ckpt.get('compression_ratio', 0.05)


def make_cs_forward(original_layer, compressor_decoder):
    """Create a new forward function with CS compression"""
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

        # CS compression
        with torch.no_grad():
            h_rec, _ = compressor_decoder(hidden_states.float())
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

            inputs = tokenizer(
                text,
                return_tensors='pt',
                truncation=True,
                max_length=512
            ).to(device)

            if inputs['input_ids'].shape[1] < 2:
                continue

            outputs = model(**inputs, labels=inputs['input_ids'])
            loss = outputs.loss

            num_tokens = inputs['input_ids'].shape[1]
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

    avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
    return np.exp(avg_loss)


def main():
    device = 'cuda'
    checkpoint_dir = 'checkpoints/compressor_opt6.7b'
    layers_to_test = [0, 8, 16, 24, 31]

    print("Loading OPT-6.7B...")
    model_name = "facebook/opt-6.7b"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Load dataset
    print("Loading WikiText-2...")
    dataset = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')

    results = []

    # Test baseline
    print("\nEvaluating baseline...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map='auto'
    )
    baseline_ppl = evaluate_perplexity(model, tokenizer, dataset, device=device)
    print(f"Baseline PPL: {baseline_ppl:.2f}")

    # Store original forwards
    original_forwards = {}
    for layer_idx in layers_to_test:
        original_forwards[layer_idx] = model.model.decoder.layers[layer_idx].forward

    # Test each layer individually
    print("\nTesting per-layer compression...")
    for layer_idx in layers_to_test:
        # Restore all layers to original
        for idx in layers_to_test:
            model.model.decoder.layers[idx].forward = original_forwards[idx]

        # Apply CS to this layer only
        ckpt_path = os.path.join(checkpoint_dir, f'layer{layer_idx}_cr0.05', 'best_model.pt')
        if not os.path.exists(ckpt_path):
            print(f"Checkpoint not found for layer {layer_idx}")
            continue

        compressor_decoder, val_mse, cr = load_compressor_decoder(ckpt_path, device)

        layer = model.model.decoder.layers[layer_idx]
        import types
        layer.forward = types.MethodType(
            make_cs_forward(layer, compressor_decoder),
            layer
        )

        # Evaluate
        ppl = evaluate_perplexity(model, tokenizer, dataset, device=device)
        ppl_change = (ppl - baseline_ppl) / baseline_ppl * 100

        results.append({
            'layer': layer_idx,
            'ppl': ppl,
            'ppl_change': ppl_change,
            'val_mse': val_mse,
            'compression_ratio': cr
        })

        print(f"Layer {layer_idx}: PPL={ppl:.2f} ({ppl_change:+.2f}%), Val MSE={val_mse:.6f}")

    # Summary
    print("\n" + "="*60)
    print("SUMMARY - Per-Layer Compression Results")
    print("="*60)
    print(f"Baseline PPL: {baseline_ppl:.2f}")
    print(f"Compression: 5% (16384 -> 819 dims)")
    print()
    print(f"{'Layer':<8} {'PPL':<10} {'Change':<12} {'Train MSE':<12} {'Rank'}")
    print("-"*50)

    # Sort by PPL change
    results.sort(key=lambda x: x['ppl_change'])
    for i, r in enumerate(results):
        print(f"{r['layer']:<8} {r['ppl']:.2f}{'':<5} {r['ppl_change']:+.2f}%{'':<5} {r['val_mse']:.6f}{'':<5} #{i+1}")

    print()
    print("Best layer for compression:", results[0]['layer'])
    print("Worst layer for compression:", results[-1]['layer'])


if __name__ == '__main__':
    main()
