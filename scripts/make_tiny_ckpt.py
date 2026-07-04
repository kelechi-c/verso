"""generate a tiny qwen3-asr checkpoint for cpu / fast-gpu testing."""

from __future__ import annotations

from pathlib import Path

import click
import torch
from transformers import AutoProcessor, Qwen3ASRConfig, Qwen3ASRForConditionalGeneration


def _build_tiny_config(processor, hidden_size: int, num_layers: int) -> Qwen3ASRConfig:
    config = Qwen3ASRConfig()
    head_dim = hidden_size // max(1, hidden_size // 64)
    num_heads = max(1, hidden_size // head_dim)
    num_kv_heads = max(1, num_heads // 2)

    config.audio_config.encoder_layers = num_layers
    config.audio_config.encoder_attention_heads = max(2, num_heads // 2)
    config.audio_config.encoder_ffn_dim = hidden_size * 4
    config.audio_config.d_model = hidden_size
    config.audio_config.output_dim = hidden_size
    config.audio_config.downsample_hidden_size = hidden_size // 4
    config.audio_config.num_mel_bins = 128
    config.audio_config.max_source_positions = 300
    config.audio_config.n_window = 50

    config.text_config.vocab_size = len(processor.tokenizer)
    config.text_config.hidden_size = hidden_size
    config.text_config.intermediate_size = hidden_size * 4
    config.text_config.num_hidden_layers = num_layers
    config.text_config.num_attention_heads = num_heads
    config.text_config.num_key_value_heads = num_kv_heads
    config.text_config.head_dim = head_dim
    config.text_config.max_position_embeddings = 2048
    config.text_config.rope_theta = 10000.0
    config.text_config.rms_norm_eps = 1e-6
    config.text_config.layer_types = ["full_attention"] * num_layers

    return config


@click.command()
@click.option("--output-dir", default="ckpts/tiny-test", type=click.Path(path_type=Path), show_default=True)
@click.option("--source-model", default="Qwen/Qwen3-ASR-0.6B", show_default=True, help="real model to copy processor from")
@click.option("--hidden-size", default=256, type=int, show_default=True)
@click.option("--num-layers", default=2, type=int, show_default=True)
@click.option("--dtype", default="float32", type=click.Choice(["float32", "bfloat16"]), show_default=True)
def main(output_dir: Path, source_model: str, hidden_size: int, num_layers: int, dtype: str):
    """create a tiny qwen3-asr checkpoint for fast smoke-testing."""
    output_dir.mkdir(parents=True, exist_ok=True)

    click.echo(f"downloading processor configs from {source_model} ...")
    processor = AutoProcessor.from_pretrained(source_model)
    processor.save_pretrained(output_dir)
    click.echo("done")

    config = _build_tiny_config(processor, hidden_size=hidden_size, num_layers=num_layers)
    config.save_pretrained(output_dir)
    click.echo(f"config saved (hidden={hidden_size}, layers={num_layers})")

    dt = torch.float32 if dtype == "float32" else torch.bfloat16
    model = Qwen3ASRForConditionalGeneration(config)
    model = model.to(dt)

    model.save_pretrained(output_dir, safe_serialization=True)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    click.echo(f"model saved to {output_dir}  ({total/1e6:.1f}M params, {trainable/1e6:.1f}M trainable)")


if __name__ == "__main__":
    main()
