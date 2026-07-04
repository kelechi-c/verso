"""generate a tiny qwen3-asr checkpoint for cpu / fast-gpu testing."""

from __future__ import annotations

from pathlib import Path

import click
import torch
from transformers import AutoConfig, AutoModel, AutoProcessor

from qwen_asr.core.transformers_backend import (
    Qwen3ASRConfig,
    Qwen3ASRForConditionalGeneration,
    Qwen3ASRProcessor,
)

AutoConfig.register("qwen3_asr", Qwen3ASRConfig)
AutoModel.register(Qwen3ASRConfig, Qwen3ASRForConditionalGeneration)
AutoProcessor.register(Qwen3ASRConfig, Qwen3ASRProcessor)


def _build_tiny_config(vocab_size: int, hidden_size: int, num_layers: int) -> dict:
    head_dim = hidden_size // max(1, hidden_size // 64)
    num_heads = max(1, hidden_size // head_dim)
    return {
        "model_type": "qwen3_asr",
        "thinker_config": {
            "model_type": "qwen3_asr_thinker",
            "audio_token_id": 151646,
            "audio_start_token_id": 151647,
            "audio_config": {
                "model_type": "qwen3_asr_audio_encoder",
                "num_mel_bins": 128,
                "encoder_layers": num_layers,
                "encoder_attention_heads": max(2, num_heads // 2),
                "encoder_ffn_dim": hidden_size * 4,
                "d_model": hidden_size,
                "output_dim": hidden_size,
                "max_source_positions": 300,
                "n_window": 100,
                "downsample_hidden_size": hidden_size // 4,
            },
            "text_config": {
                "model_type": "qwen3_asr_text",
                "vocab_size": vocab_size,
                "hidden_size": hidden_size,
                "intermediate_size": hidden_size * 4,
                "num_hidden_layers": num_layers,
                "num_attention_heads": num_heads,
                "num_key_value_heads": num_heads,
                "head_dim": head_dim,
                "max_position_embeddings": 2048,
                "rope_theta": 10000.0,
                "rope_scaling": {"mrope_section": [24, 20, 20]},
                "rms_norm_eps": 1e-6,
            },
        },
    }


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

    config_dict = _build_tiny_config(
        vocab_size=processor.tokenizer.vocab_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
    )
    config = Qwen3ASRConfig(**config_dict)
    config.save_pretrained(output_dir)
    click.echo(f"config saved (hidden={hidden_size}, layers={num_layers})")

    dt = torch.float32 if dtype == "float32" else torch.bfloat16
    model = Qwen3ASRForConditionalGeneration._from_config(config)
    model = model.to(dt)

    model.save_pretrained(output_dir, safe_serialization=True)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    click.echo(f"model saved to {output_dir}  ({total/1e6:.1f}M params, {trainable/1e6:.1f}M trainable)")


if __name__ == "__main__":
    main()
