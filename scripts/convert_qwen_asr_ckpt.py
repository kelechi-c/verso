"""convert old qwen_asr checkpoint (thinker.* keys) to transformers 5.x format.

Reads the source model's config from thinker_config, creates a matching
Qwen3ASRConfig, remaps state dict keys, and saves the converted checkpoint.
"""

from __future__ import annotations

import json
from pathlib import Path

import click
import torch
from safetensors.torch import load_file, save_file
from transformers import (
    AutoProcessor,
    Qwen3ASRConfig,
    Qwen3ASRForConditionalGeneration,
)


def _remap_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    renamed = {}
    for key, val in state_dict.items():
        k = key.removeprefix("thinker.")
        if k.startswith("model."):
            k = "model.language_model." + k[6:]
        elif k.startswith("audio_tower.proj1."):
            k = "model.multi_modal_projector.linear_1." + k[20:]
        elif k.startswith("audio_tower.proj2."):
            k = "model.multi_modal_projector.linear_2." + k[20:]
        elif k.startswith("audio_tower."):
            k = "model.audio_tower." + k[12:]
        elif k.startswith("multi_modal_projector."):
            k = "model." + k
        renamed[k] = val
    return renamed


def _build_config(thinker_cfg: dict) -> Qwen3ASRConfig:
    cfg = Qwen3ASRConfig()

    tc = thinker_cfg.get("text_config", {})
    ac = thinker_cfg.get("audio_config", {})

    cfg.text_config.hidden_size = tc.get("hidden_size", 1024)
    cfg.text_config.num_hidden_layers = tc.get("num_hidden_layers", 28)
    cfg.text_config.num_attention_heads = tc.get("num_attention_heads", 16)
    cfg.text_config.num_key_value_heads = tc.get("num_key_value_heads", 8)
    cfg.text_config.head_dim = tc.get("head_dim", 128)
    cfg.text_config.intermediate_size = tc.get("intermediate_size", 3072)
    cfg.text_config.max_position_embeddings = tc.get("max_position_embeddings", 65536)
    cfg.text_config.rms_norm_eps = tc.get("rms_norm_eps", 1e-6)
    cfg.text_config.vocab_size = tc.get("vocab_size", 151936)
    cfg.text_config.hidden_act = tc.get("hidden_act", "silu")
    cfg.text_config.attention_bias = tc.get("attention_bias", False)
    cfg.text_config.layer_types = ["full_attention"] * cfg.text_config.num_hidden_layers
    rope_theta = tc.get("rope_theta", 1000000.0)
    rope_scaling = tc.get("rope_scaling") or {}
    rope_scaling["rope_theta"] = rope_theta
    if "rope_type" not in rope_scaling:
        rope_scaling["rope_type"] = "default"
    cfg.text_config.rope_scaling = rope_scaling

    cfg.audio_config.d_model = ac.get("d_model", 896)
    cfg.audio_config.encoder_layers = ac.get("encoder_layers", 18)
    cfg.audio_config.encoder_attention_heads = ac.get("encoder_attention_heads", 14)
    cfg.audio_config.encoder_ffn_dim = ac.get("encoder_ffn_dim", 3584)
    cfg.audio_config.output_dim = ac.get("output_dim", 1024)
    cfg.audio_config.downsample_hidden_size = ac.get("downsample_hidden_size", 480)
    cfg.audio_config.max_source_positions = ac.get("max_source_positions", 1500)
    cfg.audio_config.num_mel_bins = ac.get("num_mel_bins", 128)
    cfg.audio_config.n_window = ac.get("n_window", 50)

    cfg.audio_token_id = thinker_cfg.get("audio_token_id", 151676)

    return cfg


@click.command()
@click.option("--source", default="Qwen/Qwen3-ASR-0.6B", show_default=True)
@click.option("--output-dir", required=True, type=click.Path(path_type=Path))
@click.option("--dtype", default="float32", type=click.Choice(["float32", "bfloat16"]), show_default=True)
def main(source: str, output_dir: Path, dtype: str):
    output_dir.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import hf_hub_download

    # read source config
    cfg_path = hf_hub_download(repo_id=source, filename="config.json")
    with open(cfg_path) as f:
        raw_cfg = json.load(f)
    thinker_cfg = raw_cfg.get("thinker_config", raw_cfg)

    config = _build_config(thinker_cfg)
    config.save_pretrained(output_dir)
    click.echo(f"config saved ({config.text_config.hidden_size=}, {config.text_config.num_hidden_layers=} layers)")

    # read and convert state dict
    ckpt_path = hf_hub_download(repo_id=source, filename="model.safetensors")
    state_dict = load_file(ckpt_path)
    click.echo(f"loaded {len(state_dict)} tensors")

    state_dict = _remap_keys(state_dict)
    click.echo(f"remapped keys")

    dt = torch.float32 if dtype == "float32" else torch.bfloat16
    model = Qwen3ASRForConditionalGeneration(config)
    model.load_state_dict(state_dict, strict=False)
    model = model.to(dt)

    model.save_pretrained(output_dir, safe_serialization=True)

    processor = AutoProcessor.from_pretrained(source)
    processor.save_pretrained(output_dir)

    total = sum(p.numel() for p in model.parameters())
    click.echo(f"saved converted checkpoint to {output_dir}  ({total/1e6:.1f}M params)")


if __name__ == "__main__":
    main()
