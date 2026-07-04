"""minimal qwen3-asr inference."""

from __future__ import annotations

from pathlib import Path

import click
import torch
import torchaudio
from transformers import AutoProcessor

from qwen_asr.core.transformers_backend import Qwen3ASRForConditionalGeneration


@click.command()
@click.argument("audio", type=click.Path(exists=True, path_type=Path))
@click.option("--model-name", default="Qwen/Qwen3-ASR-0.6B", show_default=True)
@click.option("--device", default="cuda", show_default=True)
@click.option("--max-new-tokens", default=512, show_default=True)
def main(audio: Path, model_name: str, device: str, max_new_tokens: int):
    wav, sr = torchaudio.load(str(audio))
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    wav = wav.squeeze(0)[:30 * 16000]

    model = Qwen3ASRForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, attn_implementation="eager"
    ).to(device).eval()
    model.generation_config.use_cache = False

    processor = AutoProcessor.from_pretrained(model_name)

    messages = [
        {"role": "system", "content": "You are a helpful assistant. extract the lyrics from this audio in english"},
        {"role": "user", "content": [{"type": "audio", "audio": wav}]},
    ]
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    inputs = processor(text=text, audio=wav.numpy(), sampling_rate=16000, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items() if hasattr(v, "to")}
    if "input_features" in inputs:
        inputs["input_features"] = inputs["input_features"].to(torch.bfloat16)

    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, use_cache=False)

    decoded = processor.decode(output.sequences[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    click.echo(decoded)


if __name__ == "__main__":
    main()
