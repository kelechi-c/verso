"""minimal qwen3-asr inference for testing transcription."""

from __future__ import annotations

from pathlib import Path

import click
import librosa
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


@click.command()
@click.argument("audio", type=click.Path(exists=True, path_type=Path))
@click.option("--model-name", default="Qwen/Qwen3-ASR-0.6B", show_default=True, help="model repo or path")
@click.option("--device", default="cuda", show_default=True)
@click.option("--max-new-tokens", default=512, show_default=True)
@click.option("--language", default=None, help="force language (e.g. 'English', 'German')")
@click.option("--context", default="", help="system prompt context")
def main(audio: Path, model_name: str, device: str, max_new_tokens: int, language: str | None, context: str):
    """transcribe an audio file with qwen3-asr."""
    wav, sr = librosa.load(str(audio), sr=16000, mono=True)
    wav = torch.from_numpy(wav).float()

    model = AutoModel.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device).eval()
    processor = AutoProcessor.from_pretrained(model_name)

    messages = [
        {"role": "system", "content": context or "You are a helpful assistant."},
        {"role": "user", "content": [{"type": "audio", "audio": wav.numpy()}]},
    ]
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    if language:
        text = text + f"language {language}<asr_text>"

    inputs = processor(text=text, audio=wav.numpy(), sampling_rate=16000, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens)

    decoded = processor.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    click.echo(decoded)


if __name__ == "__main__":
    main()
