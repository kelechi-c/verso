from __future__ import annotations

from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel, AutoProcessor

from qwen_asr.core.transformers_backend import (
    Qwen3ASRConfig,
    Qwen3ASRForConditionalGeneration,
    Qwen3ASRProcessor,
)

AutoConfig.register("qwen3_asr", Qwen3ASRConfig, exist_ok=True)
AutoModel.register(Qwen3ASRConfig, Qwen3ASRForConditionalGeneration, exist_ok=True)
AutoProcessor.register(Qwen3ASRConfig, Qwen3ASRProcessor, exist_ok=True)

SystemPrompt = Literal["default", "lyrics"]


def load_model(
    model_name: str = "Qwen/Qwen3-ASR-1.7B",
    device: str = "cuda",
    freeze_audio_encoder: bool = True,
    dtype: torch.dtype = torch.bfloat16,
):
    model = AutoModel.from_pretrained(model_name, torch_dtype=dtype)
    processor = AutoProcessor.from_pretrained(model_name)

    if freeze_audio_encoder:
        for p in model.thinker.audio_tower.parameters():
            p.requires_grad = False

    return model.to(device), processor


@torch.no_grad()
def encode_audio(
    model,
    processor,
    wav: torch.Tensor | list[torch.Tensor],
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.LongTensor]:
    """run audio through feature extractor + audio encoder.

    returns (audio_features, audio_feature_lengths) where:
      - audio_features: [total_N, output_dim]  (flattened batch)
      - audio_feature_lengths: [batch]  (N per sample)
    """
    inputs = processor(audio=wav, sampling_rate=16000, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    features = model.thinker.get_audio_features(
        inputs["input_features"].to(model.dtype),
        feature_attention_mask=inputs["feature_attention_mask"],
    )
    lengths = inputs["feature_attention_mask"].sum(-1)
    lengths = torch.tensor(
        [_get_feat_extract_output_lengths(l.item()) for l in lengths],
        device=device,
    )
    return features, lengths


def _get_feat_extract_output_lengths(input_length: int) -> int:
    leave = input_length % 100
    feat = (leave - 1) // 2 + 1
    return ((feat - 1) // 2 + 1 - 1) // 2 + 1 + (input_length // 100) * 13


SYSTEM_PROMPTS: dict[SystemPrompt, str] = {
    "default": "You are a helpful assistant.",
    "lyrics": "Transcribe the sung lyrics from the audio. Preserve line breaks and section structure exactly as they appear.",
}


def build_training_text(lyrics: str, num_features: int, processor, system_prompt: SystemPrompt = "default") -> str:
    """build chat-formatted text with expanded audio placeholder tokens."""
    audio_str = "<|audio_start|>" + ("<|audio_pad|>" * num_features) + "<|audio_end|>"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPTS[system_prompt]},
        {"role": "user", "content": audio_str},
        {"role": "assistant", "content": lyrics},
    ]
    return processor.apply_chat_template(messages, tokenize=False)


def tokenize_training_batch(
    items: list[dict],
    processor,
    max_length: int = 2048,
    system_prompt: SystemPrompt = "default",
    device: str = "cuda",
) -> dict:
    """build messages with expanded audio, tokenize via apply_chat_template(tokenize=True), create labels via two-pass."""
    sys = SYSTEM_PROMPTS[system_prompt]
    full_convs, prompt_convs = [], []
    for item in items:
        audio_str = "<|audio_start|>" + ("<|audio_pad|>" * int(item["num_features"])) + "<|audio_end|>"
        conv = [
            {"role": "system", "content": sys},
            {"role": "user", "content": audio_str},
            {"role": "assistant", "content": item["lyrics"]},
        ]
        full_convs.append(conv)
        prompt_convs.append(conv[:-1])

    full = processor.apply_chat_template(
        full_convs, tokenize=True, return_tensors="pt",
        padding=True, truncation=True, max_length=max_length,
        add_generation_prompt=False,
    )
    prompt = processor.apply_chat_template(
        prompt_convs, tokenize=True, return_tensors="pt",
        padding=True, truncation=True, max_length=max_length,
        add_generation_prompt=True,
    )

    labels = full["input_ids"].clone()
    for i in range(len(items)):
        labels[i, : prompt["attention_mask"][i].sum()] = -100

    return {
        "input_ids": full["input_ids"].to(device),
        "attention_mask": full["attention_mask"].to(device),
        "labels": labels.to(device),
    }


def inject_cached_features(
    thinker,
    input_ids: torch.LongTensor,
    cached_audio_features: torch.FloatTensor,
) -> torch.FloatTensor:
    """merge cached audio encoder features into text embeddings at placeholder positions."""
    inputs_embeds = thinker.get_input_embeddings()(input_ids)
    audio_mask = thinker.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds)
    inputs_embeds = inputs_embeds.masked_scatter(audio_mask, cached_audio_features)
    return inputs_embeds


def prepare_embeds_and_position_ids(
    thinker,
    input_ids: torch.LongTensor,
    attention_mask: torch.LongTensor,
    cached_audio_features: torch.FloatTensor | None = None,
) -> tuple[torch.FloatTensor, torch.LongTensor]:
    """full embedding preparation: text → cached features injection → mrope position ids."""
    inputs_embeds = inject_cached_features(thinker, input_ids, cached_audio_features)

    position_ids, rope_deltas = thinker.get_rope_index(attention_mask)
    delta0 = (1 - attention_mask).sum(dim=-1).unsqueeze(1)
    rope_deltas = rope_deltas - delta0
    thinker.rope_deltas = rope_deltas

    return inputs_embeds, position_ids


def weighted_newline_loss(
    logits: torch.FloatTensor,
    labels: torch.LongTensor,
    newline_token_id: int = 198,
    newline_weight: float = 3.0,
) -> torch.Tensor:
    """cross-entropy with higher weight on newline tokens."""
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), reduction="none")
    weight = torch.where(labels.view(-1) == newline_token_id, newline_weight, 1.0)
    return (loss * weight).mean()


def forward_with_cached(
    thinker,
    input_ids: torch.LongTensor,
    attention_mask: torch.LongTensor,
    labels: torch.LongTensor,
    cached_audio_features: torch.FloatTensor,
    newline_token_id: int = 198,
    newline_weight: float = 3.0,
) -> tuple[torch.FloatTensor, torch.Tensor]:
    """full forward pass with cached audio features and weighted loss."""
    inputs_embeds, position_ids = prepare_embeds_and_position_ids(
        thinker, input_ids, attention_mask, cached_audio_features,
    )
    outputs = thinker.model(
        attention_mask=attention_mask,
        position_ids=position_ids,
        inputs_embeds=inputs_embeds,
    )
    hidden = outputs[0]
    logits = thinker.lm_head(hidden)
    loss = weighted_newline_loss(logits, labels, newline_token_id, newline_weight)
    return logits, loss
