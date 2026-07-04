from __future__ import annotations

from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

SystemPrompt = Literal["default", "lyrics"]


def load_model(
    model_name: str = "Qwen/Qwen3-ASR-1.7B",
    device: str = "cuda",
    freeze_audio_encoder: bool = True,
    dtype: torch.dtype = torch.bfloat16,
):
    model = Qwen3ASRForConditionalGeneration.from_pretrained(model_name, torch_dtype=dtype)
    processor = AutoProcessor.from_pretrained(model_name)

    if freeze_audio_encoder:
        for p in model.model.audio_tower.parameters():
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
    if isinstance(wav, list):
        text = [""] * len(wav)
    else:
        text = ""
    inputs = processor(text=text, audio=wav, sampling_rate=16000, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items() if hasattr(v, "to")}
    output = model.get_audio_features(
        input_features=inputs["input_features"].to(model.dtype),
        input_features_mask=inputs["input_features_mask"],
    )
    features = output.last_hidden_state
    n_window = model.config.audio_config.n_window
    lengths = inputs["input_features_mask"].sum(-1)
    lengths = torch.tensor(
        [_get_feat_extract_output_lengths(l.item(), n_window=n_window) for l in lengths],
        device=device,
    )
    return features, lengths


def _get_feat_extract_output_lengths(input_length: int, n_window: int = 50) -> int:
    chunk_len = n_window * 2
    num_chunks = input_length // chunk_len
    leave = input_length % chunk_len
    post_cnn = (((chunk_len - 1) // 2 + 1 - 1) // 2 + 1 - 1) // 2 + 1
    if leave == 0:
        return num_chunks * post_cnn
    feat = (((leave - 1) // 2 + 1 - 1) // 2 + 1 - 1) // 2 + 1
    return num_chunks * post_cnn + feat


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
    """build messages with expanded audio, tokenize via two-pass, create labels."""
    sys = SYSTEM_PROMPTS[system_prompt]
    full_texts, prompt_texts = [], []
    for item in items:
        audio_str = "<|audio_start|>" + ("<|audio_pad|>" * int(item["num_features"])) + "<|audio_end|>"
        full = f"<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n{audio_str}<|im_end|>\n<|im_start|>assistant\n{item['lyrics']}<|im_end|>"
        prompt = f"<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n{audio_str}<|im_end|>\n<|im_start|>assistant\n"
        full_texts.append(full)
        prompt_texts.append(prompt)

    full = processor.tokenizer(
        full_texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length,
    )
    prompt = processor.tokenizer(
        prompt_texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length,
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
    mm_model,
    input_ids: torch.LongTensor,
    cached_audio_features: torch.FloatTensor,
) -> torch.FloatTensor:
    """merge cached audio encoder features into text embeddings at placeholder positions.
    mm_model is the Qwen3ASRModel (or PEFT-wrapped variant).
    """
    inputs_embeds = mm_model.get_input_embeddings()(input_ids)
    audio_mask = mm_model.get_placeholder_mask(
        input_ids, inputs_embeds=inputs_embeds, audio_features=cached_audio_features
    )
    inputs_embeds = inputs_embeds.masked_scatter(audio_mask, cached_audio_features)
    return inputs_embeds


def prepare_embeds_and_position_ids(
    mm_model,
    input_ids: torch.LongTensor,
    attention_mask: torch.LongTensor,
    cached_audio_features: torch.FloatTensor | None = None,
) -> tuple[torch.FloatTensor, torch.LongTensor]:
    """full embedding preparation: text → cached features injection → position ids."""
    inputs_embeds = inject_cached_features(mm_model, input_ids, cached_audio_features)

    position_ids = attention_mask.cumsum(-1) - 1
    position_ids = position_ids.masked_fill(attention_mask == 0, 0)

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
    model,
    input_ids: torch.LongTensor,
    attention_mask: torch.LongTensor,
    labels: torch.LongTensor,
    cached_audio_features: torch.FloatTensor,
    newline_token_id: int = 198,
    newline_weight: float = 3.0,
    peft_mm_model=None,
) -> tuple[torch.FloatTensor, torch.Tensor]:
    """full forward pass with cached audio features and weighted loss.
    model: full Qwen3ASRForConditionalGeneration (provides lm_head)
    peft_mm_model: optional PEFT-wrapped Qwen3ASRModel (defaults to model.model)
    """
    mm_model = peft_mm_model or model.model
    inputs_embeds, position_ids = prepare_embeds_and_position_ids(
        mm_model, input_ids, attention_mask, cached_audio_features,
    )
    outputs = mm_model.language_model(
        attention_mask=attention_mask,
        position_ids=position_ids,
        inputs_embeds=inputs_embeds,
    )
    hidden = outputs[0]
    logits = model.lm_head(hidden)
    loss = weighted_newline_loss(logits, labels, newline_token_id, newline_weight)
    return logits, loss
