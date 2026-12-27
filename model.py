from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration


def load_model(
    model_name: str = "Qwen/Qwen3-ASR-0.6B-hf",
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


def to_device(inputs: dict, device: str, dtype: torch.dtype | None = None) -> dict:
    """move all tensor-ish processor outputs to device (masks may arrive as ndarrays)."""
    out = {}
    for k, v in inputs.items():
        if torch.is_tensor(v):
            v = v.to(device)
        elif isinstance(v, np.ndarray):
            v = torch.as_tensor(v).to(device)
        if torch.is_tensor(v) and dtype is not None and v.is_floating_point():
            v = v.to(dtype)
        out[k] = v
    return out


@torch.no_grad()
def encode_audio(
    model,
    processor,
    wav: np.ndarray | list[np.ndarray],
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.LongTensor]:
    """run audio through the official request builder + frozen audio encoder.

    apply_transcription_request pads each clip to the frame multiple the encoder needs
    and already expands one <|audio_pad|> per encoder frame, so counting those tokens
    gives the exact per-sample feature length for any clip duration.

    returns (audio_features [total_N, dim] flattened over the batch, lengths [batch]).
    """
    wavs = wav if isinstance(wav, list) else [wav]
    inputs = processor.apply_transcription_request(audio=wavs, sampling_rate=16000).to(device)
    features = model.get_audio_features(
        input_features=inputs["input_features"].to(model.dtype),
        input_features_mask=inputs["input_features_mask"],
    ).pooler_output
    pad_id = processor.tokenizer.convert_tokens_to_ids("<|audio_pad|>")
    lengths = (inputs["input_ids"] == pad_id).sum(-1)
    assert features.shape[0] == int(lengths.sum()), "encoder frames != audio placeholder tokens"
    return features, lengths


LANGUAGES: dict[str, str] = {
    "en": "English", "fr": "French", "es": "Spanish", "it": "Italian", "de": "German", "ru": "Russian",
}


def tokenize_training_batch(items: list[dict], processor) -> dict:
    """two-pass tokenization (prompt vs full) with prompt/pad positions masked to -100.

    the prompt is exactly what processor.apply_transcription_request builds (empty system
    turn, one <|audio_pad|> per cached encoder frame) and the supervised answer is the
    model's native `language {Name}<asr_text>{lyrics}<|im_end|>`, so finetuning keeps the
    pretrained output format and inference can use the official request/decode path.
    truncation is off; we assert <|im_end|> survived for every row.
    """
    im_end = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    prompt_texts = [
        "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>"
        + "<|audio_pad|>" * int(item["num_features"])
        + "<|audio_end|><|im_end|>\n<|im_start|>assistant\n"
        for item in items
    ]
    full_texts = [
        f"{prompt}language {'None' if not str(item['lyrics']).strip() else LANGUAGES[item['language']]}<asr_text>{str(item['lyrics']).strip()}<|im_end|>"
        for prompt, item in zip(prompt_texts, items)
    ]
    full = processor.tokenizer(full_texts, return_tensors="pt", padding=True, padding_side="right")
    prompt = processor.tokenizer(prompt_texts, return_tensors="pt", padding=True, padding_side="right")

    labels = full["input_ids"].clone()
    for i in range(len(items)):
        labels[i, : prompt["attention_mask"][i].sum()] = -100
    labels[full["attention_mask"] == 0] = -100

    assert bool((full["input_ids"] == im_end).any(-1).all()), "target lost its <|im_end|>"
    return {"input_ids": full["input_ids"], "attention_mask": full["attention_mask"], "labels": labels}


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
    inputs_embeds = inputs_embeds.masked_scatter(audio_mask, cached_audio_features.to(inputs_embeds.dtype))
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
    newline_weight: float = 1.0,
) -> torch.Tensor:
    """next-token cross-entropy over supervised positions, newline tokens upweighted.

    logits at position t predict the token at t+1, so logits drop their last step and
    labels their first. the mean is taken over supervised (non -100) targets only.
    """
    logits, labels = logits[:, :-1], labels[:, 1:]
    flat = labels.reshape(-1)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), flat, reduction="none")
    weight = torch.where(flat == newline_token_id, newline_weight, 1.0)
    mask = flat != -100
    return (loss * weight)[mask].sum() / mask.sum().clamp(min=1)


def forward_with_cached(
    model,
    input_ids: torch.LongTensor,
    attention_mask: torch.LongTensor,
    labels: torch.LongTensor,
    cached_audio_features: torch.FloatTensor,
    newline_token_id: int = 198,
    newline_weight: float = 1.0,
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
