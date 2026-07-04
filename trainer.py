from __future__ import annotations

from pathlib import Path
from typing import Literal

import click
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from transformers import Trainer, TrainingArguments

from model import (
    forward_with_cached,
    load_model,
    tokenize_training_batch,
    weighted_newline_loss,
)

SystemPrompt = Literal["default", "lyrics"]


class ChunkCacheDataset(Dataset):
    """loads chunk metadata and pre-cached audio features."""

    def __init__(self, data_dir: Path, split: str = "train", limit: int | None = None, system_prompt: SystemPrompt = "default"):
        self.data_dir = data_dir
        self.system_prompt = system_prompt

        chunks_path = data_dir / "chunks.parquet"
        cache_meta_path = data_dir / "cache" / "cache.parquet"
        self.chunks = pd.read_parquet(chunks_path) if chunks_path.exists() else pd.read_csv(chunks_path)
        self.cache_meta = pd.read_parquet(cache_meta_path)

        self.chunks = self.chunks.merge(self.cache_meta, on="chunk_id", how="inner")
        if split == "train":
            subset = self.chunks.sample(frac=0.9, random_state=42) if len(self.chunks) > 10 else self.chunks
        elif split == "valid":
            subset = self.chunks.drop(self.chunks.sample(frac=0.9, random_state=42).index) if len(self.chunks) > 10 else self.chunks
        else:
            subset = self.chunks
        if limit:
            subset = subset.iloc[:limit]
        self.subset = subset.reset_index(drop=True)

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        row = self.subset.iloc[idx]
        cache = load_file(self.data_dir / row["cache_path"])
        return {
            "chunk_id": row["chunk_id"],
            "lyrics": row["lyrics"],
            "cached_features": cache["features"],
            "num_features": int(row["num_features"]),
            "language": row.get("language", ""),
        }


def train_collate_fn(batch: list[dict], processor, system_prompt: SystemPrompt, max_length: int, device: str):
    """build training batch: tokenize via apply_chat_template(tokenize=True), stack cached features."""
    tokens = tokenize_training_batch(batch, processor, max_length=max_length, system_prompt=system_prompt, device=device)

    features = [item["cached_features"].to(device) for item in batch]
    tokens["cached_features"] = torch.cat(features, dim=0)

    return tokens


class VersoTrainModel(nn.Module):
    """wraps a peft-wrapped qwen3_asr model for training with cached audio features."""

    def __init__(self, base_model, peft_mm_model):
        super().__init__()
        self.base_model = base_model
        self.peft_mm_model = peft_mm_model

    @property
    def config(self):
        return self.peft_mm_model.config

    @property
    def device(self):
        return next(self.peft_mm_model.parameters()).device

    def gradient_checkpointing_enable(self, **kwargs):
        self.peft_mm_model.gradient_checkpointing_enable(**kwargs)

    def gradient_checkpointing_disable(self):
        self.peft_mm_model.gradient_checkpointing_disable()

    def forward(self, input_ids=None, attention_mask=None, labels=None, cached_features=None, **kwargs):
        logits, loss = forward_with_cached(
            self.base_model, input_ids, attention_mask, labels, cached_features,
            peft_mm_model=self.peft_mm_model,
        )
        return {"loss": loss, "logits": logits}

    def state_dict(self, *args, **kwargs):
        return self.peft_mm_model.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict, *args, **kwargs):
        return self.peft_mm_model.load_state_dict(state_dict, *args, **kwargs)


def create_trainer(
    model_name: str = "Qwen/Qwen3-ASR-1.7B",
    data_dir: str | Path = "data/chunks",
    output_dir: str | Path = "runs/verso-v1",
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    lora_target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    lr: float = 2e-4,
    max_steps: int | None = None,
    num_epochs: int = 3,
    batch_size: int = 4,
    grad_accum: int = 4,
    max_length: int = 2048,
    warmup_steps: int = 50,
    logging_steps: int = 10,
    eval_steps: int = 100,
    save_steps: int = 500,
    overfit: bool = False,
    wandb: bool = False,
    wandb_project: str = "verso",
    system_prompt: SystemPrompt = "default",
    newline_token_id: int = 198,
    newline_weight: float = 3.0,
    dtype: str = "bfloat16",
    device: str = "cuda",
    resume_from: str | None = None,
    gradient_checkpointing: bool = True,
    deepspeed: str | None = None,
) -> tuple[Trainer, nn.Module]:
    dt = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
    base_model, processor = load_model(model_name, device=device, dtype=dt, freeze_audio_encoder=True)

    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=list(lora_target_modules),
        bias="none",
        task_type=None,
    )
    peft_mm_model = get_peft_model(base_model.model, peft_config)

    for name, param in peft_mm_model.named_parameters():
        if "audio_tower" in name and "lora" in name:
            param.requires_grad = False

    train_model = VersoTrainModel(base_model, peft_mm_model)
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)

    train_ds = ChunkCacheDataset(data_dir, split="train", limit=8 if overfit else None, system_prompt=system_prompt)
    eval_ds = ChunkCacheDataset(data_dir, split="valid", limit=8 if overfit else None, system_prompt=system_prompt)

    def collator(batch):
        return train_collate_fn(batch, processor, system_prompt, max_length, device)

    args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        max_steps=max_steps,
        num_train_epochs=num_epochs if num_epochs is not None else 3,
        warmup_steps=warmup_steps,
        logging_steps=logging_steps,
        eval_strategy="steps" if not overfit else "no",
        eval_steps=eval_steps,
        save_steps=save_steps,
        save_total_limit=3,
        bf16=(dtype == "bfloat16"),
        fp16=(dtype == "float16"),
        use_cpu=(device == "cpu"),
        remove_unused_columns=False,
        report_to=["wandb"] if wandb else ["none"],
        run_name=wandb_project if wandb else None,
        gradient_checkpointing=gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        dataloader_num_workers=4,
        dataloader_pin_memory=False,
        deepspeed=deepspeed,
        load_best_model_at_end=False if overfit else True,
        metric_for_best_model="eval_loss" if not overfit else None,
    )

    trainer = Trainer(
        model=train_model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds if not overfit else None,
        data_collator=collator,
    )

    return trainer, peft_mm_model


@click.command()
@click.option("--model-name", default="Qwen/Qwen3-ASR-1.7B", show_default=True)
@click.option("--data-dir", required=True, type=click.Path(path_type=Path))
@click.option("--output-dir", default="runs/verso-v1", type=click.Path(path_type=Path), show_default=True)
@click.option("--lr", default=2e-4, type=float, show_default=True)
@click.option("--max-steps", default=None, type=int)
@click.option("--num-epochs", default=3, type=int, show_default=True)
@click.option("--batch-size", default=4, type=int, show_default=True)
@click.option("--grad-accum", default=4, type=int, show_default=True)
@click.option("--max-length", default=2048, type=int, show_default=True)
@click.option("--lora-r", default=16, type=int, show_default=True)
@click.option("--lora-alpha", default=32, type=int, show_default=True)
@click.option("--lora-dropout", default=0.05, type=float, show_default=True)
@click.option("--lora-targets", default="q_proj,k_proj,v_proj,o_proj", show_default=True)
@click.option("--overfit/--no-overfit", default=False, help="use 8 samples, skip eval")
@click.option("--wandb/--no-wandb", default=False)
@click.option("--wandb-project", default="verso", show_default=True)
@click.option("--system-prompt", default="default", type=click.Choice(["default", "lyrics"]), show_default=True)
@click.option("--newline-token-id", default=198, type=int, show_default=True)
@click.option("--newline-weight", default=3.0, type=float, show_default=True)
@click.option("--dtype", default="bfloat16", type=click.Choice(["float16", "bfloat16", "float32"]), show_default=True)
@click.option("--device", default="cuda", show_default=True)
@click.option("--resume-from", default=None, type=str)
@click.option("--deepspeed", default=None, type=str)
@click.option("--gradient-checkpointing/--no-gradient-checkpointing", default=True)
@click.option("--logging-steps", default=10, type=int, show_default=True)
@click.option("--eval-steps", default=100, type=int, show_default=True)
@click.option("--save-steps", default=500, type=int, show_default=True)
@click.option("--warmup-steps", default=50, type=int, show_default=True)
def main(**kwargs):
    """lora fine-tune qwen3-asr for lyrics transcription."""
    if isinstance(kwargs.get("lora_targets"), str):
        kwargs["lora_target_modules"] = tuple(kwargs.pop("lora_targets").split(","))
    trainer, peft_model = create_trainer(**kwargs)

    trainer.train(resume_from_checkpoint=kwargs.get("resume_from"))

    trainer.save_model()
    click.echo(f"model saved to {kwargs['output_dir']}")


if __name__ == "__main__":
    main()
