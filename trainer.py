"""lora finetune of qwen3-asr for lyrics transcription.

data: one chunk dir for training and one for validation (chunks.parquet, plus
cache/cache.parquet from precache.py in cached mode). --keep-ids restricts training to a
chunk_id list (the label filter). targets use the model's native
`language X<asr_text>lyrics` format (see model.tokenize_training_batch).

two modes:
- cached (default): the audio tower is frozen, its outputs are read from the cache and
  lora goes on the language model only. fast, but the model cannot learn to hear better.
- --train-encoder: audio is decoded live and run through the audio tower with gradients;
  lora goes on the audio tower's attention, the audio→text projector and the language
  model (ENCODER_TARGETS). slower and heavier, no cache needed.
peft injects the adapters in place, so the plain base model can generate with them active.

selection: every eval adds `eval_wer`, the normalized WER of real greedy transcriptions
of a fixed sample of validation chunks, and the best checkpoint is picked on it. eval
loss is logged but not trusted: the validation labels are pseudo-labels too.
"""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path
from typing import Callable

import click
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset
from dotenv import load_dotenv
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file
from transformers import Trainer, TrainingArguments

from eval import score, transcribe
from model import forward_with_cached, load_model, tokenize_training_batch
from precache import load_chunk_audio, read_chunks

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
DECODER_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj)"
ENCODER_TARGETS = (
    r".*((audio_tower|language_model)\..*\.(q_proj|k_proj|v_proj|o_proj|out_proj)|multi_modal_projector\.linear_[12])"
)


class ChunkDataset(Dataset):
    """chunk metadata with either its pre-cached audio features or (live) its raw audio."""

    def __init__(self, data_dir: Path, live: bool, limit: int | None = None, keep_ids: set[str] | None = None):
        self.data_dir, self.live = data_dir, live
        rows = read_chunks(data_dir)
        if not live:
            rows = rows.merge(pd.read_parquet(data_dir / "cache" / "cache.parquet"), on="chunk_id")
        if keep_ids is not None:
            rows = rows[rows["chunk_id"].isin(keep_ids)]
        self.rows = (rows.iloc[:limit] if limit else rows).reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows.iloc[idx]
        lyrics = "" if pd.isna(row["lyrics"]) else str(row["lyrics"])
        item = {"lyrics": lyrics, "language": row["language"]}
        if self.live:
            return {**item, "wav": load_chunk_audio(row, self.data_dir)}
        features = load_file(self.data_dir / row["cache_path"])["features"]
        return {**item, "num_features": int(row["num_features"]), "cached_features": features}


def train_collate_fn(batch: list[dict], processor) -> dict:
    """tokenize prompts + targets; attach cached features or (live) mel inputs for the encoder.

    live: the official request builder turns the raw audio into padded mel features and
    tells us, via its <|audio_pad|> count, how many encoder frames each clip will produce.
    """
    if "wav" not in batch[0]:
        tokens = tokenize_training_batch(batch, processor)
        tokens["cached_features"] = torch.cat([item["cached_features"] for item in batch], dim=0)
        return tokens
    request = processor.apply_transcription_request(audio=[item["wav"] for item in batch], sampling_rate=16000)
    pad_id = processor.tokenizer.convert_tokens_to_ids("<|audio_pad|>")
    counts = (request["input_ids"] == pad_id).sum(-1).tolist()
    tokens = tokenize_training_batch([{**item, "num_features": n} for item, n in zip(batch, counts)], processor)
    tokens["input_features"] = request["input_features"]
    tokens["input_features_mask"] = request["input_features_mask"]
    return tokens


class VersoTrainModel(nn.Module):
    """adapts the peft-wrapped model to the hf Trainer: cached-feature forward, lora-only checkpoints."""

    _keys_to_ignore_on_save = None  # read by Trainer when it reloads the best checkpoint

    def __init__(self, base_model, peft_mm_model, newline_token_id: int, newline_weight: float):
        super().__init__()
        self.base_model = base_model
        self.peft_mm_model = peft_mm_model
        self.newline_token_id = newline_token_id
        self.newline_weight = newline_weight

    @property
    def config(self):
        return self.peft_mm_model.config

    @property
    def device(self) -> torch.device:
        return next(self.peft_mm_model.parameters()).device

    def gradient_checkpointing_enable(self, **kwargs) -> None:
        self.peft_mm_model.gradient_checkpointing_enable(**kwargs)

    def gradient_checkpointing_disable(self) -> None:
        self.peft_mm_model.gradient_checkpointing_disable()

    def forward(
        self, input_ids, attention_mask, labels, cached_features=None, input_features=None, input_features_mask=None, **kwargs
    ) -> dict:
        d = self.device
        if cached_features is None:  # live mode: run the (lora-adapted) audio tower with gradients
            cached_features = self.peft_mm_model.get_audio_features(
                input_features=input_features.to(d, self.base_model.dtype),
                input_features_mask=input_features_mask.to(d),
            ).pooler_output
        # only the loss is returned: under bf16 the trainer upcasts every returned tensor to
        # fp32, and full-vocab logits ([batch, seq, 152k]) cost ~1GB there for nothing.
        _, loss = forward_with_cached(
            self.base_model,
            input_ids.to(d),
            attention_mask.to(d),
            labels.to(d),
            cached_features.to(d),
            newline_token_id=self.newline_token_id,
            newline_weight=self.newline_weight,
            peft_mm_model=self.peft_mm_model,
        )
        return {"loss": loss}

    def state_dict(self, *args, **kwargs) -> dict:
        full = self.peft_mm_model.state_dict(*args, **kwargs)
        return {k: v for k, v in full.items() if ".lora_" in k}

    def load_state_dict(self, state_dict, *args, **kwargs):
        return self.peft_mm_model.load_state_dict(state_dict, False, **kwargs)


def make_wer_fn(
    base_model, processor, rows: pd.DataFrame, audio_root: Path, out: Path, repetition_penalty: float, batch_size: int = 1
) -> Callable[[], float]:
    """returns a function that transcribes `rows` with the current weights and gives their WER.

    one clip per batch: finetuned models are loop-prone and batched scores swing by several
    WER points with batch composition. the latest hypotheses are written to `out`.
    """

    def wer_fn() -> float:
        was_training = base_model.training
        base_model.eval()
        hyps: list[str] = []
        for start in range(0, len(rows), batch_size):
            wavs = [load_chunk_audio(row, audio_root) for _, row in rows.iloc[start : start + batch_size].iterrows()]
            hyps.extend(
                h["transcription"]
                for h in transcribe(base_model, processor, wavs, repetition_penalty=repetition_penalty)
            )
        base_model.train(was_training)
        frame = pd.DataFrame(
            {"chunk_id": rows["chunk_id"], "language": rows["language"], "ref": rows["lyrics"].astype(str), "hyp": hyps}
        )
        frame.to_parquet(out, index=False)
        return score(frame)["wer"]

    return wer_fn


class VersoTrainer(Trainer):
    """hf Trainer whose evaluation also reports transcription WER (`eval_wer`)."""

    wer_fn: Callable[[], float]

    def evaluate(self, *args, **kwargs) -> dict:
        metrics = super().evaluate(*args, **kwargs)
        metrics["eval_wer"] = self.wer_fn()
        self.log({"eval_wer": metrics["eval_wer"]})
        return metrics


def create_trainer(
    model_name: str,
    data_dir: Path,
    valid_dir: Path,
    output_dir: Path,
    init_adapter: Path | None,
    keep_ids: Path | None,
    eval_chunks: int,
    repetition_penalty: float,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    lora_target_modules: tuple[str, ...] | str | None,
    train_encoder: bool,
    lr: float,
    max_steps: int | None,
    num_epochs: int,
    batch_size: int,
    grad_accum: int,
    warmup_steps: int,
    logging_steps: int,
    eval_steps: int,
    save_steps: int,
    overfit: bool,
    wandb: bool,
    run_name: str,
    newline_token_id: int,
    newline_weight: float,
    dtype: str,
    device: str,
    gradient_checkpointing: bool,
) -> tuple[VersoTrainer, nn.Module]:
    """builds model + lora + datasets + trainer. overfit mode trains and evaluates on the same 8 chunks."""
    base_model, processor = load_model(model_name, device=device, dtype=DTYPES[dtype], freeze_audio_encoder=True)
    peft_config = LoraConfig(
        r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
        target_modules=lora_target_modules or (ENCODER_TARGETS if train_encoder else DECODER_TARGETS),
        bias="none", task_type=None,
    )
    if init_adapter is not None:
        peft_mm_model = PeftModel.from_pretrained(base_model.model, str(init_adapter), is_trainable=True)
        for name, param in peft_mm_model.named_parameters():
            param.requires_grad = "lora_" in name
        click.echo(f"initialized trainable adapter from {init_adapter}")
    else:
        peft_mm_model = get_peft_model(base_model.model, peft_config)
    train_model = VersoTrainModel(base_model, peft_mm_model, newline_token_id, newline_weight)
    trainable = sum(p.numel() for p in peft_mm_model.parameters() if p.requires_grad)
    click.echo(f"trainable params: {trainable / 1e6:.1f}M (train_encoder={train_encoder})")

    keep = set(keep_ids.read_text().split()) if keep_ids else None
    train_ds = ChunkDataset(data_dir, train_encoder, limit=8 if overfit else None, keep_ids=keep)
    eval_ds = train_ds if overfit else ChunkDataset(valid_dir, train_encoder)
    click.echo(f"train chunks: {len(train_ds)}, valid chunks: {len(eval_ds)}")
    eval_root = data_dir if overfit else valid_dir
    wer_rows = eval_ds.rows.sample(min(eval_chunks, len(eval_ds)), random_state=0).reset_index(drop=True)

    args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=lr,
        optim="adamw_torch_fused" if device == "cuda" else "adamw_torch",
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        max_steps=max_steps if max_steps else -1,
        num_train_epochs=num_epochs,
        warmup_steps=warmup_steps,
        lr_scheduler_type="cosine",
        logging_steps=logging_steps,
        eval_strategy="no" if overfit else "steps",
        eval_steps=eval_steps,
        save_strategy="no" if overfit else "steps",
        save_steps=save_steps,
        save_total_limit=3,
        bf16=(dtype == "bfloat16"),
        fp16=(dtype == "float16"),
        use_cpu=(device == "cpu"),
        remove_unused_columns=False,
        prediction_loss_only=True,
        report_to=["wandb"] if wandb else ["none"],
        run_name=run_name,
        gradient_checkpointing=gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=0 if overfit else 4,
        dataloader_pin_memory=False,
        load_best_model_at_end=not overfit,
        metric_for_best_model="eval_wer",
        greater_is_better=False,
    )
    trainer = VersoTrainer(
        model=train_model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=lambda batch: train_collate_fn(batch, processor),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.wer_fn = make_wer_fn(
        base_model, processor, wer_rows, eval_root, output_dir / "eval_hyps.parquet", repetition_penalty
    )
    return trainer, peft_mm_model


@click.command()
@click.option("--model-name", default="Qwen/Qwen3-ASR-0.6B-hf", show_default=True)
@click.option("--data-dir", required=True, type=click.Path(path_type=Path), help="training chunk dir (with cache/)")
@click.option("--valid-dir", default=None, type=click.Path(path_type=Path), help="validation chunk dir (with cache/); not needed with --overfit")
@click.option("--output-dir", default="runs/verso-v1", type=click.Path(path_type=Path), show_default=True)
@click.option("--init-adapter", default=None, type=click.Path(exists=True, path_type=Path), help="existing peft adapter dir to initialize trainable weights")
@click.option("--keep-ids", default=None, type=click.Path(path_type=Path, exists=True), help="txt of chunk_ids to train on (label filter)")
@click.option("--eval-chunks", default=200, type=int, show_default=True, help="validation chunks transcribed for eval_wer")
@click.option("--repetition-penalty", default=1.05, type=float, show_default=True, help="decoding penalty for eval_wer (1.0 = off)")
@click.option("--lr", default=1e-4, type=float, show_default=True)
@click.option("--max-steps", default=None, type=int)
@click.option("--num-epochs", default=2, type=int, show_default=True)
@click.option("--batch-size", default=2, type=int, show_default=True)
@click.option("--grad-accum", default=8, type=int, show_default=True)
@click.option("--lora-r", default=16, type=int, show_default=True)
@click.option("--lora-alpha", default=32, type=int, show_default=True)
@click.option("--lora-dropout", default=0.05, type=float, show_default=True)
@click.option("--lora-targets", default=None, help="peft target modules: regex, or comma-list (default: by mode)")
@click.option("--train-encoder/--cached-encoder", default=False, help="train the audio tower + projector on live audio")
@click.option("--overfit/--no-overfit", default=False, help="train and evaluate on the same 8 chunks")
@click.option("--wandb/--no-wandb", default=False)
@click.option("--wandb-project", default="versolyrics", show_default=True)
@click.option("--run-name", default=None, type=str, help="run name (default: verso-<model>)")
@click.option("--newline-token-id", default=198, type=int, show_default=True)
@click.option("--newline-weight", default=1.0, type=float, show_default=True)
@click.option("--dtype", default="bfloat16", type=click.Choice(list(DTYPES)), show_default=True)
@click.option("--device", default="cuda", show_default=True)
@click.option("--resume-from", default=None, type=str)
@click.option("--gradient-checkpointing/--no-gradient-checkpointing", default=True)
@click.option("--logging-steps", default=10, type=int, show_default=True)
@click.option("--eval-steps", default=200, type=int, show_default=True)
@click.option("--save-steps", default=200, type=int, show_default=True)
@click.option("--warmup-steps", default=50, type=int, show_default=True)
def main(wandb_project: str, resume_from: str | None, lora_targets: str | None, **kwargs) -> None:
    """lora fine-tune qwen3-asr for lyrics transcription."""
    load_dotenv()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    if not kwargs["overfit"] and kwargs["valid_dir"] is None:
        raise click.UsageError("--valid-dir is required unless --overfit")
    kwargs["lora_target_modules"] = tuple(lora_targets.split(",")) if lora_targets and "," in lora_targets else lora_targets
    kwargs["run_name"] = kwargs["run_name"] or f"verso-{kwargs['model_name'].split('/')[-1].lower()}"
    run_id = f"{kwargs['run_name']}_{dt.datetime.now():%Y%m%d_%H%M%S}"
    os.environ["WANDB_PROJECT"] = wandb_project

    if kwargs["wandb"]:
        import wandb

        wandb.init(id=run_id, project=wandb_project, name=kwargs["run_name"], resume="allow", reinit=True)

    trainer, peft_model = create_trainer(**kwargs)
    click.echo(f"zero-shot eval_wer: {trainer.wer_fn():.2f}")
    trainer.train(resume_from_checkpoint=resume_from)
    click.echo(f"final metrics: {trainer.evaluate()}")

    peft_model.save_pretrained(str(kwargs["output_dir"] / "adapter"))
    click.echo(f"adapter saved to {kwargs['output_dir'] / 'adapter'}; hypotheses in eval_hyps.parquet")

    if kwargs["wandb"]:
        import wandb

        wandb.finish()


if __name__ == "__main__":
    main()
