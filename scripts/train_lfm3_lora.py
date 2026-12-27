"""minimal lora sft probe for LiquidAI/LFM3-Audio-2B on curated verso lyrics chunks.

trains a lightweight peft lora adapter (default 200 steps, bs 1 x ga 8 = 1,600 clips)
using the exact chat template of LFM3-Audio-2B (`Perform ASR.` -> formatted lyrics)
with prompt tokens masked to -100, then saves the adapter for `eval_lfm3_probe.py`.
"""

from __future__ import annotations

import math
import pathlib as pl
import tempfile
from typing import Any

import click
import pandas as pd
import soundfile as sf
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForMultimodalLM, AutoProcessor

from precache import load_chunk_audio, read_chunks


def build_sample_inputs(
    processor: Any,
    wav_16k: Any,
    lyrics: str,
    tmp_wav: pl.Path,
    device: str,
) -> dict[str, torch.Tensor]:
    """builds prompt+target token tensors with prompt positions masked to -100."""
    sf.write(tmp_wav, wav_16k, 16000)
    prompt_conv = [
        {"role": "system", "content": "Perform ASR."},
        {"role": "user", "content": [{"type": "audio", "audio": str(tmp_wav)}]},
    ]
    full_conv = [
        *prompt_conv,
        {"role": "assistant", "content": lyrics},
    ]
    prompt_in = processor.apply_chat_template(
        prompt_conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    )
    full_in = processor.apply_chat_template(
        full_conv, add_generation_prompt=False, tokenize=True, return_dict=True, return_tensors="pt"
    )
    labels = full_in["input_ids"].clone()
    prompt_len = int(prompt_in["input_ids"].shape[1])
    labels[:, :prompt_len] = -100
    out = {k: v.to(device) if torch.is_tensor(v) else v for k, v in full_in.items()}
    out["labels"] = labels.to(device)
    return out


@click.command()
@click.option("--model-name", default="LiquidAI/LFM3-Audio-2B", show_default=True)
@click.option("--data-dir", required=True, type=click.Path(exists=True, path_type=pl.Path))
@click.option("--output-dir", default="runs/lfm3-2b-short", show_default=True, type=pl.Path)
@click.option("--max-steps", default=200, show_default=True, type=int)
@click.option("--grad-accum", default=8, show_default=True, type=int)
@click.option("--lr", default=1e-4, show_default=True, type=float)
@click.option("--lora-r", default=16, show_default=True, type=int)
@click.option("--lora-alpha", default=32, show_default=True, type=int)
@click.option("--seed", default=42, show_default=True, type=int)
@click.option("--device", default="cuda", show_default=True)
def main(
    model_name: str,
    data_dir: pl.Path,
    output_dir: pl.Path,
    max_steps: int,
    grad_accum: int,
    lr: float,
    lora_r: int,
    lora_alpha: int,
    seed: int,
    device: str,
) -> None:
    """runs a short lora sft probe on LiquidAI/LFM3-Audio-2B."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)

    rows = read_chunks(data_dir).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    click.echo(f"loaded {len(rows)} training chunks from {data_dir}")

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    base = AutoModelForMultimodalLM.from_pretrained(
        model_name, dtype=dtype, device_map=device, trust_remote_code=True
    )
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)

    # Target standard attention/projection linear layers across backbone + audio encoder
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lora_cfg)
    model.train()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    click.echo(f"lfm3 trainable params: {trainable / 1e6:.2f}M")

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
        fused=(device == "cuda"),
    )
    warmup = max(10, max_steps // 10)
    tmp_wav = pl.Path(tempfile.mkdtemp(prefix="lfm3_sft_")) / "clip.wav"

    opt.zero_grad(set_to_none=True)
    row_idx = 0
    for step in range(1, max_steps + 1):
        # Cosine LR with linear warmup
        if step <= warmup:
            cur_lr = lr * step / warmup
        else:
            prog = (step - warmup) / max(1, max_steps - warmup)
            cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        step_loss = 0.0
        valid_micro = 0
        for _ in range(grad_accum):
            row = rows.iloc[row_idx % len(rows)]
            row_idx += 1
            lyrics = "" if pd.isna(row["lyrics"]) else str(row["lyrics"]).strip()
            try:
                wav = load_chunk_audio(row, data_dir)
                batch = build_sample_inputs(processor, wav, lyrics, tmp_wav, device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    loss = model(**batch).loss / grad_accum
                if torch.isfinite(loss):
                    loss.backward()
                    step_loss += float(loss.item())
                    valid_micro += 1
            except Exception as exc:
                click.echo(f"skip row {row['chunk_id']}: {exc}")
                continue

        if valid_micro > 0:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

        if step % 20 == 0 or step == 1 or step == max_steps:
            click.echo(f"step {step:4d}/{max_steps} | loss={step_loss:.4f} | lr={cur_lr:.2e}")

    adapter_dir = output_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    click.echo(f"lfm3 adapter saved to {adapter_dir}")


if __name__ == "__main__":
    main()
