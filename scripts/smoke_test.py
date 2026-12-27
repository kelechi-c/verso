"""end-to-end smoke test: generate tiny ckpt → precache → overfit train."""

from __future__ import annotations

from pathlib import Path

import click
from scripts.make_tiny_ckpt import main as make_tiny_ckpt


@click.command()
@click.option("--ckpt-dir", default="ckpts/tiny-test", type=click.Path(path_type=Path), show_default=True)
@click.option("--data-dir", default="data/smoke", type=click.Path(path_type=Path), show_default=True)
@click.option("--hidden-size", default=256, type=int, show_default=True)
@click.option("--num-layers", default=2, type=int, show_default=True)
@click.option("--device", default="cpu", show_default=True)
def main(ckpt_dir: Path, data_dir: Path, hidden_size: int, num_layers: int, device: str):
    """run full pipeline: tiny checkpoint → precache → trainer overfit."""
    # step 0: create tiny checkpoint
    if not (ckpt_dir / "model.safetensors").exists():
        click.echo("--- step 0: generating tiny checkpoint ---")
        make_tiny_ckpt.callback(
            output_dir=ckpt_dir,
            source_model="Qwen/Qwen3-ASR-0.6B-hf",
            hidden_size=hidden_size,
            num_layers=num_layers,
            dtype="float32",
        )
    else:
        click.echo("tiny checkpoint already exists, skipping step 0")

    # step 1: prepare chunk data if needed
    if not (data_dir / "chunks.parquet").exists():
        click.echo("--- step 1: preparing chunk data ---")
        from prepare_chunks import main as prepare_chunks

        prepare_chunks.callback(
            dataset="jamendolyrics/jam-alt",
            split="test",
            output_dir=data_dir,
            limit=4,
            sample_rate=16000,
            chunk_seconds=10.0,
            audio_column="audio",
            audio_format="safetensors",
        )
    else:
        click.echo("chunk data already exists, skipping step 1")

    # step 2: precache
    click.echo("--- step 2: precaching audio encoder ---")
    from precache import main as precache_main

    precache_main.callback(
        model_name=str(ckpt_dir),
        data_dir=data_dir,
        output_dir=data_dir / "cache",
        batch_size=1,
        num_workers=0,
        device=device,
        dtype="float32",
        separate_vocals=False,
        limit=4,
    )

    # step 3: overfit train
    click.echo("--- step 3: overfit training ---")
    from trainer import main as trainer_main

    trainer_main.callback(
        model_name=str(ckpt_dir),
        data_dir=data_dir,
        valid_dir=None,
        output_dir=data_dir / "runs" / "smoke-overfit",
        keep_ids=None,
        eval_chunks=4,
        repetition_penalty=1.0,
        lr=1e-3,
        max_steps=5,
        num_epochs=1,
        batch_size=2,
        grad_accum=1,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        lora_targets="q_proj,k_proj,v_proj,o_proj",
        train_encoder=False,
        overfit=True,
        wandb=False,
        wandb_project="versolyrics",
        run_name=None,
        newline_token_id=198,
        newline_weight=1.0,
        dtype="float32",
        device=device,
        resume_from=None,
        gradient_checkpointing=False,
        logging_steps=1,
        eval_steps=5,
        save_steps=10,
        warmup_steps=0,
    )

    click.echo("--- smoke test passed ---")


if __name__ == "__main__":
    main()
