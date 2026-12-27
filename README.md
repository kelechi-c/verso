# verso

Formatted multilingual lyrics transcription, LoRA-finetuned on [`Qwen/Qwen3-ASR-1.7B-hf`](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf).

Weights: **[`tensorkelechi/verso-lyrics-qwen3-asr-1.7b`](https://huggingface.co/tensorkelechi/verso-lyrics-qwen3-asr-1.7b)** (PEFT LoRA adapter, 37 MB, unmerged — attach to `model.model`).

## Quickstart

```python
import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

base = "Qwen/Qwen3-ASR-1.7B-hf"
model = Qwen3ASRForConditionalGeneration.from_pretrained(base, torch_dtype=torch.bfloat16).cuda()
PeftModel.from_pretrained(model.model, "tensorkelechi/verso-lyrics-qwen3-asr-1.7b")
model.eval()
processor = AutoProcessor.from_pretrained(base)
```

Or transcribe a full song with sliding 30s windows:

```bash
uv run python transcribe_song.py samples/bad_guy.mp3 \
  --model-name Qwen/Qwen3-ASR-1.7B-hf \
  --adapter runs/sft-v3-1.7b-weighted/adapter
```

## Comparison: `bad_guy.mp3`

Base `Qwen3-ASR-1.7B-hf` outputs flat prose and loops at the end. Verso produces clean line breaks, punctuation, and tighter structure (10.5% normalized WER vs LRCLIB).

| Base `Qwen3-ASR-1.7B-hf` | Verso (`v3 weighted`) |
| :--- | :--- |
| White shirt, now red. My bloody no sleeping. You on your tip toes creeping around like no one knows. Think you're so criminal. Bruises on my wrist. Both my knees for you. Don't say thank you, please. I do what I want when I'm wanting to. My soul so cynical. So you're a tough guy, like you really rough guy, just can't get enough guy, chest always so puff guy. I'm that bad type, make your mama sad type, make your girlfriend mad type, might seduce your dad type. I'm the bad guy. Duh. ... I'm a bad guy. I'm a bad guy. I'm a bad guy. | White shirt, now red my bloody<br>No sleepin', you're on your tip<br>Beetles creepin' around like no one knows<br>Think you're so criminal<br>Bruises,<br>Both my knees for you, don't say thank you<br>Oh please, I do what I want when I'm wanting to<br>My soul, so cynical<br>So you're a tough guy, like a really rough guy<br>Just can't get enough guy, chest always so puffed guy<br>I'm that bad type, make your mama sad type<br>Make your girlfriend mad type, might seduce your dad type<br>I'm the bad guy<br>Duh<br>I'm the bad guy |

## Results (Jam-ALT v1.4.0, stratified 28-song subset)

| Mode | Metric | Zero-Shot 1.7B | SFT v1 | SFT v3 | **v3 weighted** |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `chunks` (184) | WER ↓ | 28.37 | 24.12 | 24.21 | **23.21** |
| | F1_line ↑ | — | 66.21 | **67.99** | 65.67 |
| | F1_punc ↑ | 22.86 | **31.41** | 26.25 | 28.29 |
| | F1_sect ↑ | — | 5.26 | 2.14 | **8.00** |
| `song30s` (28) | WER ↓ | 29.06 | 25.31 | **25.04** | 25.53 |
| | F1_line ↑ | 18.11 | **73.86** | 70.44 | 71.97 |
| | F1_punc ↑ | 23.94 | **35.07** | 29.60 | 33.58 |
| | F1_sect ↑ | — | **23.88** | 4.20 | 22.79 |
| `silence` (54) | hallucination ↓ | 44.44% | 12.96% | **1.85%** | 11.11% |

## Repo Layout

- `model.py` — Qwen3-ASR wrapper, tokenization, masked newline-weighted loss
- `trainer.py` — PEFT LoRA trainer (`--train-encoder`, `--init-adapter`)
- `eval.py` / `eval_alt.py` — chunk WER/CER and Jam-ALT v1.4.0 formatting/silence eval
- `transcribe_song.py` — sliding 30s-window full-song CLI
- `curate_data.py`, `build_muljam_chunks.py`, `prepare_chunks.py` — dataset curation pipeline
- `scripts/` — dataset builders (`build_sft_v3.py`, `make_weighted_v3.py`), RunPod/Modal runners, showcase builder

## License

Code is MIT. Training sources include research/non-commercial corpora (MulJam CC BY-NC-SA 4.0, Music4All research-only, GTSinger research license), so the released adapter weights are for **research / non-commercial use**.
