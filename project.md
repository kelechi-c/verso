# verso — project jotter

## goal
finetune a small multilingual LLM-based model for automatic lyrics transcription (ALT),
fits 4–6GB GPU.

## architecture decision
- base: **Qwen3-ASR-0.6B** (Apache-2.0). 52 langs, explicitly trained on
  "Speech, Singing Voice, Songs with BGM". 1.7B variant as stretch for 6GB.
- why not Qwen2.5-Omni (virgil_lyrics post-mortem):
  - GT was Whisper pseudo-labels (`fixed_reconstructed_lyrics`) → noisy targets
  - prompt demanded verse/chorus structure absent from GT → format hallucination → repetition
  - omni thinker is chat-tuned; constrained long-form decoding degenerates into loops
  - LoRA + trainable audio tower @ lr 1e-6 on limited data = underfit + instability
  - GRPO stacked on weak SFT amplifies degeneration
- memory math (0.6B): bf16 weights ~1.2GB + frozen encoder cache + LoRA/AdamW (~10M trainable ≈ 160MB)
  + grad-checkpointed activations → fits 4GB with bs 1–2 × 30s chunks.

## components
- `model.py`: Qwen3-ASR wrapper. load_model, encode_audio (frozen tower),
  inject_cached_features / prepare_embeds_and_position_ids (cached-feature training path),
  tokenize_training_batch (two-pass prompt/full tokenization → labels), weighted_newline_loss,
  forward_with_cached.
- `precache.py`: runs separation (htdemucs) + frozen audio encoder over chunks → safetensors cache.
- `separation.py`: htdemucs vocals stem, 16k mono in/out.
- `trainer.py`: PEFT LoRA + HF Trainer, ChunkCacheDataset, click CLI (--overfit/--wandb).
- `prepare_chunks.py` / `download_muljam.py` / `filter_muljam.py`: data pipeline from MULJAM/Jamendo.
- `refs/Qwen3-ASR`: official repo incl. `finetuning/qwen3_asr_sft.py`
  (jsonl format: `language <Lang><asr_text>...` prefix = free language conditioning).
- `refs/ALT-Preprocess`: jhuang448 preprocessing for DALI v2/MulJam v2/MultiLang Jamendo v1.1,
  has preconstructed train/valid/test splits + demucs separation + line segmentation.

## datasets (verified against refs/)
- MULJAM v2 preconstructed splits in `refs/ALT-Preprocess/input/preconstructed-split/`:
  train 147.7k segments (~5.6k songs), valid 3.5k, test 2.2k. langs: en 86.5k,
  fr 33.2k, es 15.1k, it 7.8k, de 3.2k, ru 1.8k. line-level, CC BY-NC-SA.
  `download_muljam.py` pulls `.low.mp3` 30s mixes from MTG cdn.
- DALI v2: train 317k lines (~259k en), valid 5.5k, test 5.6k — EN-dominated.
  needs zenodo access request. line-level with timestamps.
- MultiLang Jamendo v1.1 `jamendo_line.meta`: 3.4k lines (en/fr/de/es ~equal)
  — standard ALT eval benchmark, keep held-out.
- supplementary singing corpora (research, 2025-26): SingVERSE (real-world noisy
  vocals), GTSinger (~80h studio, 9 langs), MIR-MLPop, MUSDB-ALT (separated-stem
  variant of Jam-ALT for separation ablations). none replace MULJAM as primary.

## dataset research (2026-08-29, subagent brief in .pi/subagents/artifacts/outputs/cf5a9b0d/research.md)
- eval tooling: use `alt-eval` (pip) w/ revision v1.4.0 — case-insensitive WER +
  formatting F1; revised refs differ ~11% from v1.1 text. HF repos are canonical:
  `jamendolyrics/jam-alt` (79 songs mp3 + revised transcripts + line timings),
  `jam-alt-lines` (per-line flac), `jamendolyrics` (word-level v1.1). github f90
  repo deprecated apr 2025.
- DALI v2: zenodo record 3576083 → login + request access (manual approval),
  annotations only; audio = YouTube scraping, many dead links in 2026 → submit
  request now (free), decide later. do not depend on it.
- supplements: GTSinger (HF direct, 80.6h, 9 langs, studio a cappella — only
  worthwhile later-stage add, needs own line segmentation); MUSDB-ALT = extra EN
  eval (test-only). SKIP: SingVERSE (no lyrics), OpenSinger/KiSing/PopCS/OpenCpop
  (mandarin), MIR-MLPop/NUS-48E (tiny/wrong langs), CCMusic. OpenCCSL unverified.
- license: muljam CC BY-NC-SA 4.0 → research OK w/ attribution; finetuned ckpt
  NC-tainted → keep research-only; never redistribute audio (paths only).

## published baselines (jam-alt, alt-eval, +lang = language given)
- whisper large-v2 +lang 27.9 WER / large-v3 +lang 32.6 / large-v2 37.8
- ICMEW'25 long-form (large-v2 + RMS-VAD segmentation): 20.35 WER — best open long-form
- AudioShake v3 (proprietary + separation): 16.1 WER; +htdemucs sep on whisper hurts (33.5)
- muljam v2 whole-song (MARBLE): whisper 54.8 WER / 39.5 CER
- targets: beat 32.6 jam-alt +lang / 54.8 muljam; strong result <25 jam-alt WER
- interesting: separation did NOT help whisper on jam-alt (33.5 vs 27.9) →
  supports mixture-training default; keep demucs as ablation only

## order of work (plan 2026-08-29)
phase 0 — fix code (all fixes reviewed above; regenerate chunks + cache after B1/H3):
  1. B1 join_lyrics → \n join; prepare_chunks defaults (safetensors, data/ dir).
  2. H1 masked-mean loss; H2 pad→-100; H4 thread newline args; H5 truncation guard.
  3. H3 song-disjoint split + eval-inference from valid songs only.
  4. notes: peft save_pretrained adapter, language_model-only lora regex,
     chunks.csv fallback, delete build_training_text dead code.
  5. eval.py: CER/WER (jiwer, jam-alt normalization: lowercase, strip punct) on
     chunk level; language breakdown; optional whisper-normalizer for EN.
  6. gate: scripts/smoke_test.py on victoria GPU (validates transformers 5.13
     API shape) → then real-data smoke (100 chunks end-to-end).
phase 1 — data (mostly done): muljam audio download → build chunks (train subset
  ~2k songs stratified by lang + all valid/test songs) → precache (mixture, no
  separation) → jam-alt eval audio from HF. request DALI access in parallel.
phase 2 — baseline + first finetune (victoria):
  1. zero-shot 0.6B (and 1.7B if VRAM allows) on jam-alt + muljam-valid chunks:
     the number to beat. also log published baselines for context.
  2. LoRA finetune #1: r16 α32 decoder-only, lr 1e-4–2e-4, bs 2 × ga 8, 1-2 epochs
     on ~2k songs (~35-40k GPU-sec estimate). track eval CER not just loss.
  3. ablations (each 1 short run): newline_weight 3.0 vs 1.0; mixture vs htdemucs
     vocals (subset); language-prefix conditioning vs none.
  4. success signal: clear CER drop vs zero-shot on jam-alt per-language +
     muljam-valid; no line-break degeneration (qualitative). evaluate with
     alt-eval v1.4.0 normalization; targets: beat whisper large-v3 +lang (32.6
     WER) and muljam whisper baseline (54.8 WER); strong = <25 WER jam-alt.
phase 3 — scale only if phase 2 shows gains:
  full MULJAM train (5609 songs; precache 31GB — clean disk first or stream),
  + DALI EN if granted; long-form sliding-window inference w/ overlap merge;
  1.7B stretch (bf16 3.4GB weights — try 4-bit base + LoRA on 6GB).
  GRPO/RAFT only after SFT CER plateaus (virgil lesson).

## code review (2026-08-29, subagent + self, verified vs refs)
BLOCKER (must fix before first run):
- B1 `prepare_chunks.py:65` join_lyrics uses `"".join` → multi-line targets mashed
  (`...the lineAnother day...`); \n never appears in targets → newline-weighted loss
  has nothing to weight and line-break objective untrainable. fix: `"\n".join`.
hurts-quality:
- H1 `model.py:155-164` weighted_newline_loss means over ALL positions incl. -100
  zeros → loss scaled down ~5-10×, batch-dependent. fix: masked mean (sum/mask.sum).
- H2 `model.py:113-118` pad labels not masked to -100 (official sft does it).
- H3 `trainer.py:43-45,239` 90/10 split is chunk-level (songs straddle train/valid);
  run_eval_inference samples from full chunks (train data). fix: split on
  sample_index/source_name; sample eval audio from valid songs.
- H4 `trainer.py:145,101-113` --newline-token-id/--newline-weight never forwarded
  into forward_with_cached (defaults used). smoke_test's newline_weight=1.0 ignored.
- H5 `model.py:107` truncation=True can cut trailing <|im_end|> on long lyrics.
notes:
- save portable peft adapter: add peft_model.save_pretrained(output_dir/"adapter")
  (current custom lora-only safetensors not loadable via PeftModel.from_pretrained).
- LoRA targets also match audio-tower q/k/v/o (re-frozen after get_peft_model, so
  just wasted keys). restrict to regex `language_model.*(q|k|v|o)_proj`.
- prepare_chunks defaults stale: `hoot/data/chunks` output dir; --audio-format txt
  stores float32 as text and ChunkDataset._load only reads .safetensors → default
  pipeline crashes. default to safetensors.
- trainer.py:38 read_csv fallback reads chunks.parquet path (should find chunks.csv).
- infer.py forces use_cache=False; run_eval_inference doesn't — verify parity on GPU.
- no WER/CER eval anywhere — need small CER script (jiwer + jam-alt normalization)
  before real run; eval_loss is optimistic (H3) and scale-dependent (H1).
REFUTED (verified fine):
- EOS: hand-written `<|im_end|>` after lyrics == tokenizer.eos (151645). OK.
- position_ids cumsum == get_rope_index (no per-audio rope deltas in qwen3-asr). OK.
- precache variable-length batching/flatten/length-math verified exact vs vendored
  modeling. residual: transformers-5.13 API kwarg names unverified on laptop →
  run scripts/smoke_test.py on victoria as the pre-run gate.

## data plan (2026-08-29)
- MULJAM audio: 5797 unique .low.mp3 (train∪valid∪test, disjoint) from
  cdn.freesound.org/mtg-jamendo/raw_30s/audio-low (FULL-LENGTH mixes, ~2.5MB avg,
  ~14.5GB total). downloading on victoria (28-way sharded, ~2.5h). ids:
  data/muljam/verso_ids.txt; script: download_muljam.py.
- eval audio: Jam-ALT on HF `jamendolyrics/jam-alt` (79 songs, line timings, single
  test split, ~300-400MB) — download on victoria, matches jamendo_line.meta (79
  files / 3383 lines). jamendolyrics github is deprecated (HF is canonical).
- DALI v2: access request needed (in progress) — EN-heavy boost for later scale.
- storage math (3050 box): cache/chunk (30s→~390 feats×1024×bf16) ≈ 0.8MB → full
  train precache ≈ 31GB > free disk. phase A: ~2000-song stratified subset ≈ 13GB.
- chunking: 30s windows (hop 25s) on mixture; lyrics = \n-joined lines overlapping
  window; drop windows with no lines. separation (htdemucs) is an ABLATION, not
  default (qwen3-asr is trained on songs w/ BGM; demucs costs ~2-4× real-time).

## references (published WERs, MultiLang Jamendo, mixtures)
- multilingual speechbrain transformer (EUSIPCO'24): ~64% overall
- Whisper large-v2 zero-shot: best of that trio but still high non-EN
- Whisper LoRA + consistency loss (Interspeech'25): SFT baseline to beat

## state audit (2026-10-06, research only — nothing run, no code changed)
code: phase-0 fixes (B1, H1-H5, adapter save, lora regex, eval.py) ARE applied (files
edited 2026-08-29 13:08, after the last logs.txt entry). uncommitted on victoria (last
commit 2026-07-04). no real finetune and no zero-shot baseline has ever been recorded.
victoria data (`~/code/ml/verso/data`, on /home — not yet under `~/data/verso`):
- muljam mixes 5298/5797 mp3 (12GB), 29 files <10KB; download died on dns errors.
- train 15,324 chunks / 1,999 songs / 127.7h (en 63%); audio present for 13,906.
  cache: 3,057 feature files, NO cache.parquet (precache interrupted; index is only
  written at the end, so resume cannot see them).
- valid 881 chunks / 114 songs, 798 cached (indexed). test 617 chunks / 74 songs, uncached.
- jam-alt: 79 songs in hf cache, only 10 EN songs chunked. 0.6B ckpt present, 1.7B not.
- refs/Qwen3-ASR is missing on both machines (only ALT-Preprocess on victoria).
open issues found:
- I1 targets: muljam meta is UPPERCASE, no punctuation, digits dropped, and is itself
  LyricWhiz (whisper+gpt-4) pseudo-labels. we lowercase it. training on it teaches the
  model to drop casing/punctuation it already produces → conflicts with the formatting goal.
- I2 output format: native model answers `language English<asr_text>...`; we train on raw
  lyrics and eval.py does not strip the prefix → zero-shot WER likely inflated (unverified).
  2026-07-04 overfit run collapsed to "language language language...".
- I3 trainer re-splits 90/10 inside train/ although a song-disjoint valid/ dir exists;
  eval.py --split valid on valid/ scores only 10% of it.
- I4 trainer.py run_eval_inference calls to_device but never imports it (NameError after save).
- I5 frozen cached encoder = no encoder adaptation, no augmentation (ablation candidate).
- I6 generate(use_cache=False) everywhere → slow eval; reason undocumented.
virgil post-mortem correction: no evidence GRPO was ever run, and decoding was sampling
(top_p), not constrained. recorded facts: whole-song audio+lyrics (max_len 6144), lr 1e-6
with "training loss doesn't descend", eval by vibe check, train prompt != infer prompt.

## data prep (2026-10-07)
BROKEN CHECKPOINT: `ckpts/qwen3-asr-0.6b-converted` (our own key-remap of the old thinker
format) loads without key errors but emits only `<|im_end|>` / garbage on every clip,
incl. clean english songs. everything made with it is invalid: the july overfit runs and
the 3,855 cached feature files in `data/muljam-chunks`. the official transformers
checkpoints `Qwen/Qwen3-ASR-0.6B-hf` / `-1.7B-hf` (released 2026-07-22) work out of the box
and are now the default everywhere. `scripts/convert_qwen_asr_ckpt.py` is obsolete.
official api: `processor.apply_transcription_request(audio=, language=, prompt=)` builds the
prompt (empty system turn, one <|audio_pad|> per encoder frame, pads audio to a whole
second); `processor.decode(ids, return_format="parsed")` → {language, transcription}.
raw answer format: `language English<asr_text>...<|im_end|>`.

formatted labels (free): LyricWhiz repo (`refs/LyricWhiz`) has `MulJam/{train,test}/<id>.json`
whose `output` is the same pseudo-label text as the v2 meta, but cased, punctuated,
line-broken and with digits (5789/5797 songs). `MulJam_v2.0/song-level-test/<id>.txt` =
human-refined full-song text for the 74 test songs (no line breaks).
- label noise measured: v1 pseudo-labels vs human-refined text on 66 test songs →
  median 13.4% WER, mean 19.0%, 5 songs >50% (normalized).
- `build_muljam_chunks.py` now aligns timed uppercase lines ↔ formatted tokens per song
  (difflib on normalized words) and packs whole lines up to 30s (`pack_lines`, shared with
  `prepare_chunks.py`); chunks under --min-match 0.9 are dropped. no empty/instrumental
  chunks: gaps between muljam lines may hold untranscribed singing.
- result in `data/muljam-fmt/` (victoria): train 36,631 chunks / 5,581 songs / 236.8h
  (en 22.8k, fr 6.6k, es 3.9k, it 2.1k, de 0.7k, ru 0.5k); valid 757 / 114 songs / 4.9h;
  test 540 / 74 songs / 3.5h (human-refined text). old `data/muljam-chunks` is superseded.
- train timestamps: 67% are whole seconds → boundary words can leak ±1 word per chunk edge.

pipeline changes: `model.encode_audio` uses the official request builder (any clip length;
feature count = number of audio_pad tokens); `precache.py` flushes its index every 500
batches and defaults to mixtures (no demucs); `eval.py` rewritten: batched, official
decode, saves every hypothesis to parquet (resumable) → baseline, adapter eval and label
filter in one tool. trainer updated the same day — see "trainer (2026-10-07)" below.

victoria jobs (detached, `logs/prep_chain.sh` → `logs/prep_chain.log`): jam-alt all 79 songs
→ `data/jam-alt-all`; zero-shot 0.6B on jam-alt / muljam test / valid
(`<dir>/zeroshot-0.6b.{parquet,json}`); precache valid/test/train with the -hf model (train
cache symlinked to /data/projects/verso/cache-0.6b-train); zero-shot over train = label
filter input. victoria's wifi drops ssh sessions; jobs must be started with setsid nohup.

other sources checked:
- ACE-Step: `ACE-Step/acestep-transcriber` (MIT) is their v1.5 annotation model — a
  Qwen2.5-Omni-7B finetune (11B params) that outputs language + lyrics with [Verse]/[Chorus]
  tags. no published WER. too big for victoria; candidate relabeller on a rented 24GB gpu,
  to be scored on jam-alt first.
- Jamendo API v3 `tracks?include=lyrics` returns artist-supplied lyrics (free client_id from
  devportal.jamendo.com, 35k requests/month, 200 ids/request) → human lyrics for the muljam
  tracks, coverage unknown. needs the user to register a client_id.

zero-shot baselines, Qwen3-ASR-0.6B-hf, auto language, line-packed ≤30s chunks, normalized
(lowercase, no punctuation) — the numbers a finetune must beat (2026-10-07):
- jam-alt (79 songs, 510 chunks): 29.48 WER / 17.14 CER — de 28.8, en 26.5, es 25.4, fr 37.5 WER.
  chunk-level with our normalization, so not directly comparable to published alt-eval numbers.
- muljam test, human-refined refs (525 chunks; 15 lacked audio at run time, chain re-runs it):
  43.78 WER / 32.16 CER — es 27.6, en 37.1, it 40.4, de 47.4, ru 54.8, fr 58.2 WER.
- throughput on the 3050: ~1.6 chunks/s at batch 8 → train label-filter pass ≈ 6.5h.

## trainer (2026-10-07)
- targets: `model.tokenize_training_batch` builds the exact prompt of
  `apply_transcription_request` (verified id-for-id at 30s and 17.3s) and supervises
  `language {Name}<asr_text>{lyrics}<|im_end|>`; `model.LANGUAGES` maps codes → names.
  system prompts are gone (native prompt has an empty system turn).
- data: `--data-dir` (train) + `--valid-dir`, no more in-dir 90/10 re-split;
  `--keep-ids` txt restricts training chunks (label filter output).
- selection: `VersoTrainer.evaluate` adds `eval_wer` = normalized WER of greedy
  transcriptions of a fixed sample (`--eval-chunks`, default 200) of valid chunks via
  `eval.transcribe`; best checkpoint = lowest eval_wer; latest hypotheses in
  `<output-dir>/eval_hyps.parquet`. zero-shot eval_wer on the same sample is printed first.
- import graph: precache (read_chunks, load_chunk_audio) ← eval (transcribe, score) ← trainer.
- defaults: lr 1e-4 cosine, 2 epochs, bs 4 × ga 4, lora r16/α32 on language_model q/k/v/o,
  newline weight 1.0. note `,\n` is one merged token (345), so weighting id 198 alone
  would miss most line breaks.
- removed: run_eval_inference (called an unimported to_device), split_songs, --system-prompt,
  --max-length, --deepspeed. train.sh / run_pipeline.sh / scripts/smoke_test.py updated.
- LOSS BUG fixed: `weighted_newline_loss` compared logits[t] with labels[t] (no shift), so
  the model was trained to copy its current token. symptom: loss → 0.001 while generation
  repeats one token (`<asr_text><asr_text>...`; july's "language language ..."). now
  logits[:, :-1] vs labels[:, 1:].
- overfit check (victoria cpu, 8 jam-alt chunks, 24 steps, lr 3e-4): first loss 1.0 →
  0.02; eval_wer 12.23 (zero-shot) → 5.33, hypotheses reproduce the line breaks.
  not yet run on gpu or on real data.

## label filter + hard-set check (2026-10-08)
- zero-shot 0.6B over all 36,631 train chunks done (`data/muljam-fmt/train/zeroshot-0.6b.parquet`):
  33.75 WER vs muljam labels. user decision: drop only chunks where the model heard nothing
  (1,135), keep everything else incl. the >=80% disagreement set (4,503 chunks).
  → `data/muljam-fmt/train/keep_ids.txt`, 35,496 chunks, 232.6h.
- hard-set spot check, 5 chunks with >=80% disagreement (`data/label-check/`: clips,
  samples.json, qwen17.json). gemini api abandoned (pro 429 quota on the yomu key, flash
  never returned). Qwen3-ASR-1.7B-hf on victoria: 4.1GB vram for inference.
  judged by cross-comparison of texts, not by listening:
  - 1311298_004 (label en): indic-language song; label, 0.6B and 1.7B all gibberish → bad chunk.
  - 137433_001 (label en): french song; label is invented english, 1.7B gives fluent french → bad label.
  - 236236_003 (es): label coherent, 1.7B partly agrees, 0.6B garbled → good label, hard audio.
  - 534561_007 (it): 1.7B matches label almost word for word; 0.6B translated to english → good label.
  - 582654_004 (fr, fast): all three differ but share a skeleton; label most coherent → mixed.
  tally 2 bad / 2 good / 1 mixed (n=5, not a rate). both bad ones are wrong-language labels.
  1.7B agrees with the label exactly where the label looks right, so it is a better judge
  of the hard set than 0.6B.
- 1.7B judge over a random half of the hard set (2,252 chunks, bs 4, 5.7GB vram, ~0.75
  chunks/s; `data/muljam-fmt/hard-half/judge-1.7b.parquet`). disagreement of 1.7B with the
  label: <50% 196 chunks (8.7%), 50-80% 336 (14.9%), >=80% 1,720 (76.4%); 63 blank.
  so in the hard set 1.7B confirms fewer than 1 label in 10 — the 5-clip check (2 good of 5)
  was optimistic. batched output matches the bs1 output on the one shared clip.
- language tags: 0.6B's detected language equals the muljam tag for 99% of chunks under 50%
  disagreement, 94% at 50-80%, only 57% in the hard set. 1.7B's own language tag is not
  usable as a signal (says English for 2,061 of the 2,252 while transcribing other languages).
- user decision: the unjudged half of the hard set (2,251 chunks) is left out of the pilot.
- final keep-list (user rule): non-hard chunks + judged hard chunks with <80% 1.7B
  disagreement → 31,525 chunks / 209.5h in `data/muljam-fmt/train/keep_ids.txt`.
- gpu overfit (8 chunks, 40 steps, bs 2): eval_wer 39.81 → 0.0, 1.1 steps/s.
- OOM at bs 4 (short-1k run, first step): forward returned full logits [4, ~455, 151936];
  with bf16 the trainer's accelerate wrapper upcasts returned tensors to fp32 = a ~1.1GB
  copy on top of 3.7GB in use. fix (user's levers): return only the loss, bs 2 × ga 8,
  prediction_loss_only=True (also stops eval from collecting logits for all valid chunks).
- short run (1,000 kept chunks, 120 steps, bs 2 × ga 8, lr 1e-4; `runs/short-1k`, victoria):
  fits (peak 5,365 MiB), 6.5 s/step (16 chunks) + ~4 min per eval → full pilot ≈ 8.5h.
  eval on 100 valid chunks: eval_wer 39.42 zero-shot → 42.64 / 38.40 / 47.31 at steps
  40 / 80 / 120; eval_loss 0.89 → 0.87. per chunk at step 120 vs zero-shot: 31 better,
  32 worse, 37 same; median chunk WER 0.333 → 0.312; blank outputs 5 → 1; line breaks per
  hypothesis 0 → 3.33 (refs 3.81). the aggregate is wrecked by 2 repetition loops (a
  2-line german chorus repeated to 170 words vs 18 in the ref; a russian chunk 211 vs 27)
  that run to max_new_tokens. logged train loss (7.6 → 4.2) looks summed over the 8
  accumulation steps (÷8 ≈ 0.94 → 0.53); inferred, not verified.
- crash at the end of that run: Trainer._load_best_model reads
  `model._keys_to_ignore_on_save`, which VersoTrainModel lacked → added as class attribute.
  checkpoints 40/80/120 were saved; no adapter/ dir for that run.
- repetition penalty (user's lever), measured on checkpoint-120 of the short run, same 100
  valid chunks, bs 1 (zero-shot without penalty: 39.42 corpus WER):
  plain 46.41 | rp 1.05 38.37 | rp 1.1 40.69 | rp 1.2 60.16 | length cap (6 tok/s+16) 42.50 |
  cap + rp 1.05 38.48. median chunk WER ~31 in all but rp 1.2 (38.6). so 1.05 removes the
  loops; 1.2 breaks decoding (one chunk at 23x). the typical chunk is unchanged, i.e. the
  120-step/1k-chunk model is level with zero-shot, not better.
  `eval.transcribe(repetition_penalty=)`, `eval.py --repetition-penalty` (default 1.0),
  `trainer.py --repetition-penalty` (default 1.05, used for eval_wer incl. the zero-shot print).

## pilot result (2026-10-09) — `runs/pilot-0.6b` on victoria
31,525 chunks, 2 epochs, 3,942 steps, 8h09m, lr 1e-4, lora r16, bs 2 × ga 8, eval rp 1.05.
- eval_wer on 200 valid chunks (zero-shot 38.84): 46.5, 50.3, 48.7, 42.8 (step 1600, best,
  = saved adapter), 49.6, 45.2, 48.9, 46.8, 46.9, 46.8. never beat zero-shot.
  eval_loss 0.834 → 0.800, still falling slowly.
- per chunk, best checkpoint vs zero-shot: 60 better / 73 worse / 66 same; median chunk WER
  0.329 → 0.298; correct words 4,303 → 4,544; deletions 915 → 498; insertions 256 → 610.
- cause of the regression = hallucination where zero-shot stayed silent: blank outputs
  13 → 0. on vocalise ("О-о-о", "Ooh, ooh") or near-empty chunks the finetune writes
  fluent english ("I'm not sure what I'm doing.", one looped to 190 words). training never
  saw an empty target (builder emits no lyric-free chunks) and the filter removed every
  chunk the model was silent on, so "always write lyrics" is what it learned.
- by language (ft / zs WER): es 36.2 / 47.0, it 31.2 / 35.4, de 33.3 / 34.0, fr 37.8 / 34.8,
  en 51.8 / 47.5, ru 120.1 / 72.3 (25 chunks; english hallucinations).
- eval bug: `eval.load` put the adapter on the outer model (keys relative to `model.model`
  did not match, peft ignored them silently) → first pilot test scores were byte-identical
  to zero-shot. fixed: adapter is loaded onto `model.model`.
- test sets, human references, rp 1.05, normalized WER (zero-shot → pilot):
  jam-alt 28.97 → 32.67 (de 28.8 → 26.8, en 25.4 → 29.4, es 25.0 → 29.5, fr 37.1 → 45.0);
  correct words 16,324 → 16,059, insertions 437 → 999, blanks 6 → 0, line breaks/hyp 0 → 2.96.
  muljam test 37.47 → 42.66 (de 42.6 → 36.6, en 32.4 → 48.6, es 28.0 → 26.9, fr 43.9 → 46.4,
  it 40.2 → 37.7, ru 49.6 → 48.6); correct words 10,788 → 11,074, insertions 913 → 2,019,
  blanks 17 → 0.
  verdict: the pipeline trains (format learned, loss falls) but pseudo-label finetuning made
  the model worse on human references; insertions more than doubled on both sets.
  (without penalty zero-shot was 29.48 / 43.34 — the penalty alone fixes zero-shot loops.)

## clean-label experiment (2026-10-09, user's lever: human-labelled data, en/fr/es/de only)
- split of muljam test (human-refined, no line breaks) by song, seed 0, ~30% songs held out
  per language: `data/muljam-fmt/clean-train` 313 chunks / 44 songs / 2.09h (en 158, fr 81,
  es 61, de 13); `clean-dev` 141 chunks / 19 songs / 0.9h (en 64, fr 45, es 22, de 10).
  both dirs symlink test's cache/ and mix/. no song overlap.
- run `logs/clean_stage.sh` → `runs/clean-0.6b`: lora from the BASE model (not the pilot
  adapter), lr 5e-5, 6 epochs (~118 steps), eval every 20 steps on clean-dev, rp 1.05.
  then scored on jam-alt (independent) and clean-dev (selection set → optimistic).
- result (`runs/clean-0.6b`, 30 min): dev eval_loss 0.973 → 0.948 (epoch 2) → 0.968;
  trainer eval_wer on clean-dev 45.37 zero-shot → best 45.97 (epoch 3).
  jam-alt (bs 8): 28.97 zero-shot → 29.60 (de 27.8, en 27.2, es 25.2, fr 38.3).
  clean-dev at bs 1 (reference): zero-shot 44.65 → adapter 49.16. no gain from 2h of clean labels.
- measurement noise: the same adapter on clean-dev scores 45.97 (trainer, bs 4, shuffled),
  50.03 (eval.py bs 4), 52.71 (bs 8), 49.16 (bs 1); zero-shot is stable (44.65-45.37).
  finetuned models are loop-prone, and which chunks loop depends on batch composition.
  → compare finetuned models at bs 1 only; differences under ~3 WER are noise.
- ruled out: (1) bf16 merge — eval.py now keeps the adapter unmerged, scores barely moved
  (52.46 merged vs 52.71); (2) padding side — apply_transcription_request left-pads (mask
  starts with zeros) despite tokenizer.padding_side == "right"; (3) cached features — vs
  fresh single-clip encoding mean cosine ≥ 0.994 on 48 chunks, a few boundary frames differ
  (min cosine 0.27-0.76 on ~1 chunk in 4).
- pattern across all three finetunes (1k short, 31k pilot, 313 clean): decoder-only lora on
  frozen cached audio features learns layout and a lyric-text prior, adds insertions, and
  does not raise the number of correctly heard words. the audio side has never been trained.

## encoder training (2026-10-09, user go-ahead; prediction log in docs/predictions.md)
- `trainer.py --train-encoder`: `ChunkDataset(live=True)` yields raw audio (no cache);
  `train_collate_fn` builds mel inputs with `apply_transcription_request` and takes each
  clip's frame count from its <|audio_pad|> count; `VersoTrainModel.forward` runs
  `get_audio_features` with gradients, then the same `forward_with_cached` path.
  lora targets (`ENCODER_TARGETS`): audio_tower attention q/k/v/out_proj (18 layers),
  multi_modal_projector linear_1/2, language_model q/k/v/o → 6.7M trainable params.
  cached mode (`DECODER_TARGETS`) unchanged. eval_wer now decodes one clip per batch.
- gpu overfit (8 clean-train chunks, 40 steps, bs 2): eval_wer 4.25 → 0.0, peak 4,197 MiB,
  1.08 steps/s (same as cached mode).
- victoria lists: `data/muljam-fmt/train/keep_ids_4l.txt` (en/fr/es/de of the keep-list:
  29,394 chunks / 195.0h) and `keep_ids_4l_1k.txt` (1,000 sampled, seed 0).
- short run `runs/short-enc`: 1k chunks, 120 steps, bs 2 × ga 8, lr 1e-4, valid = clean-dev
  (human refs, bs 1 zero-shot reference 44.65).
- short run result (`runs/short-enc`, 29 min, peak 5,483 MiB), clean-dev at bs 1, rp 1.05:
  eval_wer 44.65 zero-shot → 49.76 / 49.04 / 56.25 at steps 40 / 80 / 120. best checkpoint vs
  zero-shot: correct words 2,691 → 2,777, deletions 514 → 312, insertions 298 → 570; 62
  chunks better / 41 worse / 38 same; capped mean chunk WER 0.403 → 0.382. 8 chunks carry
  375 of the extra words (one loop: 190 words vs 36 in the ref).
- loop guard measured on clean-dev (bs 1, rp 1.05): flag hypotheses by zlib compression
  ratio (median 1.3; loops 2.5-24), re-decode only those.
  zero-shot 44.65 → 44.01 and short-enc 49.04 → 44.95 with threshold 2.4 +
  no_repeat_ngram_size=6 (7 / 10 clips re-decoded). fallback rp 1.3 is harmful (49.3 / 60.1).
  → `eval.transcribe(loop_ratio=2.4)` (default on in eval.py and the trainer's eval_wer).
  numbers before this point were decoded without the guard.

### enc-0.6b crash + resume (2026-10-10)
- `runs/enc-0.6b` died at step 1472/1838 with cuda oom in a training step (990 MiB request; 3.60 GiB allocated, 1.25 GiB reserved-but-unused, i.e. fragmentation, not a real shortage).
- clean-dev eval_wer before the crash (zero-shot 44.01): 44.95 @300, 44.63 @600, 42.90 @900, 42.05 @1200. first finetune below zero-shot.
- no code change. resumed from `checkpoint-1200` with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` via `logs/enc_resume.sh`, which then scores adapter and zero-shot on jam-alt (rp 1.05, bs 1, loop guard) into `data/jam-alt-all/{enc-0.6b,zeroshot-0.6b}-guard`.

## revival: runpod pivot + data/labelling audit + alt-eval harness (2026-12-20)
- compute: dropping victoria (6GB) and colab; moving to RunPod on-demand (**L40S first** — Community `$0.79` / Secure `$1.09` — then 4090/A40 fallback, matching `ml/chameleon/scripts/v67/pod_ctl.py`). proper SFT before any RL. subagent preference: DeepSeek (`deepseek-v4.1-flash`) or Gemini Helium (`gemini-helium`).
- verified training data sources:
  1. `MulJam v2` + `refs/LyricWhiz` formatted v1 (5,581 train songs / 236.8h, 6 langs; CDN verified HTTP 200; also mirrored in `nicolaus625/cmi/MTG/audio-low`) + Jamendo API v3 (`include=lyrics`) for artist-written human upgrades.
  2. `nicolaus625/cmi` (`music4all` 109k rows incl. 9,417 `INTRUMENTAL` tracks + 30s `.wav` clips + formatted full-song human `.txt` lyrics via subsequence alignment; `DSing/sing_300x30x2` 30-country solo singing).
  3. `GTSinger/GTSinger` (80.6h, 9 langs, studio a cappella + word timings) mixed synthetically with open instrumentals at random SNRs (`-3` to `+9 dB`) for zero-label-noise supervision.
  4. `Yi3852/ACEStep-Songs` (Apache-2.0, 21.6k AI songs en/zh, formatted lyrics + `[verse]/[chorus]` + `score_lyrics` — synthetic formatting supplement only, requires ASR alignment verification).
- verified labelling/cleaning stack:
  - separation: `audio-separator==0.49.1` (Mel-Band RoFormer / BS-RoFormer) for vocal-stem teacher distillation + vocal RMS silence gating.
  - teacher/labellers: `Qwen/Qwen3-ASR-1.7B-hf` (Apache-2.0, raw + vocal-stem dual pass), `ACE-Step/acestep-transcriber` (MIT, 11B formatted + section tags).
  - forced alignment: `Qwen/Qwen3-ForcedAligner-0.6B` (Apache-2.0, up to 5 min, singing-capable) for aligning human lyrics (Jamendo/Music4All/LRCLIB) to exact chunk timestamps.
- eval harness: added `eval_alt.py` (`alt-eval==1.2.0` added to `pyproject.toml`). evaluates `jamendolyrics/jam-alt` (`v1.4.0`, 79 songs en/de/es/fr) and `Felipehonorato/pt_it_jamendolyrics` (39 songs pt/it) in three modes: `song` (native or windowed full-song), `chunks` (line-packed), and `silence` (inter-line instrumental gaps >=8s -> hallucination rate). reports WER, WER_case, Sub/Del/Ins, F1_line, F1_punc, F1_sect, F1_pare, loop%, blank%, lang_acc + markdown report + worst-5 error dump. supports `--from-parquet` offline CPU rescoring.
- bug found in `prepare_chunks.py:67`: `join_lyrics` uses `"\n".join(line.text for line in lines)`, but `jam-alt` v1.4.0 `line["text"]` already ends with `\n` or `\n\n` → doubles every line break into a section break. `eval_alt.py`'s `join_alt_lines` handles both cleanly; `prepare_chunks.py` left untouched pending user review.

### RunPod baseline + data curation completed (2026-12-20, A40 `$1.91`, `verified_absent: true`)
- Jam-ALT (`v1.4.0`) zero-shot baselines (`out/baseline/`):
  - `0.6B` chunks: WER `28.72`, WER' `35.93`, F1_line `—`, F1_punc `16.13` | song30s: WER `29.21`, F1_line `15.85` | silence hall: `7.50%`.
  - `1.7B` chunks: WER `25.62`, WER' `31.27`, F1_line `—`, F1_punc `25.53` | song30s: WER `27.14`, WER' `33.32`, F1_line `17.40` | song-native: WER `28.53`, F1_line `—` | silence hall: **`49.38%`** (1.49 w/clip, max 9).
- Curated dataset `data/verso-sft-v1/` (881 MB, 100% `.ogg` ↔ parquet verified):
  - `5,807` chunks / `39.42h` (`5,535` train / `272` valid, song-disjoint, eval blocklist stripped).
  - sources: `gtsinger_mix` 2,491 | `muljam` 2,418 | `music4all_inst` 523 (`9.01%`) | `music4all` 375.
  - langs: `en` 3,343 | `fr` 715 | `de` 554 | `es` 546 | `it` 376 | `ru` 273.
  - sample hygiene note: `gtsinger_mix` lacks punctuation and has lowercase `i`/`i'm` (from raw word-list JSONs); worth a quick CPU cleanup pass before SFT if targeting high `F1_punc` + `WER'`.

### SFT v1 breakthrough + LFM3 probe (2026-12-21, L40S `$2.18`, `verified_absent: true`)
- Polished `data/verso-sft-v1` (500 rows fixed via `scripts/polish_dataset.py`) + weighted split `train_weighted` (4,704 chunks: `muljam` 1×, `music4all` 2×, `gtsinger_mix` 0.5×, `music4all_inst` 1×) + native silence target `language None<asr_text><|im_end|>`.
- **Qwen3-ASR-1.7B SFT v1** (`runs/sft-v1-1.7b/adapter`, 37 MB, `--train-encoder` LoRA r16/α32, 2 epochs, 588 steps) vs. Zero-Shot on full Jam-ALT (`v1.4.0`):
  - `chunks` (510): WER **`25.62 → 22.41`** (-3.21), WER' `31.27 → 28.20`, **F1_line `0 → 64.53`**, F1_punc `25.53 → 34.38`, F1_sect `0 → 7.63`, loop% `1.18 → 0.78`.
  - `song30s` (79): WER **`27.14 → 23.49`** (-3.65, beats Whisper large-v2 27.9 & large-v3 32.6), WER' `33.32 → 29.64`, **F1_line `17.40 → 72.96`**, F1_punc `25.13 → 35.28`, F1_sect `0 → 22.59`.
  - `silence` (160): hallucination rate **`49.38% → 12.50%`** (4× drop).
  - per-lang `song30s` WER: `de 28.66 → 20.19` (-8.47), `fr 32.52 → 27.13` (-5.39), `es 22.78 → 20.40` (-2.38), `en 24.59 → 25.31` (+0.72).
- **LFM3-Audio-2B** (`runs/lfm3-2b-short/adapter`, 200 steps) vs. Zero-Shot on 12-song Jam-ALT: WER `41.81 → 50.59` (EN insertion loops), F1_line `0 → 67.34`, silence hall `88.46% → 3.85%`. Confirmed Qwen3-ASR-1.7B is the clear primary base (~28 WER ahead).

### SFT v2 negative result (2026-12-21, L40S `$3.91`, `verified_absent: true`)
- Curated `data/verso-sft-v2/` (5,511 chunks / 41.67h; 5,224 train / 287 valid, song-disjoint; 496 instrumentals = 9.0%): `acestep` 2,091 | `muljam` 1,919 | `gtsinger_mix` 630 | `music4all_inst` 496 | `music4all` 375. Langs: `en` 3,997 | `fr` 717 | `es` 298 | `it` 209 | `de` 190 | `ru` 100.
- Recipe drift: ACEStep synthetic AI songs supplied 38% of the corpus; MulJam curation hit a 38-min soft cap leaving 1,919 chunks (EN 872 vs 1,764 in v1); GTSinger was cut 4× (2,491 → 630). Only 59 new verified Music4All instrumentals were added before the merge cap.
- Trained fresh `Qwen3-ASR-1.7B-hf` (`r=32`, α=64, `--train-encoder`, 2 epochs = 654 steps, 19.3M trainable): 120-chunk valid `eval_wer` regressed zero-shot `38.47 → 40.49` (v1 improved `20.00 → 18.44`).
- Full Jam-ALT v1.4.0 (see `out/sft_v2/sft_v2_vs_v1_report.md`):
  - `chunks` (510): WER `22.57` (v1 `22.41`), WER' `28.17` (v1 `28.20`), F1_line `64.80` (v1 `64.53`), F1_punc `31.31` (v1 `34.38`), F1_sect `8.05` (v1 `7.63`), lang_acc `97.06` (v1 `98.24`).
  - `song30s` (79): WER `24.74` (v1 `23.49`, +1.25), F1_line `70.23` (v1 `72.96`), F1_punc `32.44` (v1 `35.28`), F1_sect `16.57` (v1 `22.59`); per-lang WER `de 21.52`, `en 27.75`, `es 20.16`, `fr 28.34`.
  - `silence` (160): hallucination `14.37%` (v1 `12.50%`), avg words/clip `4.74` (v1 `0.66`), max `60`; failure mode is generic cliché lyric generation (*"Music rises, a symphony of sound…"*).
- `bad_guy.mp3`: no clear win over v1 (clean line breaks, but hallucinated `I'm on the grind, I` tail).
- **Decision:** SFT v1 (`runs/sft-v1-1.7b/adapter`) stays champion. v2 adapter kept for provenance at `runs/sft-v2-1.7b/adapter`; dataset at `data/verso-sft-v2`.
- Next lever: SFT v3 on real recordings only — finish full MulJam filtering (all EN + non-EN), drop/cap ACEStep (<10%), keep GTSinger ~1.5–2k, keep Music4All 2× + ~9–10% instrumentals, `r=16`, watch valid `eval_wer` vs zero-shot before full Jam-ALT; only then resume RL/GRPO planning from the best SFT checkpoint.

### v3 data filtering pass (2026-12-21, local CPU; SFT not run)
- Added `scripts/build_sft_v3.py`: strict real-only subset from `v1 ∪ v2`, drops synthetic `acestep`, applies shared vocal gates, per-source label/format gates, lyric dedupe/caps, audio QC (duration/loudness/clipping/edge silence), 9% instrumental cap, and a fresh song-disjoint split + selection report.
- Built `data/verso-sft-v3/`: **2,805 chunks / 19.95h** (`2,579` train / `226` valid; `1,444` songs; `0` song overlap / missing audio / duplicate audio hashes / eval-blocklist hits; 8.98% instrumentals).
  - Sources: `muljam` 1,173 (41.8%), `gtsinger_mix` 1,150 (41.0%), `music4all` 230 (8.2%), `music4all_inst` 252 (9.0%).
  - Languages: `en` 1,609 (57.4%), `fr` 391 (13.9%), `de` 276 (9.8%), `es` 276 (9.8%), `it` 129 (4.6%), `ru` 124 (4.4%).
  - Funnel: 8,899 union → drop `acestep` 2,091 → 6,808 real → shared vocal gates −897 → 5,335 vocals → source gates (`music4all` 230, `muljam` 1,461 after `wer≤0.10`+punct+dedupe/song-cap, `gtsinger` 1,160 after SNR≥1dB+lyric cap2+song-cap) → audio QC −298 → 2,553 vocals + 252 capped instrumentals = **2,805**.
  - Selected quality: `muljam` median WER `0.0417` (p90 `0.0909`), `music4all` median WER `0.0690` / coverage `0.942` (67.4% stanza breaks), `gtsinger` median SNR `5.7 dB`; all vocals have `\n`; no clipping >0.5% sample fraction.
- Report: `out/sft_v3_data_report.md`; stats: `data/verso-sft-v3/dataset_stats.json`. **No SFT run started** — awaiting user go-ahead.

### SFT v3 final run (2026-12-21, L40S `$0.94`, `verified_absent: true`)
- Trained `runs/sft-v3-1.7b/adapter` on `data/verso-sft-v3` (2,579 train / 226 valid): fresh `Qwen/Qwen3-ASR-1.7B-hf`, `--train-encoder`, LoRA `r=16/α=32`, 2 epochs (`324` steps), lr `1e-4`, bs `4 × grad_accum 4`, eval/save every 150. Pod `ktq4f026a2jacp` (Community L40S `$0.79/hr`, 1h11m37s, **`$0.943`**, `verified_absent: true`); training `25m28s`.
- Valid `eval_wer` (120 chunks): zero-shot `21.63` → step150 **`17.89`** (best) → step300 `18.13` → final `17.92`; saved adapter = best step150 checkpoint.
- Stratified 1/3 Jam-ALT eval (28/79 songs = 7/language; 184 chunks, 28 song30s, 54 silence; full Jam-ALT not run) + CPU rescore of zero-shot/v1/v2 on same subset; report `out/sft_v3/sft_v3_vs_v1_subset_report.md`:
  - `chunks`: WER `24.21` (v1 `24.12`, tie), F1_line **`67.99`** (best; v1 `66.21`), F1_punc `26.25` (v1 `31.41`), F1_sect `2.14` (v1 `5.26`).
  - `song30s`: WER **`25.04`** (v1 `25.31`, best), F1_line `70.44` (v1 `73.86`), F1_punc `29.60` (v1 `35.07`), F1_sect `4.20` (v1 `23.88`); per-lang WER `de 18.74`, `en 29.60`, `es 20.22`, `fr 29.98` (best fr).
  - `silence`: hallucination **`1.85%`** / 1 word total / max 1 (v1 `12.96%` / 54 words / max 20; v2 `14.81%` / 302 words / max 60) — big win.
  - `bad_guy.mp3`: clean lines, no loop tail; ends `I'm a bad guy`.
- Diagnosis: v3 is trained unweighted with 41% unpunctuated `gtsinger_mix` and only 8.2% stanza-rich `music4all`, unlike v1's weighted mix (`gtsinger` 0.5×, `music4all` 2×). Data quality is strong (silence gain); formatting regression is a sampling-recipe issue. Next: weighted 2-epoch SFT on v3 (`music4all` 2–3×, `muljam` 1×, `gtsinger` 0.3–0.5×, `inst` 1×), rerun same 28-song subset; then decide whether to run full Jam-ALT. Pod torn down after pulling artifacts (`out/sft_v3/`, `runs/sft-v3-1.7b/adapter/`, logs).

### SFT v3 weighted extra epoch + HF upload (2026-12-21, L40S `$0.70`, `verified_absent: true`)
- Added `--init-adapter` to `trainer.py` (loads existing LoRA trainable via `PeftModel`) + `scripts/make_weighted_v3.py` (materialized `data/verso-sft-v3/train_weighted`: 2,475 chunks; `music4all` 3×, `gtsinger` 0.5×, `muljam` 1×, `inst` 1×) + `scripts/run_sft_v3_weighted.sh`.
- Pod `zxm79kpbikr6v8` (Secure L40S `$1.09/hr`, 38m31s, `$0.70`): loaded `runs/sft-v3-1.7b/adapter` (`9.7M` trainable), trained 1 weighted epoch (155 steps, lr `5e-5`, 12m25s), adapter saved `runs/sft-v3-1.7b-weighted/adapter`.
- Same 28-song subset: `chunks` WER **`23.21`** (best; v1 `24.12`, unweighted v3 `24.21`), `chunks` F1_punc `28.29` (v1 `31.41`, v3 `26.25`), F1_sect `8.00` (best); `song30s` WER `25.53` (v3 `25.04`, v1 `25.31`), F1_punc `33.58` (v1 `35.07`, v3 `29.60`), F1_sect `22.79` (v1 `23.88`, v3 `4.20`); `silence` hall `11.11%` (v3 `1.85%`, v1 `12.96%`). `bad_guy` clean but has repeated tail.
- Uploaded weighted adapter to public HF repo **https://huggingface.co/tensorkelechi/verso-lyrics-qwen3-asr** (files `adapter_config.json`, `adapter_model.safetensors`, custom `README.md`; commit `7d61a761fb4513d98bf8cb1ea6dddd37a1e1af51`). Report `out/sft_v3_weighted/sft_v3_weighted_vs_v1_report.md`.

### Real-song sample eval with public v3 weighted adapter (2026-12-21, A40 `$0.05`, `verified_absent: true`)
- Downloaded YouTube audio (`yt-dlp`) to `out/samples_v3/`: `ma_meilleure_ennemie.mp3` (Stromae & Pomme), `get_lucky.mp3` (Daft Punk), `99_luftballons.mp3` (Nena), `despecha.mp3` (ROSALÍA), plus existing `bad_guy.mp3`; official reference lyrics pulled from LRCLIB (`out/samples_v3/reference/`).
- Transcribed all 5 with **public HF adapter** (`tensorkelechi/verso-lyrics-qwen3-asr` pulled via `snapshot_download`) on A40 pod `l3xb3qhmafxl4p` (`$0.59/hr`, 4m59s, `$0.049`, `verified_absent: true`); outputs `out/samples_v3/*_v3weighted.lyrics.txt`.
- Normalized WER vs full LRCLIB lyrics (repeated choruses make WER rough): `bad guy` **10.5%** (best), `99 Luftballons` 27.6%, `DESPECHÁ` 44.3% (fast Spanish verse garbled), `Ma Meilleure Ennemie` 45.8% (mostly deletions of repeated intro/outro + two garbled lines), `Get Lucky` 59.4% (model omits repeated chorus 480 deletions). Full side-by-side report: `out/samples_v3/comparison.md`.
