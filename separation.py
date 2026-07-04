"""vocal separation using demucs (htdemucs) — expects mono 16khz input, returns mono vocals at same sr."""

from __future__ import annotations

import numpy as np
import torch
import torchaudio.functional as AF

DEMUCS_SR = 44100


def load_separator(device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> torch.nn.Module:
    """load htdemucs model in the requested precision."""
    from demucs.pretrained import get_model

    model = get_model("htdemucs")
    model = model.to(device).to(dtype).eval()
    return model


@torch.no_grad()
def separate_vocals(
    model: torch.nn.Module,
    wav: np.ndarray,
    device: str = "cuda",
    sample_rate: int = 16000,
) -> np.ndarray:
    """run htdemucs separation on mono audio, return mono vocals."""
    audio = torch.from_numpy(wav).float().to(device)

    if sample_rate != DEMUCS_SR:
        audio = AF.resample(audio, sample_rate, DEMUCS_SR)

    audio = audio.unsqueeze(0).repeat(2, 1).unsqueeze(0)
    audio = audio.to(next(model.parameters()).dtype)

    from demucs.apply import apply_model

    sources = apply_model(model, audio, device=device)[0]
    vocals = sources[3].mean(dim=0)

    if sample_rate != DEMUCS_SR:
        vocals = AF.resample(vocals, DEMUCS_SR, sample_rate)

    return vocals.cpu().numpy()
