"""Comfy AUDIO -> mono PCM -> log-mel frames and a time-stamped Qwen prompt."""

import logging

import torch
import torch.nn.functional as F

SAMPLE_RATE = 16_000
FFT_SIZE = 400
HOP = 160
MEL_BINS = 128
AUDIO_START, AUDIO_END = 151669, 151670
AUDIO_TOKEN = 151654
MARKER_SECONDS = 2
TOKENS_PER_MARKER = 25  # 100 mel frames per second, stride 8


def prepare_waveform(audio, max_seconds: int) -> torch.Tensor:
    wave, rate = audio["waveform"], int(audio["sample_rate"])
    if wave.ndim == 3:
        if wave.size(0) != 1:
            raise ValueError("MOSS-Audio takes one clip per invocation. Split the batch first.")
        wave = wave[0]
    if rate <= 0 or not wave.numel() or wave.ndim not in (1, 2) or max_seconds <= 0:
        raise ValueError("Expected non-empty audio with a positive sample rate and time limit.")
    limit = rate * max_seconds
    if wave.size(-1) > limit:
        logging.warning("MOSS-Audio: limiting %.2fs of audio to %ds", wave.size(-1) / rate, max_seconds)
    wave = wave[..., :limit].detach().to(device="cpu", dtype=torch.float32)
    if wave.ndim == 2:
        wave = wave.mean(dim=0)
    if not torch.isfinite(wave).all():
        raise ValueError("MOSS-Audio received non-finite samples.")
    if rate != SAMPLE_RATE:
        from torchaudio.functional import resample
        wave = resample(wave, rate, SAMPLE_RATE)
    # Reflection padding for the centered STFT needs more than half a window.
    return F.pad(wave, (0, max(0, FFT_SIZE // 2 + 1 - wave.numel())))


def log_mel(wave: torch.Tensor) -> torch.Tensor:
    from transformers.audio_utils import mel_filter_bank

    filters = mel_filter_bank(
        num_frequency_bins=FFT_SIZE // 2 + 1, num_mel_filters=MEL_BINS,
        min_frequency=0, max_frequency=SAMPLE_RATE / 2, sampling_rate=SAMPLE_RATE,
        norm="slaney", mel_scale="slaney",
    )
    spectrum = torch.stft(wave, FFT_SIZE, HOP, window=torch.hann_window(FFT_SIZE), return_complex=True)
    power = spectrum[:, :-1].abs().square()
    mel = torch.as_tensor(filters, dtype=power.dtype).T @ power
    log = mel.clamp_min(1e-10).log10()
    return (log.clamp_min(log.max() - 8.0) + 4.0) / 4.0


def prompt_ids(tokenizer, prompt: str, token_count: int) -> torch.Tensor:
    prefix = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
    suffix = f"\n{prompt.strip()}<|im_end|>\n<|im_start|>assistant\n"
    ids = tokenizer.encode(prefix, add_special_tokens=False) + [AUDIO_START]
    markers, rest = divmod(token_count, TOKENS_PER_MARKER)
    for i in range(1, markers + 1):
        ids.extend([AUDIO_TOKEN] * TOKENS_PER_MARKER)
        ids.extend(tokenizer.encode(str(i * MARKER_SECONDS), add_special_tokens=False))
    ids.extend([AUDIO_TOKEN] * rest)
    ids.append(AUDIO_END)
    ids.extend(tokenizer.encode(suffix, add_special_tokens=False))
    if ids.count(AUDIO_TOKEN) != token_count:
        raise ValueError("Please remove reserved audio tokens from the prompt.")
    return torch.tensor([ids], dtype=torch.long)
