"""Inference-only MOSS-Audio architecture for a single audio stream."""

from contextlib import ExitStack
import math

import torch
from torch import nn
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM, WhisperConfig
from transformers.models.whisper.modeling_whisper import WhisperEncoderLayer

from .audio import AUDIO_TOKEN

# The released configs omit n_window and conv_chunksize. The encoder processes
# four seconds independently, and the three stride-2 convolutions reduce 8:1.
WINDOW_FRAMES = 400
STRIDE = 8
WINDOW_BATCH = 8


class AudioEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg["d_model"]
        channels = cfg["downsample_hidden_size"]
        self.window = 2 * cfg.get("n_window", WINDOW_FRAMES // 2)
        self.taps = cfg["deepstack_encoder_layer_indexes"]
        self.conv1 = nn.Conv2d(1, channels, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        self.stem_proj = nn.Linear(channels * (cfg["num_mel_bins"] // STRIDE), width)
        whisper = WhisperConfig(**cfg)
        whisper._attn_implementation = "eager"
        self.layers = nn.ModuleList(WhisperEncoderLayer(whisper) for _ in range(cfg["encoder_layers"]))
        self.layer_norm = nn.LayerNorm(width, eps=cfg["layer_norm_eps"])
        self.out_proj = nn.Identity() if width == cfg["output_dim"] else nn.Linear(width, cfg["output_dim"], bias=False)

    def _encode(self, windows, lengths, interrupt):
        x = windows.unsqueeze(1)
        for conv in (self.conv1, self.conv2, self.conv3):
            x = F.gelu(conv(x))
        x = self.stem_proj(x.permute(0, 3, 1, 2).flatten(2))
        positions = torch.arange(x.shape[1], device=x.device)
        half = x.shape[-1] // 2
        frequencies = torch.exp(torch.arange(half, device=x.device) * (-math.log(10000) / (half - 1)))
        angles = positions[:, None] * frequencies
        x = x + torch.cat((angles.sin(), angles.cos()), dim=-1).to(x.dtype)

        valid = positions[None, :] < lengths[:, None]
        mask = (~valid)[:, None, None, :].to(x.dtype) * torch.finfo(x.dtype).min
        captured = {}
        for i, layer in enumerate(self.layers):
            interrupt()
            result = layer(x, attention_mask=mask, layer_head_mask=None)
            x = result[0] if isinstance(result, tuple) else result
            if i in self.taps:
                captured[i] = self.out_proj(x[valid])
        return [self.out_proj(self.layer_norm(x)[valid]), *(captured[i] for i in self.taps)]

    def forward(self, mel, interrupt):
        chunks = mel.T.split(self.window)
        lengths = torch.tensor([(len(c) + STRIDE - 1) // STRIDE for c in chunks], device=mel.device)
        padded = nn.utils.rnn.pad_sequence(chunks, batch_first=True).transpose(1, 2)
        batches = [self._encode(x, sizes, interrupt) for x, sizes in
                   zip(padded.split(WINDOW_BATCH), lengths.split(WINDOW_BATCH))]
        return [torch.cat(parts) for parts in zip(*batches)]


class AudioProjection(nn.Module):
    def __init__(self, width, intermediate, output):
        super().__init__()
        self.gate_proj = nn.Linear(width, intermediate, bias=False)
        self.up_proj = nn.Linear(width, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, output, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def inject_audio(mask, values):
    """Add one DeepStack residual only during prefill, before cached decoding."""
    def hook(module, args, result):
        hidden = result[0] if isinstance(result, tuple) else result
        if hidden.size(1) != mask.size(1):
            return result
        hidden[mask] += values
        return result
    return hook


class MossAudio(nn.Module):
    def __init__(self, config):
        super().__init__()
        audio = config["audio_config"]
        language = Qwen3Config(**config["language_config"])
        language.tie_word_embeddings = False
        self.text = Qwen3ForCausalLM(language)
        self.audio_encoder = AudioEncoder(audio)
        dims = (audio["output_dim"], config["adapter_hidden_size"], language.hidden_size)
        self.audio_adapter = AudioProjection(*dims)
        n = config.get("deepstack_num_inject_layers") or len(self.audio_encoder.taps)
        self.deepstack_audio_merger_list = nn.ModuleList(AudioProjection(*dims) for _ in range(n))

    def generate(self, ids, mel, interrupt, **kwargs):
        mask = ids == AUDIO_TOKEN
        last, *taps = self.audio_encoder(mel, interrupt)
        inputs = self.text.get_input_embeddings()(ids)
        inputs[mask] = self.audio_adapter(last)
        with ExitStack() as stack:
            for layer, projection, tap in zip(self.text.model.layers, self.deepstack_audio_merger_list, taps):
                handle = layer.register_forward_hook(inject_audio(mask, projection(tap)))
                stack.callback(handle.remove)
            generated = self.text.generate(
                input_ids=ids, inputs_embeds=inputs, attention_mask=torch.ones_like(ids), use_cache=True,
                pad_token_id=self.text.config.eos_token_id, **kwargs,
            )
            # Explicit input_ids keep decoding on the inference device even
            # when ComfyUI has offloaded the embedding table to CPU.
            return generated[:, ids.size(1):]
