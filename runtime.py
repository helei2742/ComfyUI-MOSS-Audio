"""Local safetensors loading and ComfyUI memory management."""

import logging
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file
from transformers import Qwen2Tokenizer, StoppingCriteria, StoppingCriteriaList
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm, Qwen3RotaryEmbedding

from .audio import log_mel, prepare_waveform, prompt_ids
from .checkpoint import read_json, weight_files
from .model import MossAudio, STRIDE


def load_checkpoint(folder: Path, dtype, interrupt):
    config = read_json(folder / "config.json")
    # Avoid allocating a second, randomly initialized copy of the weights.
    with torch.device("meta"):
        model = MossAudio(config)
    # RoPE frequencies are computed buffers, not part of the checkpoint.
    model.text.model.rotary_emb = Qwen3RotaryEmbedding(model.text.config)
    state = {}
    for shard in weight_files(folder):
        interrupt()
        for key, tensor in load_file(shard, device="cpu").items():
            # 4B-Thinking persists the deterministic sinusoids buffer. The
            # other releases omit it. AudioEncoder computes it on the device.
            if key == "audio_encoder.embed_positions.inv_timescales":
                continue
            if key.startswith("language_model."):
                key = "text.model." + key.removeprefix("language_model.")
            elif key.startswith("lm_head."):
                key = "text." + key
            if key in state:
                raise ValueError(f"Duplicate tensor {key} in {shard}")
            state[key] = tensor.to(dtype=dtype)
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval().requires_grad_(False)


def enable_offload(model):
    from comfy.ops import manual_cast

    # Under partial loading any leaf may stay on CPU, including the first
    # convolution. Let ComfyUI cast every weight on demand.
    for parent in model.modules():
        for name, child in parent.named_children():
            if isinstance(child, nn.Linear):
                layer = manual_cast.Linear(child.in_features, child.out_features,
                                           bias=child.bias is not None, device="meta")
            elif isinstance(child, nn.Conv2d):
                layer = manual_cast.Conv2d(
                    child.in_channels, child.out_channels, child.kernel_size,
                    stride=child.stride, padding=child.padding, device="meta",
                )
            elif isinstance(child, nn.LayerNorm):
                layer = manual_cast.LayerNorm(child.normalized_shape, eps=child.eps, device="meta")
            elif isinstance(child, Qwen3RMSNorm):
                layer = manual_cast.RMSNorm(child.weight.shape, eps=child.variance_epsilon, device="meta")
            elif isinstance(child, nn.Embedding):
                layer = manual_cast.Embedding(child.num_embeddings, child.embedding_dim,
                                              padding_idx=child.padding_idx, device="meta")
            else:
                continue
            layer.weight = child.weight
            if hasattr(child, "bias"):
                layer.bias = child.bias
            setattr(parent, name, layer.eval())


class CheckInterrupt(StoppingCriteria):
    def __call__(self, input_ids, scores, **kwargs):
        from comfy.model_management import throw_exception_if_processing_interrupted
        throw_exception_if_processing_interrupted()
        return False


class AudioPipeline:
    def __init__(self, folder: Path):
        import comfy.model_management as mm
        from comfy.model_patcher import ModelPatcher

        self.device = mm.get_torch_device()
        self.dtype = torch.float32
        if mm.should_use_bf16(self.device):
            self.dtype = torch.bfloat16
        elif mm.should_use_fp16(self.device):
            self.dtype = torch.float16
        self.tokenizer = Qwen2Tokenizer.from_pretrained(str(folder), local_files_only=True)
        logging.info("MOSS-Audio: loading %s (%s)", folder.name, self.dtype)
        model = load_checkpoint(folder, self.dtype, mm.throw_exception_if_processing_interrupted)
        enable_offload(model)
        self.patcher = ModelPatcher(model, load_device=self.device, offload_device=torch.device("cpu"))

    @torch.inference_mode()
    def caption(self, audio, prompt, max_tokens, temperature, max_audio_secs):
        import comfy.model_management as mm

        if not prompt.strip():
            raise ValueError("MOSS-Audio needs a question or instruction.")
        wave = prepare_waveform(audio, max_audio_secs)
        mel = log_mel(wave)
        count = (mel.shape[-1] + STRIDE - 1) // STRIDE
        ids = prompt_ids(self.tokenizer, prompt, count)
        context = self.patcher.model.text.config.max_position_embeddings
        if ids.shape[1] + max_tokens > context:
            raise ValueError(f"Prompt, audio and output exceed the context limit of {context} tokens.")
        mm.load_models_gpu([self.patcher])
        sampling = {"do_sample": False}
        if temperature > 0:
            sampling = {"do_sample": True, "temperature": temperature, "top_k": 50, "top_p": 1.0}
        tokens = self.patcher.model.generate(
            ids.to(self.device), mel.to(self.device, self.dtype),
            mm.throw_exception_if_processing_interrupted,
            max_new_tokens=max_tokens, stopping_criteria=StoppingCriteriaList([CheckInterrupt()]),
            **sampling,
        )
        return final_answer(self.tokenizer.decode(tokens[0], skip_special_tokens=True))


def final_answer(text: str) -> str:
    answer = text.rsplit("</think>", 1)[-1].strip()
    if not answer or answer.startswith("<think>"):
        raise RuntimeError("No final answer. Increase max_tokens or use an Instruct checkpoint.")
    return answer
