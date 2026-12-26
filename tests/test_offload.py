"""Optional CUDA regression test when ComfyUI is on the Python path."""

import importlib.util
import unittest

import torch

from test_audio import MossAudio, prompt_ids, Tokenizer
from moss_test.runtime import enable_offload


@unittest.skipUnless(importlib.util.find_spec("comfy") and torch.cuda.is_available(),
                     "requires ComfyUI and CUDA")
class OffloadTests(unittest.TestCase):
    @torch.inference_mode()
    def test_cpu_weights_cuda_inference(self):
        from comfy.model_patcher import ModelPatcher
        from test_audio import tiny_config

        model = MossAudio(tiny_config()).eval().half()
        enable_offload(model)
        for name, layer in model.named_modules():
            if list(layer.parameters(recurse=False)):
                self.assertTrue(hasattr(layer, "comfy_cast_weights"), name)

        gpu = torch.device("cuda:0")
        patcher = ModelPatcher(model, gpu, torch.device("cpu"))
        try:
            patcher.patch_model(device_to=gpu, lowvram_model_memory=1024, load_weights=True)
            self.assertEqual(model.audio_encoder.conv1.weight.device.type, "cpu")
            ids = prompt_ids(Tokenizer(), "Sound?", 1).to(gpu)
            mel = torch.zeros(128, 8, device=gpu, dtype=torch.float16)
            result = model.generate(ids, mel, lambda: None, max_new_tokens=3, do_sample=False)
            self.assertEqual(result.device, gpu)
            self.assertGreater(result.numel(), 0)
        finally:
            patcher.detach()
