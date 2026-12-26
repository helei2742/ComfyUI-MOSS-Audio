"""Run from this repository with python -m unittest discover -s tests."""

import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

import torch
from safetensors.torch import save_file

# ComfyUI normally creates this package with its own import loader.
package = types.ModuleType("moss_test")
package.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[package.__name__] = package

from moss_test.audio import AUDIO_TOKEN, log_mel, prepare_waveform, prompt_ids
from moss_test.checkpoint import discover, INDEX, weight_files
from moss_test.model import MossAudio
from moss_test.runtime import load_checkpoint, final_answer


class Tokenizer:
    def encode(self, s, add_special_tokens):
        return [ord(c) for c in s]


class AudioTests(unittest.TestCase):
    def test_clip_stereo_without_mutating_source(self):
        wave = torch.stack([torch.zeros(24_000), torch.ones(24_000)])[None]
        mono = prepare_waveform({"waveform": wave, "sample_rate": 16_000}, 1)
        torch.testing.assert_close(mono, torch.full((16_000,), 0.5))
        self.assertEqual(log_mel(mono).shape, (128, 100))
        self.assertEqual(wave.shape, (1, 2, 24_000))

    def test_invalid_audio(self):
        for wave in (torch.empty(0), torch.ones(2, 1, 400), torch.tensor([float("nan")])):
            with self.assertRaises(ValueError):
                prepare_waveform({"waveform": wave, "sample_rate": 16_000}, 10)

    def test_short_audio(self):
        mono = prepare_waveform({"waveform": torch.ones(1), "sample_rate": 16_000}, 1)
        self.assertTrue(torch.isfinite(log_mel(mono)).all())

    def test_timestamps(self):
        ids = prompt_ids(Tokenizer(), "Sound?", 126)[0].tolist()
        self.assertEqual(ids.count(AUDIO_TOKEN), 126)
        start = ids.index(AUDIO_TOKEN)
        self.assertEqual(ids[start + 25], ord("2"))
        self.assertEqual(ids[start + 129:start + 132], [ord("1"), ord("0"), AUDIO_TOKEN])

    def test_final_answer(self):
        self.assertEqual(final_answer("  voice  "), "voice")
        self.assertEqual(final_answer("<think>notes</think>\nanswer"), "answer")
        for value in ("", "<think>unfinished", "<think>notes</think>"):
            with self.assertRaises(RuntimeError):
                final_answer(value)


class CheckpointTests(unittest.TestCase):
    def test_shards_and_search_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "MOSS-Audio-4B-Instruct"
            folder.mkdir()
            (folder / "config.json").write_text('{"model_type":"moss_audio"}')
            index = folder / INDEX
            index.write_text('{"weight_map":{"a":"one.safetensors","b":"two.safetensors"}}')
            (folder / "one.safetensors").touch()
            self.assertEqual(discover([root]), {})
            (folder / "two.safetensors").touch()
            self.assertEqual(discover([root]), {folder.name: folder})
            index.write_text('{"weight_map":{"a":"../one.safetensors"}}')
            with self.assertRaises(ValueError):
                weight_files(folder)

    @torch.inference_mode()
    def test_prefill_generation_and_cleanup(self):
        # Exercise the real model path without downloading multi-GB weights.
        config = {
            "audio_config": {
                "num_mel_bins": 128, "downsample_hidden_size": 4, "d_model": 16,
                "encoder_layers": 2, "encoder_attention_heads": 2, "encoder_ffn_dim": 32,
                "layer_norm_eps": 1e-5, "output_dim": 16, "deepstack_encoder_layer_indexes": [0, 1],
            },
            "language_config": {
                "hidden_size": 16, "num_hidden_layers": 2, "num_attention_heads": 2,
                "num_key_value_heads": 1, "head_dim": 8, "intermediate_size": 32,
                "vocab_size": 151936, "eos_token_id": 151645,
            },
            "adapter_hidden_size": 32,
        }
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "config.json").write_text(json.dumps(config))
            original = MossAudio(config).eval()
            state = {k.replace("text.model.", "language_model.").replace("text.lm_head.", "lm_head."): v
                     for k, v in original.state_dict().items()}
            state["audio_encoder.embed_positions.inv_timescales"] = torch.ones(8)
            save_file(state, folder / "model.safetensors")
            restored = load_checkpoint(folder, torch.float32, lambda: None)
            mel = torch.randn(128, 401)
            ids = prompt_ids(Tokenizer(), "Test", 51)
            opts = dict(max_new_tokens=3, do_sample=False)
            expected = original.generate(ids, mel, lambda: None, **opts)
            actual = restored.generate(ids, mel, lambda: None, **opts)
            torch.testing.assert_close(actual, expected)
            self.assertTrue(all(not layer._forward_hooks for layer in restored.text.model.layers))
            del restored
