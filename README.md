# ComfyUI-MOSS-Audio

Ask a question about speech, music or environmental sounds with [OpenMOSS MOSS-Audio](https://github.com/OpenMOSS/MOSS-Audio). The nodes run in the ComfyUI process. They accept an AUDIO tensor directly, use local safetensors, and let ComfyUI cache and offload weights through ModelPatcher. There is no subprocess, separate Python environment, audio file round trip or model-side Python execution.

## Install

Clone this repository from your ComfyUI directory.

```sh
git clone https://github.com/helei2742/ComfyUI-MOSS-Audio.git custom_nodes/ComfyUI-MOSS-Audio
```

Use the Python interpreter that runs ComfyUI. Keep the matching PyTorch and torchaudio supplied by ComfyUI. On Windows portable, run this from the portable root if the dependencies are missing.

```powershell
.\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\ComfyUI-MOSS-Audio\requirements.txt
```

On other installations run `python -m pip install -r custom_nodes/ComfyUI-MOSS-Audio/requirements.txt` in the ComfyUI environment.

If you previously installed [DrunkTramp/comfyui-moss-audio](https://github.com/DrunkTramp/comfyui-moss-audio), move the old node folder outside `custom_nodes` first. The two extensions share node IDs for workflow compatibility. Windows treats the two directory names as identical. Keep your existing model folders.

## Models

Download one complete model directory from Hugging Face or [ModelScope](https://modelscope.cn/collections/openmoss/MOSS-Audio). Keep the shard index, all safetensors shards, tokenizer files and config together. Restart ComfyUI after installation.

| Model | Weights | Use |
| --- | --- | --- |
| [4B Instruct](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-4B-Instruct) | 9.73 GiB | First run, direct questions |
| [4B Thinking](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-4B-Thinking) | 9.73 GiB | Multi-step questions |
| [8B Instruct](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-8B-Instruct) | 16.86 GiB | Larger instruction model |
| [8B Thinking](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-8B-Thinking) | 16.86 GiB | Larger reasoning model |

Example using the Hugging Face CLI from the ComfyUI directory:

```sh
hf download OpenMOSS-Team/MOSS-Audio-4B-Instruct --local-dir models/moss-audio/MOSS-Audio-4B-Instruct
```

The loader lists completed checkpoints under `models/moss-audio/<model name>/` and additional paths registered as `moss-audio`. Weight sizes exclude activations and the generation cache. Offloading requires free system memory and can reduce generation speed.

## Workflow

1. Add **Load Audio** and select a clip. Connect its AUDIO output to **MOSS-Audio Caption**.
2. Connect **MOSS-Audio Model Loader** to the caption node's `moss_pipe` input. Pick the installed model.
3. Enter a question, e.g. “Which sounds are audible before the speaker starts?” Connect the STRING output to **Preview Any** and run.

The [API example](examples/audio_api.json) uses the built-in preview node. Replace `sample.wav` with an input filename and send the graph as the `prompt` field to ComfyUI's `/prompt` endpoint.

| Input | Behavior |
| --- | --- |
| audio | One clip per execution. Channels are averaged and resampled to 16 kHz. |
| max_audio_secs | First 1–300 seconds, default 60. Longer audio is truncated. |
| max_tokens | 1–4096, default 1024. Increase for Thinking models if the answer is incomplete. Only the final answer is returned. |
| temperature | 0 for greedy decoding, up to 2 for sampling. ComfyUI can reuse identical node outputs. |

## Development

Run `python -m unittest discover -s tests -v` from this directory with PyTorch and the requirements installed. Tests build a tiny local checkpoint, exercise audio preprocessing, model loading, DeepStack injection and cached decoding, and require no downloads.

Architecture and input format follow the [OpenMOSS reference implementation](https://github.com/OpenMOSS/MOSS-Audio/tree/66326e6e0db34f036c86a76ba005efa4830c69dd/src). The model weights are distributed separately by OpenMOSS.
